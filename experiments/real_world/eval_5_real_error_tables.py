"""
Evaluate the 5-seed Consequence World Model on all 5 Raha/Baran Real-Error Tables
(Hospital, Flights, Beers, Rayyan, Movies) strictly per Taskbook Section 5.1(三):
- Evaluates n_fix, n_harm (Spearman, MAE on log1p scale) and per-cell p_fix AUROC ONLY.
- Does NOT evaluate Delta_u (these 5 tables have no canonical prediction target).
- Row-deleting operations are excluded from cell-level n_fix/n_harm metrics per Taskbook Section 10.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from ops import apply_operation, compute_cell_fix_harm
from run_complete_t5_to_t10 import _smart_table_pair_to_tensors
from run_stage_b2_gate1 import SummaryEnhancedWorldModel
from train_and_eval_gate1 import _git_commit

SEEDS = [42, 1024, 2025, 3407, 7777]
REAL_TABLES = ["hospital", "flights", "beers", "rayyan", "movies"]


def _build_real_error_tensors() -> Dict[str, Any]:
    eval_json = json.loads((ROOT / "04_data" / "processed" / "t5_real_errors_eval.json").read_text(encoding="utf-8"))
    real_dir = ROOT / "04_data" / "real_errors"

    per_table = {}
    for name in REAL_TABLES:
        if name not in eval_json:
            continue
        dfc = pd.read_csv(real_dir / name / "clean.csv", dtype=str, keep_default_na=False)
        dfd = pd.read_csv(real_dir / name / "dirty.csv", dtype=str, keep_default_na=False)
        if dfc.shape == dfd.shape and list(dfc.columns) != list(dfd.columns):
            dfc.columns = list(dfd.columns)

        pfs, vms, cfts, cfms, n_fix_list, n_harm_list = [], [], [], [], [], []
        for rec in eval_json[name]["records"]:
            if not rec.get("fix_harm_defined", False):
                continue
            op_name = rec["op_name"]
            params = rec["params"]
            gt_o8 = dfc if op_name == "O8_human_verify_k" else None
            res = apply_operation(dfd, op_name, params=params, ground_truth=gt_o8)
            fh = compute_cell_fix_harm(dfc, dfd, res.df_new, res.change_log)
            if not fh["defined"]:
                continue
            td = _smart_table_pair_to_tensors(
                dfd, res.df_new, res.change_log, fh["cell_labels"], target_col="__none__", max_rows=128, max_cols=12
            )
            pfs.append(td["pair_feats"])
            vms.append(td["valid_mask"])
            cfts.append(td["cell_fix_tgt"])
            cfms.append(td["cell_fix_mask"])
            n_fix_list.append(float(fh["n_fix"]))
            n_harm_list.append(float(fh["n_harm"]))

        per_table[name] = {
            "pair_feats": np.stack(pfs, axis=0),
            "valid_mask": np.stack(vms, axis=0),
            "cell_fix_tgt": np.stack(cfts, axis=0),
            "cell_fix_mask": np.stack(cfms, axis=0),
            "n_fix": np.array(n_fix_list, dtype=np.float32),
            "n_harm": np.array(n_harm_list, dtype=np.float32),
        }
    return per_table


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 3 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return None
    r = float(spearmanr(y_true, y_pred).statistic)
    return None if np.isnan(r) else round(r, 4)


def main():
    t0 = time.time()
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v2_stageB2"

    print("[RealErrEval] Building tensors for 5 Raha/Baran real-error tables...", flush=True)
    per_table = _build_real_error_tensors()

    per_seed = []
    for seed in SEEDS:
        w_state = torch.load(ckpt_dir / f"wm_v2_20k_seed{seed}.pt", map_location="cpu", weights_only=False)
        wm = SummaryEnhancedWorldModel(in_features=7, d_model=384, n_heads=8, n_layers=6, dropout=0.1).to(device)
        wm.load_state_dict(w_state["model"])
        wm.eval()

        table_res = {}
        for name, arr in per_table.items():
            n = len(arr["n_fix"])
            pred_log_fix, pred_log_harm, cy_list, cp_list = [], [], [], []
            with torch.no_grad():
                for i in range(0, n, 16):
                    pf = torch.from_numpy(arr["pair_feats"][i : i + 16]).to(device)
                    vm = torch.from_numpy(arr["valid_mask"][i : i + 16]).to(device)
                    cft = torch.from_numpy(arr["cell_fix_tgt"][i : i + 16]).to(device)
                    cfm = torch.from_numpy(arr["cell_fix_mask"][i : i + 16]).to(device)
                    B = pf.shape[0]
                    lid = torch.zeros(B, dtype=torch.long, device=device)
                    mid = torch.full((B,), 2, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = wm(pf, vm, lid, mid)
                    pred_log_fix.append(out["log_n_fix"].float().cpu().numpy())
                    pred_log_harm.append(out["log_n_harm"].float().cpu().numpy())
                    mc = cfm > 0.5
                    if mc.any():
                        cy_list.append(cft[mc].float().cpu().numpy())
                        cp_list.append(torch.sigmoid(out["cell_fix_logits"][mc]).float().cpu().numpy())

            plf = np.concatenate(pred_log_fix)
            plh = np.concatenate(pred_log_harm)
            tlf = np.log1p(arr["n_fix"])
            tlh = np.log1p(arr["n_harm"])
            auroc = None
            if cy_list:
                cy, cp = np.concatenate(cy_list), np.concatenate(cp_list)
                if len(np.unique(cy)) == 2:
                    auroc = round(float(roc_auc_score(cy, cp)), 4)

            table_res[name] = {
                "n_ops": n,
                "n_fix_spearman": _safe_spearman(arr["n_fix"], plf),
                "n_harm_spearman": _safe_spearman(arr["n_harm"], plh),
                "log_n_fix_mae": round(float(np.mean(np.abs(tlf - plf))), 4),
                "log_n_harm_mae": round(float(np.mean(np.abs(tlh - plh))), 4),
                "cell_pfix_auroc": auroc,
            }
        per_seed.append({"seed": seed, "tables": table_res})
        del wm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {}
    for name in per_table:
        summary[name] = {}
        for k in ("n_fix_spearman", "n_harm_spearman", "log_n_fix_mae", "log_n_harm_mae", "cell_pfix_auroc"):
            vals = [s["tables"][name][k] for s in per_seed if s["tables"][name][k] is not None]
            summary[name][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)} if vals else None

    out = {
        "run_id": "real_error_5tables_5seed_eval",
        "stage": "final",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "wall_time_sec": round(time.time() - t0, 2),
        "n_seeds": len(per_seed),
        "summary": summary,
        "per_seed": per_seed,
    }
    out_p = ROOT / "07_results" / "statistics" / "real_error_5tables_5seed_eval.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "real_error_5tables_5seed_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
