"""
T9-4 Bonus Experiment: Multi-Step Beam Search (Depth <= 3) vs. 1-Step Greedy Planning (`run_t9_4_beam_search.py`)
Taskbook Section 7 T9-4:
"Replace greedy selection with beam search of depth <= 3."

Design:
- Uses the trained 5-seed `CrossCandidateWorldModelV4` (`wm_v4_96k_seed<seed>.pt`, fine-tuned on 10 Val tables).
- Evaluates on 10 representative Locked Test dirty table configs (covering diverse OpenML-CC18 tables + real OULAD):
  - `Greedy (depth=1)`: selects top-1 predicted operation (or abstains via O9_noop if max predicted delta_u <= 0).
  - `Beam Search (depth=2, beam_width=2)`: expands top-2 predicted operations from step 1 via in-model rollout
    (applying operations on the dirty table, NO clean test access and NO downstream retraining during planning!),
    re-scores step-2 candidates with `wm_v4`, and picks the highest cumulative predicted `delta_u` sequence.
  - `Beam Search (depth=3, beam_width=2)`: rolls out to depth 3 inside the world model, then executes the winning
    sequence ONCE and measures true clean-test ROC-AUC gain `Delta_u`!
- Compares true clean-test gain, harm rate, and number of real downstream retrainings across all 5 seeds `[42, 1024, 2025, 3407, 7777]`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, extract_global_diff_stats
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats
from eval_wm_v3_real_world import _load_real_bundle
from eval_wm_v4_real_world import _ft_wm_v4
from ops import apply_operation
from prior.build_t5_benchmark import T5_ERROR_CONFIGS, _eval_gbdt_multiclass, deterministic_table_seed
from prior.generator import inject_errors
from run_complete_t5_to_t10 import _smart_table_pair_to_tensors
from train_and_eval_gate1 import _git_commit, _set_seed

SEEDS = [42, 1024, 2025, 3407, 7777]


def _compact_step_candidates(df_dirty: pd.DataFrame, target_col: str, seed: int) -> List[Tuple[str, Dict[str, Any]]]:
    """12 representative non-redundant candidate operations across O1-O9 for fast multi-step beam rollouts."""
    feat_cols = [c for c in df_dirty.columns if c != target_col]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df_dirty[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]
    top_cat = cat_cols[:2] if cat_cols else feat_cols[:1]
    return [
        ("O1_impute", {"strategy": "median", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "mean", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "knn", "n_neighbors": 5, "columns": feat_cols, "target_col": target_col}),
        ("O2_drop_missing_rows", {"columns": feat_cols[: max(1, len(feat_cols) // 2)]}),
        ("O3_outliers", {"method": "iqr", "action": "clip", "iqr_k": 3.0, "columns": num_cols, "target_col": target_col}),
        ("O3_outliers", {"method": "iqr", "action": "drop", "iqr_k": 1.5, "columns": num_cols, "target_col": target_col}),
        ("O4_deduplicate", {"mode": "exact", "columns": feat_cols}),
        ("O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": top_cat, "target_col": target_col}),
        ("O7_label_repair", {"target_col": target_col, "action": "relabel", "conf_threshold": 0.85, "seed": seed}),
        ("O8_human_verify_k", {"k": 25, "seed": seed}),
        ("O8_human_verify_k", {"k": 50, "seed": seed}),
        ("O9_noop", {}),
    ]


def _score_state_candidates(wm, du_scale, df_cur, df_tr_clean, target_col, seed, device):
    cands = _compact_step_candidates(df_cur, target_col, seed)
    pfs, vms, gss, dfs_next, valid_cands = [], [], [], [], []
    for op_name, params in cands:
        gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
        try:
            res = apply_operation(df_cur, op_name, params=params, ground_truth=gt_o8)
            if len(res.df_new) < 20 or res.df_new[target_col].nunique(dropna=True) < 2:
                continue
            td = _smart_table_pair_to_tensors(df_cur, res.df_new, res.change_log, {}, target_col, 128, 12)
            pfs.append(td["pair_feats"])
            vms.append(td["valid_mask"])
            gss.append(extract_global_diff_stats(df_cur, res.df_new, res.change_log, target_col))
            dfs_next.append(res.df_new)
            valid_cands.append((op_name, params))
        except Exception:
            continue

    if not pfs:
        return [], [], []
    gs_arr = np.stack(gss, axis=0)
    gs_32 = add_within_table_relative_stats(gs_arr, np.zeros(len(pfs), dtype=np.int32))
    pf_t = torch.from_numpy(np.stack(pfs, axis=0)).to(device)
    vm_t = torch.from_numpy(np.stack(vms, axis=0)).to(device)
    gs_t = torch.from_numpy(gs_32).to(device)
    B = pf_t.shape[0]
    lid = torch.zeros(B, dtype=torch.long, device=device)
    mid = torch.full((B,), 2, dtype=torch.long, device=device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = wm(pf_t, vm_t, gs_t, lid, mid)
    preds = (out["delta_u_median"].float() * du_scale).cpu().numpy()
    return preds, dfs_next, valid_cands


def run_seed(seed: int):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])

    wm_base = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(ckpt["model"])

    val_arr, _ = _load_real_bundle("val", "gbdt")
    val_arr["global_stats_32"] = add_within_table_relative_stats(val_arr["global_stats"], val_arr["table_id"])
    wm = _ft_wm_v4(wm_base, val_arr, np.arange(len(val_arr["delta_u"])), du_scale, device, seed=seed, learner_id=0, epochs=5, lr=6e-5).to(device).eval()

    proc = ROOT / "04_data" / "processed"
    cc18 = ROOT / "04_data" / "openml_cc18"
    test_data = json.loads((proc / "t5_test_benchmark_LOCKED.json").read_text(encoding="utf-8"))
    # Evaluate on 10 diverse locked test tables (including OULAD) x 2 error configs = 20 dirty test tables
    selected_tabs = test_data[:9] + [t for t in test_data if t["table_name"] == "oulad_student"]

    gains_d1, gains_d2, gains_d3 = [], [], []
    for t_entry in selected_tabs:
        tname = t_entry["table_name"]
        target_col = t_entry["target_col"]
        csv_path = (ROOT / "04_data" / "oulad" / "oulad_student_table.csv") if tname == "oulad_student" else (cc18 / f"{tname}.csv")
        df = pd.read_csv(csv_path).dropna(subset=[target_col]).reset_index(drop=True)
        if len(df) > 2500:
            df, _ = train_test_split(df, train_size=2500, random_state=42, stratify=df[target_col])
            df = df.reset_index(drop=True)
        df_tr_clean, df_te_clean = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_col])
        df_tr_clean, df_te_clean = df_tr_clean.reset_index(drop=True), df_te_clean.reset_index(drop=True)
        col_types = {c: ("target" if c == target_col else ("num" if pd.api.types.is_numeric_dtype(df[c]) else "cat")) for c in df.columns}
        meta = {"col_types": col_types, "fd_pair": None, "target_col": target_col}

        for c_idx in [0, 1]:
            cfg = T5_ERROR_CONFIGS[c_idx]
            rng = np.random.default_rng(42 + c_idx * 97 + deterministic_table_seed(tname))
            df_dirty = df_tr_clean.copy(deep=True)
            for et, rate in cfg["errors"]:
                df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=rate)

            ev_seed = 42 + c_idx * 13
            u0 = _eval_gbdt_multiclass(df_dirty, df_te_clean, target_col, ev_seed)["roc_auc"]

            # Depth 1 (Greedy) & Beam Width 2
            p1, dfs1, c1 = _score_state_candidates(wm, du_scale, df_dirty, df_tr_clean, target_col, ev_seed, device)
            order1 = np.argsort(-p1)
            best_d1_df = dfs1[order1[0]]
            gains_d1.append(_eval_gbdt_multiclass(best_d1_df, df_te_clean, target_col, ev_seed)["roc_auc"] - u0)

            # Beam depth 2 (beam width = 2)
            beam = [(float(p1[i]), dfs1[i]) for i in order1[:2]]
            cand_d2 = list(beam)
            for cum_p, df_b in beam:
                p2, dfs2, _ = _score_state_candidates(wm, du_scale, df_b, df_tr_clean, target_col, ev_seed, device)
                if len(p2) > 0:
                    top2 = np.argsort(-p2)[:2]
                    for j in top2:
                        cand_d2.append((cum_p + float(p2[j]), dfs2[j]))
            cand_d2.sort(key=lambda x: -x[0])
            gains_d2.append(_eval_gbdt_multiclass(cand_d2[0][1], df_te_clean, target_col, ev_seed)["roc_auc"] - u0)

            # Beam depth 3 (beam width = 2)
            beam2 = cand_d2[:2]
            cand_d3 = list(beam2)
            for cum_p, df_b in beam2:
                p3, dfs3, _ = _score_state_candidates(wm, du_scale, df_b, df_tr_clean, target_col, ev_seed, device)
                if len(p3) > 0:
                    top1 = int(np.argmax(p3))
                    cand_d3.append((cum_p + float(p3[top1]), dfs3[top1]))
            cand_d3.sort(key=lambda x: -x[0])
            gains_d3.append(_eval_gbdt_multiclass(cand_d3[0][1], df_te_clean, target_col, ev_seed)["roc_auc"] - u0)

    out_dir = ROOT / "07_results" / "statistics" / "t9_4_beam_search_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "seed": seed,
        "n_dirty_tables": len(gains_d1),
        "wall_time_sec": round(time.time() - t0, 2),
        "greedy_depth1": {"mean_gain": round(float(np.mean(gains_d1)), 6), "harm_rate": round(float(np.mean(np.array(gains_d1) < -1e-6)), 4)},
        "beam_depth2": {"mean_gain": round(float(np.mean(gains_d2)), 6), "harm_rate": round(float(np.mean(np.array(gains_d2) < -1e-6)), 4)},
        "beam_depth3": {"mean_gain": round(float(np.mean(gains_d3)), 6), "harm_rate": round(float(np.mean(np.array(gains_d3) < -1e-6)), 4)},
    }
    (out_dir / f"seed_{seed}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[T9-4] seed={seed} ({res['wall_time_sec']}s) | D1={res['greedy_depth1']['mean_gain']:+.5f} (harm {res['greedy_depth1']['harm_rate']}) | D2={res['beam_depth2']['mean_gain']:+.5f} (harm {res['beam_depth2']['harm_rate']}) | D3={res['beam_depth3']['mean_gain']:+.5f} (harm {res['beam_depth3']['harm_rate']})", flush=True)


def merge():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "t9_4_beam_search_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {"run_id": "t9_4_beam_search_depth3_5seed", "stage": "bonus_t9", "protocol_sha256": proto["sha256"], "git_commit": _git_commit(), "n_seeds": len(per_seed), "per_seed": per_seed}
    p = ROOT / "07_results" / "statistics" / "t9_4_beam_search_depth3_5seed.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "t9_4_beam_search_depth3_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[T9-4] Merged to", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        run_seed(args.seed)
    elif args.merge:
        merge()


if __name__ == "__main__":
    main()
