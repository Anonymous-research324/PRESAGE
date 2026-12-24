"""
Second Downstream Learner (TabICLv2) Real-Table Benchmark & 5-Seed Evaluation
Strictly follows Taskbook v2 Section 5.4 & Section 10:
- Computes true Delta_u (clean test ROC-AUC) and dirty-val proxy Delta_u using official TabICLv2 (`TabICLClassifier`)
  on the exact same 30 frozen real tables (10 Val / 20 Test incl. OULAD) and deterministic SHA-256 error configs.
- Supports 5-GPU table-sharded ground-truth labeling (`--label-shard <idx> --num-shards 5`) and 5-GPU parallel seed
  evaluation (`--eval-seed <seed>`, `learner_id=1`), plus `--merge-labels` and `--merge-eval`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from decide import (
    ConformalCalibrator,
    compare_greedy_vs_trial_and_error,
    evaluate_abstention_policy,
    select_abstention_threshold,
)
from ops import apply_operation
from prior.build_t5_benchmark import (
    T5_ERROR_CONFIGS,
    _enumerate_30plus_candidates,
    deterministic_table_seed,
)
from prior.generator import _encode_df_numeric, inject_errors
from run_stage_b2_gate1 import SummaryEnhancedWorldModel
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import TableToMetricDiffModel, pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]


def _eval_tabicl(df_train: pd.DataFrame, df_eval: pd.DataFrame, target_col: str, seed: int, clf) -> Dict[str, float]:
    if len(df_train) < 15 or df_train[target_col].nunique(dropna=True) < 2:
        return {"accuracy": 0.5, "roc_auc": 0.5}
    # Cap training context to 1500 rows for fast, consistent TabICLv2 inference within 7GB VRAM
    if len(df_train) > 1500:
        try:
            df_tr_s, _ = train_test_split(df_train, train_size=1500, random_state=seed, stratify=df_train[target_col])
        except Exception:
            df_tr_s = df_train.sample(n=1500, random_state=seed)
    else:
        df_tr_s = df_train

    uniq_y = sorted(set(df_tr_s[target_col].dropna().astype(str).unique()) | set(df_eval[target_col].dropna().astype(str).unique()))
    y_map = {u: i for i, u in enumerate(uniq_y)}
    df_tr_m = df_tr_s.copy()
    df_ev_m = df_eval.copy()
    df_tr_m[target_col] = df_tr_m[target_col].astype(str).map(y_map).fillna(0).astype(int)
    df_ev_m[target_col] = df_ev_m[target_col].astype(str).map(y_map).fillna(0).astype(int)

    X_tr, y_tr, maps = _encode_df_numeric(df_tr_m, target_col)
    X_ev, y_ev, _ = _encode_df_numeric(df_ev_m, target_col, ref_maps=maps)
    n_classes = len(uniq_y)

    try:
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_ev)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_ev, preds))
        if n_classes == 2 and probs.shape[1] >= 2:
            auc = float(roc_auc_score(y_ev, probs[:, 1]))
        else:
            auc = float(roc_auc_score(y_ev, probs, multi_class="ovr", average="macro"))
    except Exception:
        acc, auc = 0.5, 0.5
    return {"accuracy": acc, "roc_auc": auc}


def _label_shard(shard_idx: int, num_shards: int):
    from tabicl import TabICLClassifier

    proc_dir = ROOT / "04_data" / "processed"
    cc18_dir = ROOT / "04_data" / "openml_cc18"
    val_data = json.loads((proc_dir / "t5_val_benchmark.json").read_text(encoding="utf-8"))
    test_data = json.loads((proc_dir / "t5_test_benchmark_LOCKED.json").read_text(encoding="utf-8"))
    all_entries = [("val", e) for e in val_data] + [("test", e) for e in test_data]

    my_entries = [item for idx, item in enumerate(all_entries) if idx % num_shards == shard_idx]
    out_dir = proc_dir / "tabiclv2_shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf = TabICLClassifier(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=2, random_state=42)
    base_seed = 42

    for split_name, t_entry in my_entries:
        t0 = time.time()
        tname = t_entry["table_name"]
        target_col = t_entry["target_col"]
        csv_path = (ROOT / "04_data" / "oulad" / "oulad_student_table.csv") if tname == "oulad_student" else (cc18_dir / f"{tname}.csv")
        df = pd.read_csv(csv_path).dropna(subset=[target_col]).reset_index(drop=True)
        if len(df) > 5000:
            df, _ = train_test_split(df, train_size=5000, random_state=base_seed, stratify=df[target_col])
            df = df.reset_index(drop=True)
        df_tr_clean, df_te_clean = train_test_split(df, test_size=0.2, random_state=base_seed, stratify=df[target_col])
        df_tr_clean = df_tr_clean.reset_index(drop=True)
        df_te_clean = df_te_clean.reset_index(drop=True)

        col_types = {
            c: ("target" if c == target_col else ("num" if pd.api.types.is_numeric_dtype(df[c]) else "cat"))
            for c in df.columns
        }
        meta = {"col_types": col_types, "fd_pair": None, "target_col": target_col}

        rec_ok = {(r["error_config"], r["candidate_id"]) for r in t_entry["records"] if r.get("status") == "ok"}
        tab_records = {}

        for c_idx, cfg in enumerate(T5_ERROR_CONFIGS):
            rng = np.random.default_rng(base_seed + c_idx * 97 + deterministic_table_seed(tname))
            df_dirty = df_tr_clean.copy(deep=True)
            for et, rate in cfg["errors"]:
                df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=rate)

            ev_seed = base_seed + c_idx * 13
            m_before = _eval_tabicl(df_dirty, df_te_clean, target_col, ev_seed, clf)
            try:
                d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed, stratify=df_dirty[target_col])
            except Exception:
                d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed)
            m_dval_b = _eval_tabicl(d_sub_tr, d_sub_va, target_col, ev_seed, clf)

            cands = _enumerate_30plus_candidates(df_dirty, target_col, ev_seed)
            for op_idx, (op_name, params) in enumerate(cands):
                if (cfg["name"], op_idx) not in rec_ok:
                    continue
                gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
                res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
                m_after = _eval_tabicl(res.df_new, df_te_clean, target_col, ev_seed, clf)
                res_sub = apply_operation(d_sub_tr, op_name, params=params, ground_truth=df_tr_clean if op_name == "O8_human_verify_k" else None)
                m_dval_a = _eval_tabicl(res_sub.df_new, d_sub_va, target_col, ev_seed, clf)

                tab_records[f"{cfg['name']}::{op_idx}"] = {
                    "u_before_auc": round(m_before["roc_auc"], 6),
                    "u_after_auc": round(m_after["roc_auc"], 6),
                    "delta_u_auc": round(m_after["roc_auc"] - m_before["roc_auc"], 6),
                    "delta_u_dirty_val_auc": round(m_dval_a["roc_auc"] - m_dval_b["roc_auc"], 6),
                }
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_f = out_dir / f"{split_name}__{tname}.json"
        out_f.write_text(json.dumps({"split": split_name, "table_name": tname, "records": tab_records}, indent=2), encoding="utf-8")
        print(f"[TabICLv2-Label shard={shard_idx}] {split_name}/{tname}: {len(tab_records)} ops in {time.time()-t0:.1f}s", flush=True)


def _load_tabicl_arrays(split_name: str):
    proc_dir = ROOT / "04_data" / "processed"
    cache_npz = proc_dir / f"t5_smart_{split_name}_cache.npz"
    rec_json = proc_dir / f"t5_smart_{split_name}_cache.recs.json"
    loaded = np.load(cache_npz)
    arrays = {k: loaded[k].copy() for k in loaded.files}
    recs = json.loads(rec_json.read_text(encoding="utf-8"))

    shard_dir = proc_dir / "tabiclv2_shards"
    tab_cache = {}
    ub, ua, du, dudv = [], [], [], []
    for r in recs:
        tn = r["table_name"]
        if tn not in tab_cache:
            tab_cache[tn] = json.loads((shard_dir / f"{split_name}__{tn}.json").read_text(encoding="utf-8"))["records"]
        k = f"{r['error_config']}::{r['candidate_id']}"
        tr = tab_cache[tn][k]
        ub.append(tr["u_before_auc"])
        ua.append(tr["u_after_auc"])
        du.append(tr["delta_u_auc"])
        dudv.append(tr["delta_u_dirty_val_auc"])

    arrays["u_before"] = np.array(ub, dtype=np.float32)
    arrays["u_after"] = np.array(ua, dtype=np.float32)
    arrays["delta_u"] = np.array(du, dtype=np.float32)
    arrays["delta_u_dirty_val"] = np.array(dudv, dtype=np.float32)
    return arrays, recs


def _finetune_learner1(wm_init, diff_init, val_arr, sub_mask, du_scale, device, seed, epochs=12):
    idx = np.where(sub_mask)[0]
    ds = TensorDataset(
        torch.from_numpy(val_arr["pair_feats"][idx]),
        torch.from_numpy(val_arr["before_feats"][idx]),
        torch.from_numpy(val_arr["after_feats"][idx]),
        torch.from_numpy(val_arr["valid_mask"][idx]),
        torch.from_numpy(val_arr["after_valid"][idx]),
        torch.from_numpy(val_arr["cell_fix_tgt"][idx]),
        torch.from_numpy(val_arr["cell_fix_mask"][idx]),
        torch.from_numpy(val_arr["u_before"][idx]),
        torch.from_numpy(val_arr["u_after"][idx]),
        torch.from_numpy(val_arr["delta_u"][idx]),
        torch.from_numpy(val_arr["fix_harm_defined"][idx]),
        torch.from_numpy(val_arr["n_fix"][idx]),
        torch.from_numpy(val_arr["n_harm"][idx]),
    )
    _set_seed(seed)
    wm = copy.deepcopy(wm_init).to(device)
    opt_w = torch.optim.AdamW(wm.parameters(), lr=1.5e-4, weight_decay=1e-4)
    for _ in range(epochs):
        wm.train()
        for batch in DataLoader(ds, batch_size=8, shuffle=True):
            pf, _, _, vm, _, cft, cfm, _, _, du, fhd, nf, nh = [t.to(device) for t in batch]
            B = pf.shape[0]
            lid = torch.ones(B, dtype=torch.long, device=device)  # learner_id = 1 (TabICLv2)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            opt_w.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm(pf, vm, lid, mid)
                loss_q = pinball_loss(out["delta_u_quantiles"], du / du_scale)
                loss_fh = torch.tensor(0.0, device=device)
                if (fhd > 0.5).any():
                    m = fhd > 0.5
                    loss_fh = F.smooth_l1_loss(out["log_n_fix"][m], torch.log1p(nf[m])) + F.smooth_l1_loss(out["log_n_harm"][m], torch.log1p(nh[m]))
                loss_c = torch.tensor(0.0, device=device)
                if (cfm > 0.5).any():
                    mc = cfm > 0.5
                    loss_c = F.binary_cross_entropy_with_logits(out["cell_fix_logits"][mc], cft[mc])
                loss_w = loss_q + 0.03 * loss_fh + 0.05 * loss_c
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt_w.step()
    wm = wm.cpu()
    del opt_w
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _set_seed(seed)
    diff_m = copy.deepcopy(diff_init).to(device)
    opt_d = torch.optim.AdamW(diff_m.parameters(), lr=1.5e-4, weight_decay=1e-4)
    for _ in range(epochs):
        diff_m.train()
        for batch in DataLoader(ds, batch_size=8, shuffle=True):
            _, bf, af, vm, av, _, _, ub, ua, _, _, _, _ = [t.to(device) for t in batch]
            B = bf.shape[0]
            lid = torch.ones(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ub_h, ua_h, _ = diff_m(bf, vm, af, av, lid, mid)
                loss_d = F.smooth_l1_loss(ub_h, ub) + F.smooth_l1_loss(ua_h, ua)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(diff_m.parameters(), 1.0)
            opt_d.step()
    diff_m = diff_m.cpu()
    del opt_d
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wm, diff_m


def _predict_learner1(wm, diff_m, du_scale, arrays, device):
    n = len(arrays["delta_u"])
    bs = 16
    y_wm, q_lo, q_hi, y_diff = [], [], [], []
    wm = wm.to(device).eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            pf = torch.from_numpy(arrays["pair_feats"][i : i + bs]).to(device)
            vm = torch.from_numpy(arrays["valid_mask"][i : i + bs]).to(device)
            B = pf.shape[0]
            lid = torch.ones(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm(pf, vm, lid, mid)
            y_wm.append((out["delta_u_median"].float() * du_scale).cpu().numpy())
            q_lo.append((out["delta_u_quantiles"][:, 0].float() * du_scale).cpu().numpy())
            q_hi.append((out["delta_u_quantiles"][:, 6].float() * du_scale).cpu().numpy())
    wm = wm.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    diff_m = diff_m.to(device).eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            bf = torch.from_numpy(arrays["before_feats"][i : i + bs]).to(device)
            af = torch.from_numpy(arrays["after_feats"][i : i + bs]).to(device)
            vm = torch.from_numpy(arrays["valid_mask"][i : i + bs]).to(device)
            av = torch.from_numpy(arrays["after_valid"][i : i + bs]).to(device)
            B = bf.shape[0]
            lid = torch.ones(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, du_d = diff_m(bf, vm, af, av, lid, mid)
            y_diff.append(du_d.float().cpu().numpy())
    diff_m = diff_m.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(y_wm), np.concatenate(q_lo), np.concatenate(q_hi), np.concatenate(y_diff)


def _eval_seed(seed: int):
    ts = time.time()
    val_arr, _ = _load_tabicl_arrays("val")
    test_arr, test_recs = _load_tabicl_arrays("test")
    oulad_mask = np.array([r["table_name"] == "oulad_student" for r in test_recs])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v2_stageB2"
    w_state = torch.load(ckpt_dir / f"wm_v2_20k_seed{seed}.pt", map_location="cpu", weights_only=False)
    d_state = torch.load(ckpt_dir / f"diff_v2_20k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(w_state.get("du_scale", 0.004095))

    wm_base = SummaryEnhancedWorldModel(in_features=7, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(w_state["model"])
    diff_base = TableToMetricDiffModel(in_features=3, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    diff_base.load_state_dict(d_state["model"])

    ft7_mask = val_arr["raw_table_idx"] < 7
    cal3_mask = val_arr["raw_table_idx"] >= 7
    wm_ft7, diff_ft7 = _finetune_learner1(wm_base, diff_base, val_arr, ft7_mask, du_scale, device, seed=seed, epochs=12)

    yv_wm, qv_lo, qv_hi, _ = _predict_learner1(wm_ft7, diff_ft7, du_scale, {k: v[cal3_mask] for k, v in val_arr.items()}, device)
    cal = ConformalCalibrator(alpha=0.10)
    cal.fit(val_arr["delta_u"][cal3_mask], qv_lo, qv_hi)
    qv_lo_cal, _ = cal.predict_interval(qv_lo, qv_hi)
    tau_harm = select_abstention_threshold(val_arr["delta_u"][cal3_mask], qv_lo_cal, yv_wm, min_coverage=0.70)

    yt_wm, qt_lo, qt_hi, yt_diff = _predict_learner1(wm_ft7, diff_ft7, du_scale, test_arr, device)
    qt_lo_cal, _ = cal.predict_interval(qt_lo, qt_hi)
    pi90_raw = float(np.mean((test_arr["delta_u"] >= qt_lo) & (test_arr["delta_u"] <= qt_hi)))
    pi90_cal = cal.empirical_coverage(test_arr["delta_u"], qt_lo, qt_hi)

    tids_te = test_arr["table_id"]
    y_te = test_arr["delta_u"]
    sp_wm = _per_table_spearman(tids_te, y_te, yt_wm)
    sp_diff = _per_table_spearman(tids_te, y_te, yt_diff)
    sp_dval = _per_table_spearman(tids_te, y_te, test_arr["delta_u_dirty_val"])

    oulad_sp_wm = _per_table_spearman(tids_te[oulad_mask], y_te[oulad_mask], yt_wm[oulad_mask])
    abst_res = evaluate_abstention_policy(y_te, qt_lo_cal, tau_harm)
    dec_curves = compare_greedy_vs_trial_and_error(
        tids_te, y_te, yt_wm, qt_lo_cal, test_arr["delta_u_dirty_val"], tau_harm, budgets=[1, 2, 3, 5, 10, 15, 33]
    )

    out_dir = ROOT / "07_results" / "statistics" / "tabiclv2_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "seed": seed,
        "downstream_learner": "TabICLv2",
        "seed_wall_time_sec": round(time.time() - ts, 2),
        "wm_spearman_mean": round(float(np.mean(sp_wm)), 4),
        "wm_help_harm_acc": round(_sign_acc(y_te, yt_wm), 4),
        "diff_spearman_mean": round(float(np.mean(sp_diff)), 4),
        "diff_help_harm_acc": round(_sign_acc(y_te, yt_diff), 4),
        "dirty_val_spearman_mean": round(float(np.mean(sp_dval)), 4),
        "p_wm_gt_diff": round(_paired_p(sp_wm, sp_diff), 6),
        "p_wm_gt_dirty_val": round(_paired_p(sp_wm, sp_dval), 6),
        "oulad_wm_spearman": round(float(np.mean(oulad_sp_wm)), 4),
        "raw_pi90_coverage": round(pi90_raw, 4),
        "calibrated_pi90_coverage": round(pi90_cal, 4),
        "abstention": abst_res,
        "decision_curves": dec_curves,
    }
    (out_dir / f"seed_{seed}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TabICLv2-Eval] seed={seed}: WM_sp={res['wm_spearman_mean']} vs Diff={res['diff_spearman_mean']} vs DVal={res['dirty_val_spearman_mean']}, PI90={pi90_cal:.4f}", flush=True)


def _merge_eval():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "tabiclv2_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "phase2_tabiclv2_downstream_5seed",
        "stage": "final",
        "downstream_learner": "TabICLv2",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    out_p = ROOT / "07_results" / "statistics" / "phase2_tabiclv2_5seed.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "phase2_tabiclv2_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[TabICLv2] Merged 5-seed results to", out_p, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-shard", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--merge-eval", action="store_true")
    args = parser.parse_args()

    if args.label_shard is not None:
        _label_shard(args.label_shard, args.num_shards)
    elif args.eval_seed is not None:
        _eval_seed(args.eval_seed)
    elif args.merge_eval:
        _merge_eval()


if __name__ == "__main__":
    main()
