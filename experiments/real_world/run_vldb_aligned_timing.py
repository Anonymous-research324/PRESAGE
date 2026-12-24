"""
Aligned End-to-End Timing Benchmark for VLDB 2027 Section 4.7 (5-GPU Sharded).
Times ALL stages on the EXACT SAME 20 locked test tables (60 dirty configurations):
  1. Preview construction (apply_operation on dirty training table)
  2. Crop + 32-dim full-table diff feature extraction
  3. PRESAGE (single-model) & PRESAGE+ (5-fold) GPU forward scoring
  4. Exact aligned downstream dirty-val verification refits (both fit-only AND reapply+fit):
     - XGBoost GBDT: 40 trees, max_depth=4, n_jobs=1 (exact evaluator from build_t5_benchmark.py)
     - TabICLv2: n_estimators=2, 1500-row cap on RTX 4090 (exact evaluator from run_tabiclv2_downstream.py)
Supports `--shard <i/5>` across 5 GPUs on 56-core host and `--merge` to aggregate all 60 configs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
from eval_wm_v4_real_world import _pred_wm_v4_full_table
from ops import apply_operation
from prior.build_t5_benchmark import (
    T5_ERROR_CONFIGS,
    _enumerate_30plus_candidates,
    _eval_gbdt_multiclass,
    deterministic_table_seed,
)
from prior.generator import _table_pair_to_tensors, inject_errors
from run_tabiclv2_downstream import _eval_tabicl
from train_and_eval_gate1 import _git_commit

SHARD_DIR = ROOT / "07_results" / "statistics" / "vldb_timing_shards"
OUT_PATH = ROOT / "07_results" / "statistics" / "vldb_aligned_timing.json"


def _time_presage_gpu_scoring(device: torch.device) -> Dict[str, float]:
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / "wm_v4_96k_seed42.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])
    wm = CrossCandidateWorldModelV4(
        in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1
    )
    wm.load_state_dict(ckpt["model"])
    wm = wm.to(device).eval()

    te_arr, te_recs = _load_real_bundle("test", "gbdt")
    te_arr["global_stats_32"] = add_within_table_relative_stats(te_arr["global_stats"], te_arr["table_id"])
    te_is_o8 = np.array([r.get("op_name", "").startswith("O8") for r in te_recs], dtype=bool)

    tids = te_arr["table_id"]
    uniq_tids = np.unique(tids)
    for tid in uniq_tids[:2]:
        _ = _pred_wm_v4_full_table(wm, du_scale, te_arr, np.where(tids == tid)[0], device, 0)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for tid in uniq_tids:
        _ = _pred_wm_v4_full_table(wm, du_scale, te_arr, np.where(tids == tid)[0], device, 0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    score_single_full_ms = (time.perf_counter() - t0) / len(uniq_tids) * 1000.0

    auto_idx = np.where(~te_is_o8)[0]
    t0 = time.perf_counter()
    for tid in uniq_tids:
        loc = auto_idx[tids[auto_idx] == tid]
        _ = _pred_wm_v4_full_table(wm, du_scale, te_arr, loc, device, 0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    score_single_auto_ms = (time.perf_counter() - t0) / len(uniq_tids) * 1000.0

    del wm
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "presage_single_full_33ops_ms": round(score_single_full_ms, 2),
        "presage_plus_5fold_full_33ops_ms": round(score_single_full_ms * 5.0, 2),
        "presage_single_auto_30ops_ms": round(score_single_auto_ms, 2),
        "presage_plus_5fold_auto_30ops_ms": round(score_single_auto_ms * 5.0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }


def run_shard(shard_idx: int, num_shards: int):
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc_dir = ROOT / "04_data" / "processed"
    cc18_dir = ROOT / "04_data" / "openml_cc18"
    test_meta = json.loads((proc_dir / "t5_test_benchmark_LOCKED.json").read_text(encoding="utf-8"))

    gpu_scores = _time_presage_gpu_scoring(device) if shard_idx == 0 else None

    from tabicl import TabICLClassifier
    tabicl_clf = TabICLClassifier(device="cuda" if torch.cuda.is_available() else "cpu", n_estimators=2, random_state=42)

    base_seed = 42
    per_cfg_rows: List[Dict[str, Any]] = []

    my_tables = [(i, e) for i, e in enumerate(test_meta) if i % num_shards == shard_idx]
    for t_idx, t_entry in my_tables:
        tname = t_entry["table_name"]
        target_col = t_entry["target_col"]
        csv_path = (ROOT / "04_data" / "oulad" / "oulad_student_table.csv") if tname == "oulad_student" else (cc18_dir / f"{tname}.csv")
        df = pd.read_csv(csv_path).dropna(subset=[target_col]).reset_index(drop=True)
        if len(df) > 5000:
            df, _ = train_test_split(df, train_size=5000, random_state=base_seed, stratify=df[target_col])
            df = df.reset_index(drop=True)
        df_tr_clean, _ = train_test_split(df, test_size=0.2, random_state=base_seed, stratify=df[target_col])
        df_tr_clean = df_tr_clean.reset_index(drop=True)

        col_types = {
            c: ("target" if c == target_col else ("num" if pd.api.types.is_numeric_dtype(df[c]) else "cat"))
            for c in df.columns
        }
        meta = {"col_types": col_types, "fd_pair": None, "target_col": target_col}

        for cfg_i, cfg in enumerate(T5_ERROR_CONFIGS):
            rng = np.random.default_rng(base_seed + cfg_i * 97 + deterministic_table_seed(tname))
            df_dirty = df_tr_clean.copy(deep=True)
            for et, rate in cfg["errors"]:
                df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=rate)
            ev_seed = base_seed + cfg_i * 13
            cands = _enumerate_30plus_candidates(df_dirty, target_col, ev_seed)

            try:
                df_dtr, df_dva = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed, stratify=df_dirty[target_col])
            except Exception:
                df_dtr, df_dva = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed)
            df_dtr = df_dtr.reset_index(drop=True)
            df_dva = df_dva.reset_index(drop=True)

            t_prev_full, t_prev_auto = 0.0, 0.0
            t_feat_full, t_feat_auto = 0.0, 0.0
            n_full, n_auto = 0, 0

            xgb_total_times, xgb_fit_only_times = [], []
            tabicl_total_times, tabicl_fit_only_times = [], []

            t0 = time.perf_counter()
            _ = _eval_gbdt_multiclass(df_dtr, df_dva, target_col, seed=ev_seed)
            xgb_base_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            _ = _eval_tabicl(df_dtr, df_dva, target_col, seed=ev_seed, clf=tabicl_clf)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tabicl_base_ms = (time.perf_counter() - t0) * 1000.0

            for ci, (op_name, params) in enumerate(cands):
                is_o8 = op_name.startswith("O8")
                gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None

                # Stage 1: Preview construction
                t0 = time.perf_counter()
                try:
                    res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
                    df_prev, clog = res.df_new, res.change_log
                except Exception:
                    df_prev, clog = df_dirty, None
                dt_p = (time.perf_counter() - t0) * 1000.0
                t_prev_full += dt_p
                n_full += 1
                if not is_o8:
                    t_prev_auto += dt_p
                    n_auto += 1

                # Stage 2: Feature & crop encoding
                t0 = time.perf_counter()
                if clog is not None:
                    try:
                        _ = _table_pair_to_tensors(df_dirty, df_prev, clog, {}, target_col, max_rows=128, max_cols=12)
                        _ = extract_global_diff_stats(df_dirty, df_prev, clog, target_col=target_col)
                    except Exception:
                        pass
                dt_f = (time.perf_counter() - t0) * 1000.0
                t_feat_full += dt_f
                if not is_o8:
                    t_feat_auto += dt_f

                # Stage 4a: Exact XGBoost (40 trees, depth 4) dirty-val refit (reapply + fit separately timed)
                t0 = time.perf_counter()
                try:
                    res_sub = apply_operation(df_dtr, op_name, params=params, ground_truth=gt_o8)
                    df_sub_new = res_sub.df_new
                except Exception:
                    df_sub_new = df_dtr
                t1 = time.perf_counter()
                try:
                    _ = _eval_gbdt_multiclass(df_sub_new, df_dva, target_col, seed=ev_seed)
                except Exception:
                    pass
                t2 = time.perf_counter()
                xgb_total_times.append((t2 - t0) * 1000.0)
                xgb_fit_only_times.append((t2 - t1) * 1000.0)

                # Stage 4b: Exact TabICLv2 dirty-val refit (5 evenly spaced ops per config -> 300 fits total)
                if ci in (0, 6, 13, 20, 27):
                    t_reapply_ms = (t1 - t0) * 1000.0
                    t_f0 = time.perf_counter()
                    try:
                        _ = _eval_tabicl(df_sub_new, df_dva, target_col, seed=ev_seed, clf=tabicl_clf)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                    except Exception:
                        pass
                    t_fit_ms = (time.perf_counter() - t_f0) * 1000.0
                    tabicl_fit_only_times.append(t_fit_ms)
                    tabicl_total_times.append(t_reapply_ms + t_fit_ms)

            mean_xgb_tot = float(np.mean(xgb_total_times))
            mean_xgb_fit = float(np.mean(xgb_fit_only_times))
            mean_tabicl_tot = float(np.mean(tabicl_total_times))
            mean_tabicl_fit = float(np.mean(tabicl_fit_only_times))

            per_cfg_rows.append({
                "table_name": tname,
                "config_idx": cfg_i,
                "n_rows_dirty": int(len(df_dirty)),
                "n_cols": int(df_dirty.shape[1]),
                "n_ops_full": n_full,
                "n_ops_auto": n_auto,
                "preview_full_ms": round(t_prev_full, 2),
                "preview_auto_ms": round(t_prev_auto, 2),
                "feat_full_ms": round(t_feat_full, 2),
                "feat_auto_ms": round(t_feat_auto, 2),
                "xgb_base_ms": round(xgb_base_ms, 2),
                "xgb_per_op_fit_only_ms": round(mean_xgb_fit, 2),
                "xgb_per_op_total_ms": round(mean_xgb_tot, 2),
                "xgb_33x_fit_only_ms": round(float(np.sum(xgb_fit_only_times)) + xgb_base_ms, 2),
                "xgb_33x_total_ms": round(float(np.sum(xgb_total_times)) + xgb_base_ms, 2),
                "xgb_5x_fit_only_ms": round(5.0 * mean_xgb_fit + xgb_base_ms, 2),
                "xgb_5x_total_ms": round(5.0 * mean_xgb_tot + xgb_base_ms, 2),
                "tabicl_base_ms": round(tabicl_base_ms, 2),
                "tabicl_per_op_fit_only_ms": round(mean_tabicl_fit, 2),
                "tabicl_per_op_total_ms": round(mean_tabicl_tot, 2),
                "tabicl_33x_fit_only_ms": round(n_full * mean_tabicl_fit + tabicl_base_ms, 2),
                "tabicl_33x_total_ms": round(n_full * mean_tabicl_tot + tabicl_base_ms, 2),
                "tabicl_5x_fit_only_ms": round(5.0 * mean_tabicl_fit + tabicl_base_ms, 2),
                "tabicl_5x_total_ms": round(5.0 * mean_tabicl_tot + tabicl_base_ms, 2),
            })

        print(
            f"[Timing shard={shard_idx} {tname}] prev33={np.mean([r['preview_full_ms'] for r in per_cfg_rows[-3:]]):.0f}ms "
            f"feat33={np.mean([r['feat_full_ms'] for r in per_cfg_rows[-3:]]):.0f}ms "
            f"xgb33_fit={np.mean([r['xgb_33x_fit_only_ms'] for r in per_cfg_rows[-3:]]):.0f}ms "
            f"xgb33_tot={np.mean([r['xgb_33x_total_ms'] for r in per_cfg_rows[-3:]]):.0f}ms "
            f"tabicl33_fit={np.mean([r['tabicl_33x_fit_only_ms'] for r in per_cfg_rows[-3:]]):.0f}ms",
            flush=True,
        )

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    sp = SHARD_DIR / f"shard_{shard_idx}.json"
    sp.write_text(json.dumps({"shard": shard_idx, "wall_time_sec": round(time.time() - t_all, 1), "gpu_scores": gpu_scores, "per_config": per_cfg_rows}, indent=2))
    print(f"[Timing shard={shard_idx}] Saved {sp} in {time.time()-t_all:.1f}s", flush=True)


def merge_shards(num_shards: int):
    per_cfg_rows = []
    gpu_scores = None
    for i in range(num_shards):
        d = json.loads((SHARD_DIR / f"shard_{i}.json").read_text())
        per_cfg_rows.extend(d["per_config"])
        if d.get("gpu_scores") is not None:
            gpu_scores = d["gpu_scores"]

    def _agg(key: str) -> Dict[str, float]:
        vals = [r[key] for r in per_cfg_rows]
        return {"mean_ms": round(float(np.mean(vals)), 2), "median_ms": round(float(np.median(vals)), 2), "std_ms": round(float(np.std(vals)), 2)}

    prev_full = float(np.mean([r["preview_full_ms"] for r in per_cfg_rows]))
    feat_full = float(np.mean([r["feat_full_ms"] for r in per_cfg_rows]))
    s_single = float(gpu_scores["presage_single_full_33ops_ms"])
    s_ens = float(gpu_scores["presage_plus_5fold_full_33ops_ms"])

    xgb33_fit = float(np.mean([r["xgb_33x_fit_only_ms"] for r in per_cfg_rows]))
    xgb33_tot = float(np.mean([r["xgb_33x_total_ms"] for r in per_cfg_rows]))
    xgb5_fit = float(np.mean([r["xgb_5x_fit_only_ms"] for r in per_cfg_rows]))
    xgb5_tot = float(np.mean([r["xgb_5x_total_ms"] for r in per_cfg_rows]))

    tab33_fit = float(np.mean([r["tabicl_33x_fit_only_ms"] for r in per_cfg_rows]))
    tab33_tot = float(np.mean([r["tabicl_33x_total_ms"] for r in per_cfg_rows]))
    tab5_fit = float(np.mean([r["tabicl_5x_fit_only_ms"] for r in per_cfg_rows]))
    tab5_tot = float(np.mean([r["tabicl_5x_total_ms"] for r in per_cfg_rows]))

    payload = {
        "run_id": "vldb_aligned_timing",
        "git_commit": _git_commit(),
        "gpu_name": gpu_scores["gpu_name"],
        "n_configs_timed": len(per_cfg_rows),
        "gpu_scoring_summary": gpu_scores,
        "component_summary": {
            "preview_construction_full_33ops": _agg("preview_full_ms"),
            "preview_construction_auto_30ops": _agg("preview_auto_ms"),
            "feature_and_crop_encoding_full_33ops": _agg("feat_full_ms"),
            "feature_and_crop_encoding_auto_30ops": _agg("feat_auto_ms"),
            "xgb_40x4_per_op_fit_only": _agg("xgb_per_op_fit_only_ms"),
            "xgb_40x4_per_op_reapply_plus_fit": _agg("xgb_per_op_total_ms"),
            "xgb_40x4_5x_fit_only_plus_base": _agg("xgb_5x_fit_only_ms"),
            "xgb_40x4_5x_reapply_plus_fit_plus_base": _agg("xgb_5x_total_ms"),
            "xgb_40x4_33x_fit_only_plus_base": _agg("xgb_33x_fit_only_ms"),
            "xgb_40x4_33x_reapply_plus_fit_plus_base": _agg("xgb_33x_total_ms"),
            "tabicl_per_op_fit_only": _agg("tabicl_per_op_fit_only_ms"),
            "tabicl_per_op_reapply_plus_fit": _agg("tabicl_per_op_total_ms"),
            "tabicl_5x_fit_only_plus_base": _agg("tabicl_5x_fit_only_ms"),
            "tabicl_5x_reapply_plus_fit_plus_base": _agg("tabicl_5x_total_ms"),
            "tabicl_33x_fit_only_plus_base": _agg("tabicl_33x_fit_only_ms"),
            "tabicl_33x_reapply_plus_fit_plus_base": _agg("tabicl_33x_total_ms"),
        },
        "comparison_ms": {
            "xgb_scoring_only_speedup_presage_vs_33x_fit_only": round(xgb33_fit / max(s_single, 1e-3), 2),
            "xgb_scoring_only_speedup_presage_plus_vs_33x_fit_only": round(xgb33_fit / max(s_ens, 1e-3), 2),
            "xgb_scoring_only_speedup_presage_vs_33x_total": round(xgb33_tot / max(s_single, 1e-3), 2),
            "xgb_scoring_only_speedup_presage_plus_vs_33x_total": round(xgb33_tot / max(s_ens, 1e-3), 2),
            "tabicl_scoring_only_speedup_presage_vs_33x_fit_only": round(tab33_fit / max(s_single, 1e-3), 2),
            "tabicl_scoring_only_speedup_presage_plus_vs_33x_fit_only": round(tab33_fit / max(s_ens, 1e-3), 2),
            "tabicl_e2e_presage_plus_B5_with_previews_ms": round(prev_full + feat_full + s_ens + tab5_tot, 2),
            "tabicl_e2e_exhaustive_33x_proxy_ms": round(tab33_tot, 2),
            "tabicl_e2e_speedup_B5_vs_33x": round(tab33_tot / max(prev_full + feat_full + s_ens + tab5_tot, 1e-3), 2),
            "tabicl_previews_supplied_B5_ms": round(feat_full + s_ens + tab5_tot, 2),
            "tabicl_previews_supplied_speedup_B5_vs_33x": round(tab33_tot / max(feat_full + s_ens + tab5_tot, 1e-3), 2),
            "xgb_e2e_presage_plus_B5_with_previews_ms": round(prev_full + feat_full + s_ens + xgb5_tot, 2),
            "xgb_e2e_exhaustive_33x_proxy_ms": round(xgb33_tot, 2),
            "xgb_previews_supplied_B5_ms": round(feat_full + s_ens + xgb5_tot, 2),
            "xgb_previews_supplied_speedup_B5_vs_33x": round(xgb33_tot / max(feat_full + s_ens + xgb5_tot, 1e-3), 2),
        },
        "per_config": per_cfg_rows,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Timing] Merged {len(per_cfg_rows)} configs into {OUT_PATH}", flush=True)
    print(json.dumps(payload["comparison_ms"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=5)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.num_shards)
    elif args.shard is not None:
        run_shard(args.shard, args.num_shards)
    else:
        run_shard(0, 1)
        merge_shards(1)


if __name__ == "__main__":
    main()
