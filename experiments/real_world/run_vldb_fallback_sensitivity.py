"""
AUC-Fallback Sensitivity Analysis (5 Seeds, 5 GPUs, Source-Table 5-Fold PRESAGE+):
Excludes the exact 9 degenerate-table test candidates (0.46%: 6 O4 deduplications +
3 O2 row deletions across 9 configs where both evaluators return 0.5) BEFORE
recomputing relative stats and cross-candidate scoring, then re-evaluates ranking,
calibration, matched-retention screening, and 100-perm budget replay on all 1,967
remaining test candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats
from decide import select_abstention_threshold
from eval_wm_v3_real_world import _load_real_bundle
from run_vldb_unified_eval import (
    BUDGETS_FULL,
    SEEDS,
    _ms,
    _run_source_table_5fold,
    _subset_bundle,
    compare_randomized_decision,
    evaluate_matched_retention_screening,
)
from run_wm_v4_plus_h1_h2_target import LocallyScaledCQR, _compute_local_scale
from train_and_eval_gate1 import _git_commit, _per_table_spearman, _sign_acc

SHARD_DIR = ROOT / "07_results" / "statistics" / "vldb_fallback_sens_shards"
OUT_PATH = ROOT / "07_results" / "statistics" / "vldb_fallback_sensitivity_5seed.json"


def _get_fallback_mask_test(te_recs) -> np.ndarray:
    """Identify the exact 9 degenerate-table test candidates (u_after_auc == 0.5)."""
    raw = json.loads((ROOT / "04_data" / "processed" / "t5_test_benchmark_LOCKED.json").read_text())
    fb_keys = set()
    for t in raw:
        for r in t["records"]:
            if r.get("status") == "ok" and r.get("u_after_auc") == 0.5:
                fb_keys.add((t["table_name"], r["error_config"], int(r["candidate_id"])))
    mask = np.array(
        [(r["table_name"], r["error_config"], int(r["candidate_id"])) in fb_keys for r in te_recs],
        dtype=bool,
    )
    assert int(mask.sum()) == 9, f"Expected 9 fallback test candidates, found {mask.sum()}"
    return mask


def run_seed(seed: int):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])
    wm_base = CrossCandidateWorldModelV4(
        in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1
    )
    wm_base.load_state_dict(ckpt["model"])

    res = {"seed": seed, "learners": {}}
    for lrn, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        va_full, _ = _load_real_bundle("val", lrn)
        te_full, te_recs = _load_real_bundle("test", lrn)
        va_full["global_stats_32"] = add_within_table_relative_stats(va_full["global_stats"], va_full["table_id"])
        fb_mask = _get_fallback_mask_test(te_recs)
        te_clean = _subset_bundle(te_full, ~fb_mask)

        oof_y, oof_m, oof_lo, oof_hi, oof_tid, te_m, te_lo, te_hi = _run_source_table_5fold(
            wm_base, va_full, te_clean, du_scale, device, seed, lid
        )
        tids_te = te_clean["table_id"]
        y_te = te_clean["delta_u"]

        sc_va = _compute_local_scale(oof_tid, oof_m, oof_lo, oof_hi)
        sc_te = _compute_local_scale(tids_te, te_m, te_lo, te_hi)
        cqr = LocallyScaledCQR(alpha=0.10)
        cqr.fit(oof_y, oof_lo, oof_hi, sc_va)

        test_cal_pi90 = cqr.empirical_coverage(y_te, te_lo, te_hi, sc_te)
        oof_lo_cal, _ = cqr.predict_interval(oof_lo, oof_hi, sc_va)
        te_lo_cal, _ = cqr.predict_interval(te_lo, te_hi, sc_te)
        tau_harm = float(select_abstention_threshold(oof_y, oof_lo_cal, oof_m, min_coverage=0.70))

        screen_cmp = evaluate_matched_retention_screening(tids_te, y_te, te_m, te_lo_cal, tau_harm)
        replay = compare_randomized_decision(
            tids_te, y_te, te_m, te_lo_cal, te_clean["delta_u_dirty_val"], tau_harm, BUDGETS_FULL, n_perms=100, perm_seed=seed + 2027
        )
        proxy_sp = float(np.mean(_per_table_spearman(tids_te, y_te, te_clean["delta_u_dirty_val"])))

        res["learners"][lrn] = {
            "n_test_remaining": int(len(y_te)),
            "proxy_spearman": round(proxy_sp, 4),
            "spearman": round(float(np.mean(_per_table_spearman(tids_te, y_te, te_m))), 4),
            "help_harm_acc": round(float(_sign_acc(y_te, te_m)), 4),
            "test_cal_pi90": round(test_cal_pi90, 4),
            "screening_vs_matched_median": screen_cmp,
            "full_pool_100perm": replay,
        }
        print(
            f"[FB-Sens seed={seed} {lrn}] n={len(y_te)} Proxy={proxy_sp:.4f} PRESAGE+={res['learners'][lrn]['spearman']:.4f} "
            f"PI90={test_cal_pi90:.4f} B5_wm={replay['budgets']['5']['wm_mean_gain']*1e4:+.2f} "
            f"B5_med={replay['budgets']['5']['matched_median_mean_gain']*1e4:+.2f} "
            f"B5_rnd={replay['budgets']['5']['rand_trial_mean_gain']*1e4:+.2f}",
            flush=True,
        )

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    res["wall_time_sec"] = round(time.time() - t0, 1)
    (SHARD_DIR / f"seed_{seed}.json").write_text(json.dumps(res, indent=2))


def merge():
    per_seed = [json.loads((SHARD_DIR / f"seed_{s}.json").read_text()) for s in SEEDS]
    summary = {}
    for lrn in ["gbdt", "tabiclv2"]:
        xs = [s["learners"][lrn] for s in per_seed]
        s_lrn = {
            "n_test_remaining": xs[0]["n_test_remaining"],
            "proxy_spearman": xs[0]["proxy_spearman"],
            "spearman": _ms([x["spearman"] for x in xs]),
            "help_harm_acc": _ms([x["help_harm_acc"] for x in xs]),
            "test_cal_pi90": _ms([x["test_cal_pi90"] for x in xs]),
            "delta_harm_cqr": _ms([x["screening_vs_matched_median"]["delta_harm_cqr"] for x in xs]),
            "full_pool_100perm": {},
        }
        for b in [str(v) for v in BUDGETS_FULL]:
            s_lrn["full_pool_100perm"][b] = {
                "wm": _ms([x["full_pool_100perm"]["budgets"][b]["wm_mean_gain"] for x in xs]),
                "matched_median": _ms([x["full_pool_100perm"]["budgets"][b]["matched_median_mean_gain"] for x in xs]),
                "rand_trial": _ms([x["full_pool_100perm"]["budgets"][b]["rand_trial_mean_gain"] for x in xs]),
            }
        summary[lrn] = s_lrn

    OUT_PATH.write_text(json.dumps({
        "run_id": "vldb_fallback_sensitivity_5seed",
        "git_commit": _git_commit(),
        "excluded_candidates": 9,
        "summary": summary,
        "per_seed": per_seed,
    }, indent=2))
    print(f"[FB-Sens] Merged into {OUT_PATH}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge()
    elif args.seed is not None:
        run_seed(args.seed)


if __name__ == "__main__":
    main()
