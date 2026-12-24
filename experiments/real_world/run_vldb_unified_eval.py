"""
Unified VLDB 2027 Strengthening Evaluation (5 Seeds, Source-Table GroupKFold):
1. Unifies Table 4, Table 9, Table 10, Table 11, and Figure 5 under ONE single PRESAGE+
   ensemble protocol: strict source-table-level 5-fold split (8 dev source tables train /
   2 dev source tables val, matching run_wm_v4_plus_h1_h2_target.py).
2. Computes the matched-retention median control (isolating CQR lower-bound screening vs
   median-only screening at identical per-configuration retention counts).
3. Evaluates truly reference-free PRESAGE+ with O8 excluded BEFORE encoding, relative
   summary computation, 5-fold adaptation, and OOF CQR calibration (eliminating any
   pre-scoring O8 leakage in cross-candidate attention or calibration).
Supports `--seed <S>` for 5-GPU parallel execution and `--merge` to aggregate all 5 seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats
from decide import evaluate_abstention_policy, select_abstention_threshold
from eval_wm_v3_real_world import _load_real_bundle
from eval_wm_v4_real_world import _pred_wm_v4_full_table
from run_wm_v4_plus_h1_h2_target import (
    LocallyScaledCQR,
    _compute_local_scale,
    _ft_full33_wm_v4,
)
from train_and_eval_gate1 import _git_commit, _per_table_spearman, _sign_acc

SEEDS = [42, 1024, 2025, 3407, 7777]
BUDGETS_FULL = [1, 2, 3, 5, 10, 33]
BUDGETS_AUTO = [1, 2, 3, 5, 10, 30]
SHARD_DIR = ROOT / "07_results" / "statistics" / "vldb_unified_shards"
OUT_PATH = ROOT / "07_results" / "statistics" / "vldb_unified_5seed.json"


def _subset_bundle(arr: dict, mask: np.ndarray) -> dict:
    """Subset every numpy array in a bundle dict by boolean mask and recompute relative stats."""
    sub = {}
    for k, v in arr.items():
        if isinstance(v, np.ndarray) and len(v) == len(mask):
            sub[k] = v[mask].copy()
        else:
            sub[k] = v
    sub["global_stats_32"] = add_within_table_relative_stats(sub["global_stats"], sub["table_id"])
    return sub


def compare_randomized_decision(
    table_ids: np.ndarray,
    true_delta_u: np.ndarray,
    wm_pred_med: np.ndarray,
    wm_q_lo_cal: np.ndarray,
    dirty_val_delta_u: np.ndarray,
    tau_harm: float,
    budgets: List[int],
    n_perms: int = 100,
    perm_seed: int = 2027,
) -> Dict[str, object]:
    """
    Compare PRESAGE+ (CQR lower-bound screening + median ranking), Matched-Retention Median-Only
    screening (same per-config retention count k_c, selected by top medians), and 100-Permutation
    Randomized Trial-and-Error. All use the same dirty-validation verifier with O9 fallback.
    """
    uniq_tids = np.unique(table_ids)
    rng = np.random.default_rng(perm_seed)
    curves: Dict[str, object] = {"n_permutations": n_perms, "budgets": {}}

    for b in budgets:
        wm_gains, wm_execs = [], []
        med_ctrl_gains, med_ctrl_execs = [], []
        te_perm_means = []

        for tid in uniq_tids:
            m = table_ids == tid
            yt, yp, qlo, ydv = true_delta_u[m], wm_pred_med[m], wm_q_lo_cal[m], dirty_val_delta_u[m]
            n_c = len(yt)
            k = min(b, n_c)

            # 1. PRESAGE+ (CQR lower-bound screen + median order)
            safe_idx = np.where(qlo >= tau_harm)[0]
            n_ret = len(safe_idx)
            if n_ret == 0:
                wm_gains.append(0.0)
                wm_execs.append(0)
            else:
                order = safe_idx[np.argsort(-yp[safe_idx])[:k]]
                best_pos = order[int(np.argmax(ydv[order]))]
                wm_gains.append(float(yt[best_pos]) if ydv[best_pos] > 0 else 0.0)
                wm_execs.append(int(len(order)))

            # 2. Matched-Retention Median-Only Control (keeps same n_ret per config by top median)
            if n_ret == 0:
                med_ctrl_gains.append(0.0)
                med_ctrl_execs.append(0)
            else:
                med_safe = np.argsort(-yp)[:n_ret]
                m_order = med_safe[:k]
                m_best = m_order[int(np.argmax(ydv[m_order]))]
                med_ctrl_gains.append(float(yt[m_best]) if ydv[m_best] > 0 else 0.0)
                med_ctrl_execs.append(int(len(m_order)))

            # 3. 100-Permutation Randomized Trial-and-Error
            p_gains = []
            for _ in range(n_perms):
                perm = rng.permutation(n_c)[:k]
                t_best = perm[int(np.argmax(ydv[perm]))]
                p_gains.append(float(yt[t_best]) if ydv[t_best] > 0 else 0.0)
            te_perm_means.append(float(np.mean(p_gains)))

        curves["budgets"][str(b)] = {
            "wm_mean_gain": round(float(np.mean(wm_gains)), 6),
            "wm_avg_real_executions": round(float(np.mean(wm_execs)), 3),
            "matched_median_mean_gain": round(float(np.mean(med_ctrl_gains)), 6),
            "matched_median_avg_real_executions": round(float(np.mean(med_ctrl_execs)), 3),
            "rand_trial_mean_gain": round(float(np.mean(te_perm_means)), 6),
            "rand_trial_avg_real_executions": round(float(min(b, np.mean([np.sum(table_ids == t) for t in uniq_tids]))), 3),
        }
    return curves


def evaluate_matched_retention_screening(
    table_ids: np.ndarray,
    y_true: np.ndarray,
    y_med: np.ndarray,
    q_lo_cal: np.ndarray,
    tau_harm: float,
) -> Dict[str, float]:
    """Compare CQR lower-bound screening vs matched-retention median-only screening on harm rate."""
    cqr_keep = np.zeros(len(y_true), dtype=bool)
    med_keep = np.zeros(len(y_true), dtype=bool)
    for tid in np.unique(table_ids):
        loc = np.where(table_ids == tid)[0]
        k_c = int(np.sum(q_lo_cal[loc] >= tau_harm))
        cqr_keep[loc[q_lo_cal[loc] >= tau_harm]] = True
        if k_c > 0:
            top_med = loc[np.argsort(-y_med[loc])[:k_c]]
            med_keep[top_med] = True

    harm_all = float(np.mean(y_true < -1e-6))
    harm_cqr = float(np.mean(y_true[cqr_keep] < -1e-6)) if cqr_keep.any() else 0.0
    harm_med = float(np.mean(y_true[med_keep] < -1e-6)) if med_keep.any() else 0.0
    return {
        "retention": round(float(np.mean(cqr_keep)), 4),
        "harm_before": round(harm_all, 4),
        "harm_cqr": round(harm_cqr, 4),
        "delta_harm_cqr": round(harm_cqr - harm_all, 4),
        "harm_matched_median": round(harm_med, 4),
        "delta_harm_matched_median": round(harm_med - harm_all, 4),
        "cqr_minus_median_harm": round(harm_cqr - harm_med, 4),
    }


def _run_source_table_5fold(
    wm_base: CrossCandidateWorldModelV4,
    val_arr: dict,
    test_arr: dict,
    du_scale: float,
    device: torch.device,
    seed: int,
    lid: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact source-table-level 5-fold adaptation (matching run_wm_v4_plus_h1_h2_target.py)."""
    all_te = np.arange(len(test_arr["delta_u"]))
    oof_y, oof_m, oof_lo, oof_hi, oof_tid = [], [], [], [], []
    te_m_folds, te_lo_folds, te_hi_folds = [], [], []

    for fold in range(5):
        va_tabs = [fold * 2, fold * 2 + 1]
        tr_idx = np.where(~np.isin(val_arr["raw_table_idx"], va_tabs))[0]
        va_idx = np.where(np.isin(val_arr["raw_table_idx"], va_tabs))[0]
        wm_f = _ft_full33_wm_v4(
            wm_base, val_arr, tr_idx, du_scale, device, seed=seed + fold * 17, learner_id=lid, epochs=10, lr=1.2e-4
        )
        ym_v, ql_v, qh_v, _ = _pred_wm_v4_full_table(wm_f, du_scale, val_arr, va_idx, device, lid)
        oof_y.append(val_arr["delta_u"][va_idx])
        oof_m.append(ym_v)
        oof_lo.append(ql_v)
        oof_hi.append(qh_v)
        oof_tid.append(val_arr["table_id"][va_idx])

        ym_t, ql_t, qh_t, _ = _pred_wm_v4_full_table(wm_f, du_scale, test_arr, all_te, device, lid)
        te_m_folds.append(ym_t)
        te_lo_folds.append(ql_t)
        te_hi_folds.append(qh_t)
        del wm_f

    return (
        np.concatenate(oof_y),
        np.concatenate(oof_m),
        np.concatenate(oof_lo),
        np.concatenate(oof_hi),
        np.concatenate(oof_tid),
        np.mean(te_m_folds, axis=0),
        np.mean(te_lo_folds, axis=0),
        np.mean(te_hi_folds, axis=0),
    )


def run_single_seed(seed: int):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])
    wm_base = CrossCandidateWorldModelV4(
        in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1
    )
    wm_base.load_state_dict(ckpt["model"])

    seed_res = {"seed": seed, "learners": {}}

    for lrn, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        va_full, va_recs = _load_real_bundle("val", lrn)
        te_full, te_recs = _load_real_bundle("test", lrn)
        va_full["global_stats_32"] = add_within_table_relative_stats(va_full["global_stats"], va_full["table_id"])
        te_full["global_stats_32"] = add_within_table_relative_stats(te_full["global_stats"], te_full["table_id"])

        va_is_o8 = np.array([r.get("op_name", "").startswith("O8") for r in va_recs], dtype=bool)
        te_is_o8 = np.array([r.get("op_name", "").startswith("O8") for r in te_recs], dtype=bool)
        oulad_mask = np.array([r["table_name"] == "oulad_student" for r in te_recs], dtype=bool)

        # ===== A. Unified Source-Table 5-Fold PRESAGE+ (Full Pool O1-O9) =====
        oof_y, oof_m, oof_lo, oof_hi, oof_tid, te_m, te_lo, te_hi = _run_source_table_5fold(
            wm_base, va_full, te_full, du_scale, device, seed, lid
        )
        tids_te = te_full["table_id"]
        y_te = te_full["delta_u"]

        sc_va = _compute_local_scale(oof_tid, oof_m, oof_lo, oof_hi)
        sc_te = _compute_local_scale(tids_te, te_m, te_lo, te_hi)
        cqr = LocallyScaledCQR(alpha=0.10)
        q_hat = cqr.fit(oof_y, oof_lo, oof_hi, sc_va)

        val_oof_raw_pi90 = float(np.mean((oof_y >= oof_lo) & (oof_y <= oof_hi)))
        val_oof_cal_pi90 = cqr.empirical_coverage(oof_y, oof_lo, oof_hi, sc_va)
        test_raw_pi90 = float(np.mean((y_te >= te_lo) & (y_te <= te_hi)))
        test_cal_pi90 = cqr.empirical_coverage(y_te, te_lo, te_hi, sc_te)

        oof_lo_cal, _ = cqr.predict_interval(oof_lo, oof_hi, sc_va)
        te_lo_cal, _ = cqr.predict_interval(te_lo, te_hi, sc_te)
        tau_harm = float(select_abstention_threshold(oof_y, oof_lo_cal, oof_m, min_coverage=0.70))

        screen_cmp = evaluate_matched_retention_screening(tids_te, y_te, te_m, te_lo_cal, tau_harm)
        full_replay = compare_randomized_decision(
            tids_te, y_te, te_m, te_lo_cal, te_full["delta_u_dirty_val"], tau_harm, BUDGETS_FULL, n_perms=100, perm_seed=seed + 2027
        )
        auto_m = ~te_is_o8
        post_o8_replay = compare_randomized_decision(
            tids_te[auto_m], y_te[auto_m], te_m[auto_m], te_lo_cal[auto_m], te_full["delta_u_dirty_val"][auto_m], tau_harm, BUDGETS_AUTO, n_perms=100, perm_seed=seed + 3027
        )

        # ===== B. Reference-Free PRESAGE+ (O8 Excluded BEFORE Encoding, Stats, Adaptation & Calibration) =====
        va_no_o8 = _subset_bundle(va_full, ~va_is_o8)
        te_no_o8 = _subset_bundle(te_full, ~te_is_o8)

        oof_y2, oof_m2, oof_lo2, oof_hi2, oof_tid2, te_m2, te_lo2, te_hi2 = _run_source_table_5fold(
            wm_base, va_no_o8, te_no_o8, du_scale, device, seed, lid
        )
        tids_te2 = te_no_o8["table_id"]
        y_te2 = te_no_o8["delta_u"]

        sc_va2 = _compute_local_scale(oof_tid2, oof_m2, oof_lo2, oof_hi2)
        sc_te2 = _compute_local_scale(tids_te2, te_m2, te_lo2, te_hi2)
        cqr2 = LocallyScaledCQR(alpha=0.10)
        q_hat2 = cqr2.fit(oof_y2, oof_lo2, oof_hi2, sc_va2)

        val_oof_cal_pi90_2 = cqr2.empirical_coverage(oof_y2, oof_lo2, oof_hi2, sc_va2)
        test_raw_pi90_2 = float(np.mean((y_te2 >= te_lo2) & (y_te2 <= te_hi2)))
        test_cal_pi90_2 = cqr2.empirical_coverage(y_te2, te_lo2, te_hi2, sc_te2)

        oof_lo_cal2, _ = cqr2.predict_interval(oof_lo2, oof_hi2, sc_va2)
        te_lo_cal2, _ = cqr2.predict_interval(te_lo2, te_hi2, sc_te2)
        tau_harm2 = float(select_abstention_threshold(oof_y2, oof_lo_cal2, oof_m2, min_coverage=0.70))

        screen_cmp2 = evaluate_matched_retention_screening(tids_te2, y_te2, te_m2, te_lo_cal2, tau_harm2)
        pre_o8_replay = compare_randomized_decision(
            tids_te2, y_te2, te_m2, te_lo_cal2, te_no_o8["delta_u_dirty_val"], tau_harm2, BUDGETS_AUTO, n_perms=100, perm_seed=seed + 3027
        )

        seed_res["learners"][lrn] = {
            "unified_full_pool": {
                "spearman": round(float(np.mean(_per_table_spearman(tids_te, y_te, te_m))), 4),
                "help_harm_acc": round(float(_sign_acc(y_te, te_m)), 4),
                "oulad_spearman": round(float(np.mean(_per_table_spearman(tids_te[oulad_mask], y_te[oulad_mask], te_m[oulad_mask]))), 4),
                "val_oof_raw_pi90": round(val_oof_raw_pi90, 4),
                "val_oof_cal_pi90": round(val_oof_cal_pi90, 4),
                "test_raw_pi90": round(test_raw_pi90, 4),
                "test_cal_pi90": round(test_cal_pi90, 4),
                "q_hat": round(q_hat, 5),
                "tau_harm": round(tau_harm, 5),
                "screening_vs_matched_median": screen_cmp,
                "full_pool_100perm": full_replay,
                "post_scoring_no_O8_100perm": post_o8_replay,
            },
            "reference_free_pre_scoring_no_O8": {
                "spearman": round(float(np.mean(_per_table_spearman(tids_te2, y_te2, te_m2))), 4),
                "help_harm_acc": round(float(_sign_acc(y_te2, te_m2)), 4),
                "val_oof_cal_pi90": round(val_oof_cal_pi90_2, 4),
                "test_raw_pi90": round(test_raw_pi90_2, 4),
                "test_cal_pi90": round(test_cal_pi90_2, 4),
                "q_hat": round(q_hat2, 5),
                "tau_harm": round(tau_harm2, 5),
                "screening_vs_matched_median": screen_cmp2,
                "replay_100perm": pre_o8_replay,
            },
        }
        print(
            f"[Unified seed={seed} {lrn}] Full Sp={seed_res['learners'][lrn]['unified_full_pool']['spearman']:.4f} "
            f"OOF_PI90={val_oof_cal_pi90:.4f} Te_PI90={test_cal_pi90:.4f} | "
            f"PreNoO8 Sp={seed_res['learners'][lrn]['reference_free_pre_scoring_no_O8']['spearman']:.4f} "
            f"Te_PI90={test_cal_pi90_2:.4f}",
            flush=True,
        )

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    shard_p = SHARD_DIR / f"seed_{seed}.json"
    seed_res["wall_time_sec"] = round(time.time() - t0, 1)
    shard_p.write_text(json.dumps(seed_res, indent=2, ensure_ascii=False))
    print(f"[Unified] Saved {shard_p} in {seed_res['wall_time_sec']}s", flush=True)


def _ms(vals: List[float]) -> Dict[str, float]:
    return {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals)), 6)}


def merge_shards():
    per_seed = []
    for seed in SEEDS:
        p = SHARD_DIR / f"seed_{seed}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing shard {p}")
        per_seed.append(json.loads(p.read_text()))

    summary = {}
    for lrn in ["gbdt", "tabiclv2"]:
        u_list = [s["learners"][lrn]["unified_full_pool"] for s in per_seed]
        r_list = [s["learners"][lrn]["reference_free_pre_scoring_no_O8"] for s in per_seed]

        u_sum = {
            "spearman": _ms([x["spearman"] for x in u_list]),
            "help_harm_acc": _ms([x["help_harm_acc"] for x in u_list]),
            "oulad_spearman": _ms([x["oulad_spearman"] for x in u_list]),
            "val_oof_raw_pi90": _ms([x["val_oof_raw_pi90"] for x in u_list]),
            "val_oof_cal_pi90": _ms([x["val_oof_cal_pi90"] for x in u_list]),
            "test_raw_pi90": _ms([x["test_raw_pi90"] for x in u_list]),
            "test_cal_pi90": _ms([x["test_cal_pi90"] for x in u_list]),
            "screening_vs_matched_median": {
                k: _ms([x["screening_vs_matched_median"][k] for x in u_list])
                for k in ["retention", "harm_before", "harm_cqr", "delta_harm_cqr", "harm_matched_median", "delta_harm_matched_median", "cqr_minus_median_harm"]
            },
            "full_pool_100perm": {},
            "post_scoring_no_O8_100perm": {},
        }
        for b in [str(x) for x in BUDGETS_FULL]:
            u_sum["full_pool_100perm"][b] = {
                "wm": _ms([x["full_pool_100perm"]["budgets"][b]["wm_mean_gain"] for x in u_list]),
                "matched_median": _ms([x["full_pool_100perm"]["budgets"][b]["matched_median_mean_gain"] for x in u_list]),
                "rand_trial": _ms([x["full_pool_100perm"]["budgets"][b]["rand_trial_mean_gain"] for x in u_list]),
                "wm_execs": _ms([x["full_pool_100perm"]["budgets"][b]["wm_avg_real_executions"] for x in u_list]),
                "wm_beats_rand_seeds": int(sum(
                    x["full_pool_100perm"]["budgets"][b]["wm_mean_gain"] > x["full_pool_100perm"]["budgets"][b]["rand_trial_mean_gain"]
                    for x in u_list
                )),
            }
        for b in [str(x) for x in BUDGETS_AUTO]:
            u_sum["post_scoring_no_O8_100perm"][b] = {
                "wm": _ms([x["post_scoring_no_O8_100perm"]["budgets"][b]["wm_mean_gain"] for x in u_list]),
                "matched_median": _ms([x["post_scoring_no_O8_100perm"]["budgets"][b]["matched_median_mean_gain"] for x in u_list]),
                "rand_trial": _ms([x["post_scoring_no_O8_100perm"]["budgets"][b]["rand_trial_mean_gain"] for x in u_list]),
                "wm_execs": _ms([x["post_scoring_no_O8_100perm"]["budgets"][b]["wm_avg_real_executions"] for x in u_list]),
            }

        r_sum = {
            "spearman": _ms([x["spearman"] for x in r_list]),
            "help_harm_acc": _ms([x["help_harm_acc"] for x in r_list]),
            "val_oof_cal_pi90": _ms([x["val_oof_cal_pi90"] for x in r_list]),
            "test_raw_pi90": _ms([x["test_raw_pi90"] for x in r_list]),
            "test_cal_pi90": _ms([x["test_cal_pi90"] for x in r_list]),
            "screening_vs_matched_median": {
                k: _ms([x["screening_vs_matched_median"][k] for x in r_list])
                for k in ["retention", "harm_before", "harm_cqr", "delta_harm_cqr", "harm_matched_median", "delta_harm_matched_median", "cqr_minus_median_harm"]
            },
            "replay_100perm": {},
        }
        for b in [str(x) for x in BUDGETS_AUTO]:
            r_sum["replay_100perm"][b] = {
                "wm": _ms([x["replay_100perm"]["budgets"][b]["wm_mean_gain"] for x in r_list]),
                "matched_median": _ms([x["replay_100perm"]["budgets"][b]["matched_median_mean_gain"] for x in r_list]),
                "rand_trial": _ms([x["replay_100perm"]["budgets"][b]["rand_trial_mean_gain"] for x in r_list]),
                "wm_execs": _ms([x["replay_100perm"]["budgets"][b]["wm_avg_real_executions"] for x in r_list]),
                "wm_beats_rand_seeds": int(sum(
                    x["replay_100perm"]["budgets"][b]["wm_mean_gain"] > x["replay_100perm"]["budgets"][b]["rand_trial_mean_gain"]
                    for x in r_list
                )),
            }

        summary[lrn] = {
            "unified_full_pool": u_sum,
            "reference_free_pre_scoring_no_O8": r_sum,
        }

    payload = {
        "run_id": "vldb_unified_5seed",
        "protocol_sha256": "be30f4ca6426d918505ea640c9797de9afc929fed07666895b4fdd23e18dbbb7",
        "git_commit": _git_commit(),
        "fold_protocol": "source_table_5fold_exact_match_table4_table9",
        "summary": summary,
        "per_seed": per_seed,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[Unified] Merged 5 seeds into {OUT_PATH}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards()
    elif args.seed is not None:
        run_single_seed(args.seed)
    else:
        for s in SEEDS:
            run_single_seed(s)
        merge_shards()


if __name__ == "__main__":
    main()
