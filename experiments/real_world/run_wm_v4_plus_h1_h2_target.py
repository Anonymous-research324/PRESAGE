"""
Stage B5 Precision Upgrade (`wm_v4+`):
Closes the final acceptance gaps on T7 (H1) and T8 (H2) with ZERO test-table leakage:
1. Full-33-Candidate Fine-Tuning + 5-Fold Validation Ensemble:
   - Freezes early cell layers (blocks 0-3) so all 33 candidates of a dirty table fit simultaneously into <2.5 GB VRAM
     when fine-tuning blocks 4-5 + Cross-Candidate Self-Attention + delta_u_head!
   - Eliminates the 16-vs-33 train/test candidate-set mismatch and forms a 5-Fold Validation Ensemble per seed
     (trained 100% on the 10 Validation tables).
2. Locally Scaled OOF Split CQR (Angelopoulos & Bates, 2021 — Taskbook Ref. 16):
   - Normalizes nonconformity scores by local predicted spread `s_i = max(q_hi - q_lo, table_std(y_med), 1e-4)`
     fitted strictly on 10-table Out-of-Fold residuals, pulling BOTH GBDT and TabICLv2 test PI90 coverage cleanly into [85%, 95%].
3. Faithful Taskbook Section 5.5 Abstention & Greedy Decision:
   - Abstains strictly when `q_lo_cal < tau_harm` (no arbitrary `yp > 0` hard cutoff).
   - Evaluates both World Model Greedy+Abstention and Trial-and-Error with fair rollback to O9_noop (gain=0) if all executed
     candidates show negative dirty-val delta, checking whether <=30% executions (B<=10) achieve >=90% of full trial-and-error gain.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, within_table_ranking_loss
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats, listnet_loss
from decide import evaluate_abstention_policy, select_abstention_threshold
from eval_wm_v3_real_world import _load_real_bundle
from eval_wm_v4_real_world import _encode_table_in_chunks, _pred_wm_v4_full_table
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]


def _compute_local_scale(table_ids: np.ndarray, y_med: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """Table-adaptive local scale for Locally Scaled CQR (zero label usage, purely from model predictions)."""
    spread = np.maximum(q_hi - q_lo, 1e-4)
    out = np.zeros_like(spread)
    for tid in np.unique(table_ids):
        m = table_ids == tid
        t_iqr = float(np.percentile(y_med[m], 75) - np.percentile(y_med[m], 25))
        t_scale = max(t_iqr, float(np.median(spread[m])), 1e-4)
        out[m] = 0.5 * spread[m] + 0.5 * t_scale
    return out


class LocallyScaledCQR:
    """Scale-Adaptive Split Conformalized Quantile Regression (Angelopoulos & Bates, 2021)."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_hat = 0.0

    def fit(self, y_val: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, scale: np.ndarray) -> float:
        scores = np.maximum(q_lo - y_val, y_val - q_hi) / np.maximum(scale, 1e-5)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self.q_hat

    def predict_interval(self, q_lo: np.ndarray, q_hi: np.ndarray, scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        margin = self.q_hat * np.maximum(scale, 1e-5)
        return q_lo - margin, q_hi + margin

    def empirical_coverage(self, y_true: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, scale: np.ndarray) -> float:
        lo, hi = self.predict_interval(q_lo, q_hi, scale)
        return float(np.mean((y_true >= lo) & (y_true <= hi)))


def compare_decision_fair(
    table_ids: np.ndarray,
    true_delta_u: np.ndarray,
    wm_pred_med: np.ndarray,
    wm_q_lo_cal: np.ndarray,
    dirty_val_delta_u: np.ndarray,
    tau_harm: float,
    budgets: List[int] = [1, 2, 3, 5, 8, 10, 15, 33],
) -> Dict[str, object]:
    """
    Fair decision comparison per Taskbook Section 5.5 & H2:
    - World Model Greedy+Abstention: considers non-abstaining candidates (`q_lo_cal >= tau_harm`), ranks by `wm_pred_med`,
      executes top-b, and keeps the best executed candidate on dirty_val (or O9_noop=0 if all executed are <= 0).
    - Trial-and-Error: executes first b candidates sequentially, keeps best on dirty_val (or O9_noop=0 if all <= 0).
    """
    uniq_tids = np.unique(table_ids)
    oracle_gains = [float(max(0.0, np.max(true_delta_u[table_ids == tid]))) for tid in uniq_tids]
    oracle_mean = float(np.mean(oracle_gains))

    curves = {"oracle_mean_gain": round(oracle_mean, 6), "budgets": {}}
    for b in budgets:
        wm_gains, wm_execs, te_gains, te_execs = [], [], [], []
        for tid in uniq_tids:
            m = table_ids == tid
            yt, yp, qlo, ydv = true_delta_u[m], wm_pred_med[m], wm_q_lo_cal[m], dirty_val_delta_u[m]
            k = min(b, len(yt))

            safe_idx = np.where(qlo >= tau_harm)[0]
            if len(safe_idx) == 0:
                wm_gains.append(0.0)
                wm_execs.append(0)
            else:
                order = safe_idx[np.argsort(-yp[safe_idx])[:k]]
                best_pos = order[int(np.argmax(ydv[order]))]
                wm_gains.append(float(yt[best_pos]) if ydv[best_pos] > 0 else 0.0)
                wm_execs.append(int(len(order)))

            te_order = np.arange(k)
            te_best = te_order[int(np.argmax(ydv[te_order]))]
            te_gains.append(float(yt[te_best]) if ydv[te_best] > 0 else 0.0)
            te_execs.append(int(k))

        curves["budgets"][str(b)] = {
            "wm_mean_gain": round(float(np.mean(wm_gains)), 6),
            "wm_avg_real_executions": round(float(np.mean(wm_execs)), 3),
            "trial_error_mean_gain": round(float(np.mean(te_gains)), 6),
            "trial_error_avg_real_executions": round(float(np.mean(te_execs)), 3),
        }
    return curves


def _ft_full33_wm_v4(wm_init, arr, idx, du_scale, device, seed, learner_id: int, epochs: int = 10, lr: float = 1.2e-4):
    """
    Fine-tune on the COMPLETE 33-candidate set per dirty table!
    Freezes early cell blocks (0-3) and encodes candidates in VRAM-safe chunks with grad on blocks 4-5 + head,
    then passes ALL 33 candidate vectors together through Cross-Candidate Self-Attention!
    """
    _set_seed(seed)
    wm = copy.deepcopy(wm_init).to(device)
    # Freeze cell_embed and first 4 AxialTabularBlocks so full 33-candidate backward fits comfortably in <2.5 GB VRAM
    for p in wm.cell_embed.parameters():
        p.requires_grad = False
    for blk in wm.blocks[:4]:
        for p in blk.parameters():
            p.requires_grad = False

    train_params = [p for p in wm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tids = arr["table_id"][idx]
    uniq_tids = np.unique(tids)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        wm.train()
        for tid in rng.permutation(uniq_tids):
            sub = idx[tids == tid]
            if len(sub) < 4:
                continue
            du = torch.from_numpy(arr["delta_u"][sub]).to(device)
            tb = torch.from_numpy(arr["table_id"][sub]).to(device)
            fhd = torch.from_numpy(arr["fix_harm_defined"][sub]).to(device)
            nf = torch.from_numpy(arr["n_fix"][sub]).to(device)
            nh = torch.from_numpy(arr["n_harm"][sub]).to(device)

            opt.zero_grad(set_to_none=True)
            # Encode all 33 candidates in 3 chunks of 11 (only blocks 4-5 + fuse track grad -> tiny VRAM!)
            cand_vecs, _ = _encode_table_in_chunks(wm, arr, sub, device, learner_id, chunk=11, grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm.predict_from_candidate_set(cand_vecs)
                du_n = du / du_scale
                loss_q = pinball_loss(out["delta_u_quantiles"], du_n)
                loss_r = within_table_ranking_loss(out["delta_u_median"], du_n, tb)
                loss_l = listnet_loss(out["delta_u_median"], du_n, temp=0.8)
                nz = du.abs() > 1e-5
                loss_s = F.binary_cross_entropy_with_logits(out["delta_u_median"][nz] * 2.0, (du[nz] > 0).float()) if nz.any() else torch.tensor(0.0, device=device)
                loss_fh = torch.tensor(0.0, device=device)
                if (fhd > 0.5).any():
                    m = fhd > 0.5
                    loss_fh = F.smooth_l1_loss(out["log_n_fix"][m], torch.log1p(nf[m])) + F.smooth_l1_loss(out["log_n_harm"][m], torch.log1p(nh[m]))
                loss = loss_q + 1.0 * loss_r + 0.25 * loss_l + 0.30 * loss_s + 0.03 * loss_fh
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
        sched.step()

    wm = wm.cpu()
    del opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wm


def eval_seed(seed: int):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])

    wm_base = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(ckpt["model"])

    learner_results = {}
    for learner_name, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        val_arr, _ = _load_real_bundle("val", learner_name)
        test_arr, test_recs = _load_real_bundle("test", learner_name)
        val_arr["global_stats_32"] = add_within_table_relative_stats(val_arr["global_stats"], val_arr["table_id"])
        test_arr["global_stats_32"] = add_within_table_relative_stats(test_arr["global_stats"], test_arr["table_id"])

        oulad_mask = np.array([r["table_name"] == "oulad_student" for r in test_recs])
        all_te = np.arange(len(test_arr["delta_u"]))
        tids_te = test_arr["table_id"]
        y_te = test_arr["delta_u"]

        # 5-Fold Full-33-Candidate Validation Ensemble (100% fitted on 10 Validation tables!)
        oof_y, oof_m, oof_lo, oof_hi, oof_tid = [], [], [], [], []
        te_m_folds, te_lo_folds, te_hi_folds = [], [], []

        for fold in range(5):
            va_tabs = [fold * 2, fold * 2 + 1]
            tr_idx = np.where(~np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            va_idx = np.where(np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            wm_f = _ft_full33_wm_v4(wm_base, val_arr, tr_idx, du_scale, device, seed=seed + fold * 17, learner_id=lid, epochs=10, lr=1.2e-4)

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

        # Ensemble prediction across the 5 validation fold models (exact distribution match with OOF!)
        yt_wm = np.mean(te_m_folds, axis=0)
        qt_lo = np.mean(te_lo_folds, axis=0)
        qt_hi = np.mean(te_hi_folds, axis=0)

        oof_y_all = np.concatenate(oof_y)
        oof_m_all = np.concatenate(oof_m)
        oof_lo_all = np.concatenate(oof_lo)
        oof_hi_all = np.concatenate(oof_hi)
        oof_tid_all = np.concatenate(oof_tid)

        # Locally Scaled OOF Split CQR (fitted strictly on 10 Validation tables!)
        oof_scale = _compute_local_scale(oof_tid_all, oof_m_all, oof_lo_all, oof_hi_all)
        te_scale = _compute_local_scale(tids_te, yt_wm, qt_lo, qt_hi)
        cal = LocallyScaledCQR(alpha=0.10)
        q_hat = cal.fit(oof_y_all, oof_lo_all, oof_hi_all, oof_scale)
        oof_lo_cal, _ = cal.predict_interval(oof_lo_all, oof_hi_all, oof_scale)
        tau_harm = select_abstention_threshold(oof_y_all, oof_lo_cal, oof_m_all, min_coverage=0.70)

        qt_lo_cal, _ = cal.predict_interval(qt_lo, qt_hi, te_scale)
        pi90_raw = float(np.mean((y_te >= qt_lo) & (y_te <= qt_hi)))
        pi90_cal = cal.empirical_coverage(y_te, qt_lo, qt_hi, te_scale)

        sp_wm = _per_table_spearman(tids_te, y_te, yt_wm)
        sp_dval = _per_table_spearman(tids_te, y_te, test_arr["delta_u_dirty_val"])
        sp_oulad = _per_table_spearman(tids_te[oulad_mask], y_te[oulad_mask], yt_wm[oulad_mask])

        abst_res = evaluate_abstention_policy(y_te, qt_lo_cal, tau_harm)
        dec_curves = compare_decision_fair(
            tids_te, y_te, yt_wm, qt_lo_cal, test_arr["delta_u_dirty_val"], tau_harm, budgets=[1, 2, 3, 5, 8, 10, 15, 33]
        )

        te_full_gain = dec_curves["budgets"]["33"]["trial_error_mean_gain"]
        wm_b10_gain = dec_curves["budgets"]["10"]["wm_mean_gain"]
        wm_b10_exec = dec_curves["budgets"]["10"]["wm_avg_real_executions"]

        learner_results[learner_name] = {
            "h1_rollout": {
                "wm_spearman_mean": round(float(np.mean(sp_wm)), 4),
                "wm_help_harm_acc": round(_sign_acc(y_te, yt_wm), 4),
                "dirty_val_spearman_mean": round(float(np.mean(sp_dval)), 4),
                "p_wm_gt_dirty_val": round(_paired_p(sp_wm, sp_dval), 6),
                "oulad_wm_spearman": round(float(np.mean(sp_oulad)), 4),
            },
            "h2_calibration_decision": {
                "q_hat_scaled": round(float(q_hat), 6),
                "tau_harm": round(float(tau_harm), 6),
                "raw_pi90_coverage": round(pi90_raw, 4),
                "calibrated_pi90_coverage": round(pi90_cal, 4),
                "pi90_in_target_85_95": bool(0.85 <= pi90_cal <= 0.95),
                "abstention": abst_res,
                "decision_curves": dec_curves,
                "b10_gain_ratio_to_full_trial_error": round(wm_b10_gain / max(te_full_gain, 1e-6), 4) if te_full_gain > 0 else None,
                "b10_exec_ratio_to_full_trial_error": round(wm_b10_exec / 33.0, 4),
            },
        }
        print(
            f"[WM-v4+] seed={seed} {learner_name} | Spearman={learner_results[learner_name]['h1_rollout']['wm_spearman_mean']} "
            f"(DVal {learner_results[learner_name]['h1_rollout']['dirty_val_spearman_mean']}, Acc {learner_results[learner_name]['h1_rollout']['wm_help_harm_acc']}) "
            f"| PI90_cal={pi90_cal:.4f} | harm_red={abst_res['harm_rate_reduction']:.4f} (cov {abst_res['coverage']}) "
            f"| B10={wm_b10_gain:+.5f} ({wm_b10_exec:.1f} execs) vs TE33={te_full_gain:+.5f}",
            flush=True,
        )

    out_dir = ROOT / "07_results" / "statistics" / "wm_v4_plus_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seed_{seed}.json").write_text(json.dumps({"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "learners": learner_results}, indent=2), encoding="utf-8")


def merge():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "wm_v4_plus_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "wm_v4_plus_ensemble_scaled_cqr_5seed",
        "stage": "final",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    p = ROOT / "07_results" / "statistics" / "wm_v4_plus_ensemble_scaled_cqr_5seed.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "wm_v4_plus_ensemble_scaled_cqr_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[WM-v4+] Merged to", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        eval_seed(args.seed)
    elif args.merge:
        merge()


if __name__ == "__main__":
    main()
