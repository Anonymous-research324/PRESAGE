"""
T8 Conformal Calibration, Abstention & Greedy Decision Module.

Strictly follows Taskbook v2 Section 5.5 & H2:
- Split conformalized quantile regression (CQR) on validation tables -> 90% PI target coverage in [85%, 95%].
- Abstention rule: abstain (choose O9_noop or human verify) when lower bound q_lo_cal < max_acceptable_harm (tau_harm),
  where tau_harm is tuned ONLY on validation tables to control harm rate at coverage >= 70%.
- Greedy step-by-step decision selector comparing World Model vs Trial-and-Error vs Real Execution Oracle,
  separately counting real_executions and human_verified_rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ConformalCalibrator:
    alpha: float = 0.10  # 90% prediction interval
    q_hat: float = 0.0

    def fit(self, y_val: np.ndarray, q_lo_val: np.ndarray, q_hi_val: np.ndarray) -> float:
        """Fit finite-sample CQR nonconformity quantile on validation tables ONLY."""
        scores = np.maximum(q_lo_val - y_val, y_val - q_hi_val)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
        self.q_hat = float(np.quantile(scores, level, method="higher"))
        return self.q_hat

    def predict_interval(self, q_lo: np.ndarray, q_hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return q_lo - self.q_hat, q_hi + self.q_hat

    def empirical_coverage(self, y_true: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> float:
        lo, hi = self.predict_interval(q_lo, q_hi)
        return float(np.mean((y_true >= lo) & (y_true <= hi)))


def select_abstention_threshold(
    y_val: np.ndarray,
    q_lo_cal_val: np.ndarray,
    y_med_val: np.ndarray,
    min_coverage: float = 0.70,
) -> float:
    """Tune abstention threshold tau_harm on validation tables to minimize harm rate while keeping coverage >= min_coverage."""
    # Only consider actions predicted positive (y_med_val > 0); abstain if q_lo_cal < tau
    candidates = np.quantile(q_lo_cal_val, np.linspace(0.0, 0.6, 61))
    best_tau = float(candidates[0])
    best_harm = 1.0
    for tau in candidates:
        exec_mask = q_lo_cal_val >= tau
        cov = float(np.mean(exec_mask))
        if cov < min_coverage or exec_mask.sum() == 0:
            continue
        harm_rate = float(np.mean(y_val[exec_mask] < -1e-6))
        if harm_rate < best_harm:
            best_harm = harm_rate
            best_tau = float(tau)
    return best_tau


def evaluate_abstention_policy(
    y_true: np.ndarray,
    q_lo_cal: np.ndarray,
    tau_harm: float,
) -> Dict[str, float]:
    """Compare abstaining policy vs non-abstaining baseline."""
    exec_mask = q_lo_cal >= tau_harm
    coverage = float(np.mean(exec_mask))
    harm_all = float(np.mean(y_true < -1e-6))
    harm_exec = float(np.mean(y_true[exec_mask] < -1e-6)) if exec_mask.sum() > 0 else 0.0
    mean_gain_all = float(np.mean(y_true))
    mean_gain_exec = float(np.mean(y_true[exec_mask])) if exec_mask.sum() > 0 else 0.0
    return {
        "coverage": round(coverage, 4),
        "harm_rate_without_abstention": round(harm_all, 4),
        "harm_rate_with_abstention": round(harm_exec, 4),
        "harm_rate_reduction": round(harm_all - harm_exec, 4),
        "mean_delta_u_without_abstention": round(mean_gain_all, 6),
        "mean_delta_u_with_abstention": round(mean_gain_exec, 6),
    }


def compare_greedy_vs_trial_and_error(
    table_ids: np.ndarray,
    true_delta_u: np.ndarray,
    wm_pred_med: np.ndarray,
    wm_q_lo_cal: np.ndarray,
    dirty_val_delta_u: np.ndarray,
    tau_harm: float,
    budgets: List[int] = [1, 2, 3, 5, 8, 12],
) -> Dict[str, Dict[str, float]]:
    """
    Compare budget-vs-gain curves across unseen tables:
    - Real Execution Oracle: picks true best candidate on each table.
    - Trial-and-Error: executes `b` random/sequential candidates on dirty validation and keeps the best.
    - World Model Greedy + Abstention: ranks candidates by wm_pred_med (filtering q_lo_cal >= tau_harm),
      executes top-b only (or 0 if all abstain!).
    """
    uniq_tids = np.unique(table_ids)
    oracle_gains = []
    for tid in uniq_tids:
        m = table_ids == tid
        oracle_gains.append(float(max(0.0, np.max(true_delta_u[m]))))
    oracle_mean = float(np.mean(oracle_gains))

    curves = {"oracle_mean_gain": round(oracle_mean, 6), "budgets": {}}
    for b in budgets:
        wm_gains, wm_execs, te_gains, te_execs = [], [], [], []
        for tid in uniq_tids:
            m = table_ids == tid
            yt, yp, qlo, ydv = true_delta_u[m], wm_pred_med[m], wm_q_lo_cal[m], dirty_val_delta_u[m]
            k = min(b, len(yt))

            # World model top-k among non-abstaining candidates
            safe_idx = np.where((qlo >= tau_harm) & (yp > 0))[0]
            if len(safe_idx) == 0:
                wm_gains.append(0.0)
                wm_execs.append(0)
            else:
                order = safe_idx[np.argsort(-yp[safe_idx])[:k]]
                # Execute top-k, pick best by dirty_val among executed
                best_pos = order[int(np.argmax(ydv[order]))]
                wm_gains.append(float(yt[best_pos]))
                wm_execs.append(int(len(order)))

            # Trial-and-error: execute first k candidates and pick best by dirty_val
            te_order = np.arange(k)
            te_best = te_order[int(np.argmax(ydv[te_order]))]
            te_gains.append(float(yt[te_best]))
            te_execs.append(int(k))

        curves["budgets"][str(b)] = {
            "wm_mean_gain": round(float(np.mean(wm_gains)), 6),
            "wm_avg_real_executions": round(float(np.mean(wm_execs)), 3),
            "trial_error_mean_gain": round(float(np.mean(te_gains)), 6),
            "trial_error_avg_real_executions": round(float(np.mean(te_execs)), 3),
        }
    return curves
