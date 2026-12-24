"""Unit tests for T8 Conformal Calibration, Abstention & Greedy Decision."""

import numpy as np
from decide import (
    ConformalCalibrator,
    compare_greedy_vs_trial_and_error,
    evaluate_abstention_policy,
    select_abstention_threshold,
)


def test_cqr_achieves_target_coverage():
    rng = np.random.default_rng(42)
    y_val = rng.normal(0.0, 0.05, size=300)
    q_lo_val = rng.normal(-0.02, 0.01, size=300)
    q_hi_val = q_lo_val + 0.04
    cal = ConformalCalibrator(alpha=0.10)
    cal.fit(y_val, q_lo_val, q_hi_val)

    y_te = rng.normal(0.0, 0.05, size=500)
    q_lo_te = rng.normal(-0.02, 0.01, size=500)
    q_hi_te = q_lo_te + 0.04
    cov = cal.empirical_coverage(y_te, q_lo_te, q_hi_te)
    assert 0.85 <= cov <= 0.95


def test_abstention_reduces_harm_rate():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 0.05, size=400)
    q_lo = y_true - 0.03 + rng.normal(0.0, 0.01, size=400)
    tau = select_abstention_threshold(y_true[:200], q_lo[:200], y_true[:200], min_coverage=0.70)
    res = evaluate_abstention_policy(y_true[200:], q_lo[200:], tau)
    assert res["coverage"] >= 0.65
    assert res["harm_rate_with_abstention"] < res["harm_rate_without_abstention"]


def test_greedy_vs_trial_error_runs_cleanly():
    tids = np.repeat(np.arange(10), 12)
    rng = np.random.default_rng(0)
    yt = rng.normal(0.0, 0.05, size=120)
    yp = yt + rng.normal(0.0, 0.01, size=120)
    qlo = yp - 0.02
    ydv = rng.normal(0.0, 0.05, size=120)
    out = compare_greedy_vs_trial_and_error(tids, yt, yp, qlo, ydv, tau_harm=-0.03, budgets=[1, 3, 6])
    assert out["budgets"]["1"]["wm_mean_gain"] > out["budgets"]["1"]["trial_error_mean_gain"]
