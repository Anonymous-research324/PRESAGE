"""
Unit tests for T2 Data Operations Library (O1-O9).
Requirement: >= 3 unit tests per operation + exact lossless restoration check on every test.
"""

import numpy as np
import pandas as pd
import pytest

from ops import (
    ALLOWED_OPERATIONS,
    OperationExecutor,
    apply_operation,
    compute_cell_fix_harm,
    revert_operation,
)


def _assert_exact_restore(df_orig: pd.DataFrame, res) -> None:
    restored = revert_operation(res.df_new, res.change_log)
    pd.testing.assert_frame_equal(df_orig, restored, check_dtype=False)


# --- O1: Missing Imputation (3+ tests) ---

def test_o1_mean_impute_and_restore():
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0], "y": [0, 1, 0, 1]})
    res = apply_operation(df, "O1_impute", {"strategy": "mean", "columns": ["x"], "target_col": "y"})
    assert not res.df_new["x"].isna().any()
    assert res.change_log.n_cells_modified == 1
    _assert_exact_restore(df, res)


def test_o1_median_and_mode_impute():
    df = pd.DataFrame({"x": [1.0, np.nan, 100.0, 3.0], "c": ["a", None, "a", "b"], "y": [0, 1, 0, 1]})
    res_med = apply_operation(df, "O1_impute", {"strategy": "median", "columns": ["x"]})
    assert res_med.df_new.at[1, "x"] == pytest.approx(3.0)
    _assert_exact_restore(df, res_med)
    res_mode = apply_operation(df, "O1_impute", {"strategy": "mode", "columns": ["c"]})
    assert res_mode.df_new.at[1, "c"] == "a"
    _assert_exact_restore(df, res_mode)


def test_o1_knn_and_model_impute():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=20)
    x2 = 2.0 * x1 + 1.0
    x2[3] = np.nan
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": (x1 > 0).astype(int)})
    for strat in ("knn", "model"):
        res = apply_operation(df, "O1_impute", {"strategy": strat, "columns": ["x2"], "target_col": "y"})
        assert not res.df_new["x2"].isna().any()
        assert res.change_log.n_cells_modified == 1
        _assert_exact_restore(df, res)


# --- O2: Drop Missing Rows (3 tests) ---

def test_o2_drop_all_missing():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan]})
    res = apply_operation(df, "O2_drop_missing_rows", {})
    assert len(res.df_new) == 1
    assert res.change_log.n_rows_deleted == 2
    _assert_exact_restore(df, res)


def test_o2_drop_subset_column():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [4.0, 5.0, np.nan]})
    res = apply_operation(df, "O2_drop_missing_rows", {"columns": ["a"]})
    assert len(res.df_new) == 2
    assert res.change_log.n_rows_deleted == 1
    _assert_exact_restore(df, res)


def test_o2_no_missing_noop_restore():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    res = apply_operation(df, "O2_drop_missing_rows", {})
    assert len(res.df_new) == 3
    assert res.change_log.n_rows_deleted == 0
    _assert_exact_restore(df, res)


# --- O3: Outlier Handling (3 tests) ---

def test_o3_iqr_clip():
    df = pd.DataFrame({"x": [1.0, 1.1, 0.9, 1.2, 1.0, 50.0], "y": [0, 0, 1, 1, 0, 1]})
    res = apply_operation(df, "O3_outliers", {"method": "iqr", "action": "clip", "columns": ["x"], "target_col": "y"})
    assert res.df_new["x"].max() < 50.0
    assert res.change_log.n_cells_modified == 1
    _assert_exact_restore(df, res)


def test_o3_iqr_drop():
    df = pd.DataFrame({"x": [1.0, 1.1, 0.9, 1.2, 1.0, 50.0], "y": [0, 0, 1, 1, 0, 1]})
    res = apply_operation(df, "O3_outliers", {"method": "iqr", "action": "drop", "columns": ["x"], "target_col": "y"})
    assert len(res.df_new) == 5
    assert res.change_log.n_rows_deleted == 1
    _assert_exact_restore(df, res)


def test_o3_isolation_forest_drop_and_clip():
    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(0, 1, size=25), [30.0, -30.0]])
    df = pd.DataFrame({"x": x, "y": np.zeros(len(x), dtype=int)})
    res = apply_operation(df, "O3_outliers", {"method": "isolation_forest", "action": "drop", "contamination": 0.1, "columns": ["x"], "target_col": "y"})
    assert res.change_log.n_rows_deleted >= 1
    _assert_exact_restore(df, res)


# --- O4: Deduplication (3 tests) ---

def test_o4_exact_deduplicate():
    df = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
    res = apply_operation(df, "O4_deduplicate", {"mode": "exact"})
    assert len(res.df_new) == 2
    assert res.change_log.n_rows_deleted == 1
    _assert_exact_restore(df, res)


def test_o4_exact_subset_deduplicate():
    df = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 2, 3]})
    res = apply_operation(df, "O4_deduplicate", {"mode": "exact", "columns": ["a"]})
    assert len(res.df_new) == 2
    _assert_exact_restore(df, res)


def test_o4_fuzzy_deduplicate():
    df = pd.DataFrame({"name": ["New York City", "new york  city ", "Boston"]})
    res = apply_operation(df, "O4_deduplicate", {"mode": "fuzzy", "threshold": 0.9})
    assert len(res.df_new) == 2
    assert res.change_log.n_rows_deleted == 1
    _assert_exact_restore(df, res)


# --- O5: Functional Dependency Repair (3 tests) ---

def test_o5_fd_majority_repair():
    df = pd.DataFrame({"zip": ["10001", "10001", "10001", "02101"], "city": ["NY", "NY", "NYC", "Boston"]})
    res = apply_operation(df, "O5_fd_repair", {"lhs_cols": ["zip"], "rhs_col": "city"})
    assert res.df_new.at[2, "city"] == "NY"
    assert res.change_log.n_cells_modified == 1
    _assert_exact_restore(df, res)


def test_o5_fd_multi_lhs():
    df = pd.DataFrame({"a": [1, 1, 1, 2], "b": [10, 10, 10, 20], "c": ["ok", "ok", "bad", "z"]})
    res = apply_operation(df, "O5_fd_repair", {"lhs_cols": ["a", "b"], "rhs_col": "c"})
    assert res.df_new.at[2, "c"] == "ok"
    _assert_exact_restore(df, res)


def test_o5_fd_min_group_size_respected():
    df = pd.DataFrame({"zip": ["10001", "02101"], "city": ["NY", "Boston"]})
    res = apply_operation(df, "O5_fd_repair", {"lhs_cols": ["zip"], "rhs_col": "city", "min_group_size": 2})
    assert res.change_log.n_cells_modified == 0
    _assert_exact_restore(df, res)


# --- O6: Format & Unit Normalization (3 tests) ---

def test_o6_case_normalization():
    df = pd.DataFrame({"city": ["  New  York ", "BOSTON", "boston"]})
    res = apply_operation(df, "O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": ["city"]})
    assert list(res.df_new["city"]) == ["new york", "boston", "boston"]
    _assert_exact_restore(df, res)


def test_o6_date_normalization():
    df = pd.DataFrame({"dt": ["2026/11/24", "Nov 24, 2026", "not_a_date"]})
    res = apply_operation(df, "O6_format_unit_norm", {"mode": "date", "columns": ["dt"]})
    assert res.df_new.at[0, "dt"] == "2026-11-24"
    assert res.df_new.at[1, "dt"] == "2026-11-24"
    assert res.df_new.at[2, "dt"] == "not_a_date"
    _assert_exact_restore(df, res)


def test_o6_unit_normalization():
    df = pd.DataFrame({"len": ["150 cm", "2 km", "50%"]})
    res = apply_operation(df, "O6_format_unit_norm", {"mode": "unit", "columns": ["len"]})
    assert res.df_new.at[0, "len"] == pytest.approx(1.5)
    assert res.df_new.at[1, "len"] == pytest.approx(2000.0)
    assert res.df_new.at[2, "len"] == pytest.approx(0.5)
    _assert_exact_restore(df, res)


# --- O7: Label Repair (3 tests) ---

def _make_label_df():
    rng = np.random.default_rng(123)
    x1 = np.concatenate([rng.normal(-3, 0.3, 30), rng.normal(3, 0.3, 30)])
    y = np.array([0] * 30 + [1] * 30)
    y[0] = 1  # obvious flipped label
    y[30] = 0  # obvious flipped label
    return pd.DataFrame({"x1": x1, "y": y})


def test_o7_label_relabel():
    df = _make_label_df()
    res = apply_operation(df, "O7_label_repair", {"target_col": "y", "action": "relabel", "conf_threshold": 0.7})
    assert res.df_new.at[0, "y"] == 0
    assert res.df_new.at[30, "y"] == 1
    _assert_exact_restore(df, res)


def test_o7_label_drop():
    df = _make_label_df()
    res = apply_operation(df, "O7_label_repair", {"target_col": "y", "action": "drop", "conf_threshold": 0.7})
    assert res.change_log.n_rows_deleted >= 2
    _assert_exact_restore(df, res)


def test_o7_label_high_threshold_safe():
    df = _make_label_df()
    res = apply_operation(df, "O7_label_repair", {"target_col": "y", "action": "relabel", "conf_threshold": 1.01})
    assert res.change_log.n_cells_modified == 0
    _assert_exact_restore(df, res)


# --- O8: Human Verify k Rows (3 tests) ---

def test_o8_human_verify_explicit_rows():
    clean = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    dirty = pd.DataFrame({"a": [99, 2, 88], "b": ["bad", "y", "z"]})
    res = apply_operation(dirty, "O8_human_verify_k", {"k": 1, "row_indices": [0]}, ground_truth=clean)
    assert res.df_new.at[0, "a"] == 1
    assert res.df_new.at[0, "b"] == "x"
    assert res.change_log.human_verified_rows == 1
    _assert_exact_restore(dirty, res)


def test_o8_human_verify_prioritizes_missing():
    clean = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
    dirty = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [10.0, np.nan, 30.0]})
    res = apply_operation(dirty, "O8_human_verify_k", {"k": 1}, ground_truth=clean)
    assert res.df_new.at[1, "a"] == 2.0
    assert res.df_new.at[1, "b"] == 20.0
    _assert_exact_restore(dirty, res)


def test_o8_human_verify_requires_ground_truth():
    dirty = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError):
        apply_operation(dirty, "O8_human_verify_k", {"k": 1}, ground_truth=None)


# --- O9: No-op (3 tests) ---

def test_o9_noop_identical():
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": ["x", "y", "z"]})
    res = apply_operation(df, "O9_noop", {})
    assert res.change_log.n_cells_modified == 0
    assert res.change_log.n_rows_deleted == 0
    _assert_exact_restore(df, res)


def test_o9_noop_does_not_alias_original():
    df = pd.DataFrame({"a": [1, 2]})
    res = apply_operation(df, "O9_noop", {})
    res.df_new.at[0, "a"] = 999
    assert df.at[0, "a"] == 1


def test_o9_executor_sequence_and_rollback():
    clean = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": ["x", "y", "z", "w"]})
    dirty = pd.DataFrame({"a": [1.0, np.nan, 3.0, 100.0], "b": [" X ", "y", "z", "w"]})
    ex = OperationExecutor(dirty, ground_truth=clean)
    ex.run_sequence([
        ("O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": ["b"]}),
        ("O1_impute", {"strategy": "median", "columns": ["a"]}),
        ("O3_outliers", {"method": "iqr", "action": "clip", "columns": ["a"]}),
        ("O9_noop", {}),
    ])
    assert ex.real_executions == 3
    restored = ex.rollback_all()
    pd.testing.assert_frame_equal(dirty, restored, check_dtype=False)


def test_cell_fix_harm_row_delete_undefined():
    clean = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    dirty = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    res = apply_operation(dirty, "O2_drop_missing_rows", {})
    fh = compute_cell_fix_harm(clean, dirty, res.df_new, res.change_log)
    assert fh["defined"] is False
    assert fh["n_fix"] is None and fh["n_harm"] is None
