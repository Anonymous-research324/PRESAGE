"""
Unified Data Operation Library (T2: O1-O9) for Data Operation Causal World Model.

Strict Taskbook Bottom Line:
- NO feature generation, NO feature selection, NO feature transformation.
- Unified interface: (df, params) -> OperationResult(df_new, change_log).
- ChangeLog guarantees exact lossless restoration of original DataFrame D from D'.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold


ALLOWED_OPERATIONS = (
    "O1_impute",
    "O2_drop_missing_rows",
    "O3_outliers",
    "O4_deduplicate",
    "O5_fd_repair",
    "O6_format_unit_norm",
    "O7_label_repair",
    "O8_human_verify_k",
    "O9_noop",
)

ROW_DELETING_OPS = {
    "O2_drop_missing_rows",
    "O3_outliers",
    "O4_deduplicate",
    "O7_label_repair",
}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except Exception:
        return False


def _values_equal(a: Any, b: Any) -> bool:
    if _is_missing(a) and _is_missing(b):
        return True
    if _is_missing(a) != _is_missing(b):
        return False
    try:
        if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            return bool(np.isclose(a, b, rtol=1e-12, atol=1e-12))
    except Exception:
        pass
    return a == b


@dataclass
class CellChange:
    row_index: Any
    col: str
    old_value: Any
    new_value: Any


@dataclass
class DeletedRow:
    row_index: Any
    position: int
    values: Dict[str, Any]


@dataclass
class ChangeLog:
    op_name: str
    params: Dict[str, Any]
    cell_changes: List[CellChange] = field(default_factory=list)
    deleted_rows: List[DeletedRow] = field(default_factory=list)
    orig_columns: List[str] = field(default_factory=list)
    orig_dtypes: Dict[str, str] = field(default_factory=dict)
    orig_index_name: Optional[str] = None
    human_verified_rows: int = 0

    @property
    def has_row_deletions(self) -> bool:
        return len(self.deleted_rows) > 0

    @property
    def n_cells_modified(self) -> int:
        return len(self.cell_changes)

    @property
    def n_rows_deleted(self) -> int:
        return len(self.deleted_rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_name": self.op_name,
            "params": copy.deepcopy(self.params),
            "n_cells_modified": self.n_cells_modified,
            "n_rows_deleted": self.n_rows_deleted,
            "human_verified_rows": self.human_verified_rows,
            "deleted_row_indices": [r.row_index for r in self.deleted_rows],
            "modified_cells": [
                {
                    "row_index": c.row_index,
                    "col": c.col,
                    "old_value": None if _is_missing(c.old_value) else c.old_value,
                    "new_value": None if _is_missing(c.new_value) else c.new_value,
                }
                for c in self.cell_changes
            ],
        }


@dataclass
class OperationResult:
    df_new: pd.DataFrame
    change_log: ChangeLog


def _build_change_log(
    df_orig: pd.DataFrame,
    df_new: pd.DataFrame,
    op_name: str,
    params: Dict[str, Any],
    human_verified_rows: int = 0,
) -> ChangeLog:
    orig_cols = list(df_orig.columns)
    orig_dtypes = {col: str(df_orig[col].dtype) for col in orig_cols}
    new_idx_set = set(df_new.index)

    deleted_rows: List[DeletedRow] = []
    for pos, idx in enumerate(df_orig.index):
        if idx not in new_idx_set:
            row_vals = {col: df_orig.at[idx, col] for col in orig_cols}
            deleted_rows.append(DeletedRow(row_index=idx, position=pos, values=row_vals))

    cell_changes: List[CellChange] = []
    surviving_indices = [idx for idx in df_orig.index if idx in new_idx_set]
    for idx in surviving_indices:
        for col in orig_cols:
            old_val = df_orig.at[idx, col]
            new_val = df_new.at[idx, col]
            if not _values_equal(old_val, new_val):
                cell_changes.append(
                    CellChange(row_index=idx, col=col, old_value=old_val, new_value=new_val)
                )

    return ChangeLog(
        op_name=op_name,
        params=copy.deepcopy(params),
        cell_changes=cell_changes,
        deleted_rows=deleted_rows,
        orig_columns=orig_cols,
        orig_dtypes=orig_dtypes,
        orig_index_name=df_orig.index.name,
        human_verified_rows=human_verified_rows,
    )


def revert_operation(df_new: pd.DataFrame, change_log: ChangeLog) -> pd.DataFrame:
    """Exactly restore original DataFrame D from (D', change_log)."""
    restored = df_new.copy(deep=True)

    # 1. Revert modified cells (cast column to object temporarily if needed for mixed/NaN restoration)
    if change_log.cell_changes:
        changed_cols = {c.col for c in change_log.cell_changes}
        for col in changed_cols:
            if col in restored.columns:
                restored[col] = restored[col].astype(object)
        for ch in change_log.cell_changes:
            restored.at[ch.row_index, ch.col] = ch.old_value

    # 2. Re-insert deleted rows at exact original positions
    if change_log.deleted_rows:
        surviving_map = {idx: restored.loc[idx].to_dict() for idx in restored.index}
        deleted_by_pos = {r.position: r for r in change_log.deleted_rows}
        total_rows = len(surviving_map) + len(deleted_by_pos)
        surviving_iter = iter(restored.index)

        ordered_indices: List[Any] = []
        ordered_rows: List[Dict[str, Any]] = []
        for pos in range(total_rows):
            if pos in deleted_by_pos:
                dr = deleted_by_pos[pos]
                ordered_indices.append(dr.row_index)
                ordered_rows.append(dr.values)
            else:
                s_idx = next(surviving_iter)
                ordered_indices.append(s_idx)
                ordered_rows.append(surviving_map[s_idx])

        restored = pd.DataFrame(ordered_rows, index=ordered_indices, columns=change_log.orig_columns)
        restored.index.name = change_log.orig_index_name

    # 3. Restore original column order and dtypes
    restored = restored[change_log.orig_columns]
    for col, dtype_str in change_log.orig_dtypes.items():
        try:
            restored[col] = restored[col].astype(dtype_str)
        except Exception:
            pass
    restored.index.name = change_log.orig_index_name
    return restored


def _select_columns(df: pd.DataFrame, cols: Optional[List[str]]) -> List[str]:
    if not cols:
        return list(df.columns)
    return [c for c in cols if c in df.columns]


def _op_o1_impute(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy(deep=True)
    strategy = params.get("strategy", "mean")
    target_col = params.get("target_col")
    cols = _select_columns(out, params.get("columns"))
    if target_col in cols and not params.get("include_target", False):
        cols = [c for c in cols if c != target_col]

    if strategy in ("mean", "median", "mode"):
        for col in cols:
            if not out[col].isna().any():
                continue
            if strategy == "mean" and pd.api.types.is_numeric_dtype(out[col]):
                fill_val = out[col].mean()
                if not pd.isna(fill_val):
                    out[col] = out[col].fillna(fill_val)
            elif strategy == "median" and pd.api.types.is_numeric_dtype(out[col]):
                fill_val = out[col].median()
                if not pd.isna(fill_val):
                    out[col] = out[col].fillna(fill_val)
            else:
                modes = out[col].mode(dropna=True)
                if len(modes) > 0:
                    out[col] = out[col].fillna(modes.iloc[0])
    elif strategy == "knn":
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c])]
        if num_cols and out[num_cols].isna().any().any():
            n_neighbors = int(params.get("n_neighbors", 5))
            imputer = KNNImputer(n_neighbors=max(1, min(n_neighbors, len(out) - 1)))
            valid_cols = [c for c in num_cols if not out[c].isna().all()]
            if valid_cols:
                imputed = imputer.fit_transform(out[valid_cols].to_numpy(dtype=float))
                for j, c in enumerate(valid_cols):
                    mask = out[c].isna()
                    if mask.any():
                        out.loc[mask, c] = imputed[mask.to_numpy(), j]
        # Fallback mode for non-numeric columns in cols
        for col in [c for c in cols if c not in num_cols]:
            if out[col].isna().any():
                modes = out[col].mode(dropna=True)
                if len(modes) > 0:
                    out[col] = out[col].fillna(modes.iloc[0])
    elif strategy == "model":
        num_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c]) and c != target_col]
        for col in cols:
            if not out[col].isna().any():
                continue
            if col in num_cols and len(num_cols) >= 2:
                feat_cols = [c for c in num_cols if c != col and not out[c].isna().all()]
                obs_mask = ~out[col].isna()
                if obs_mask.sum() >= 5 and feat_cols:
                    X_all = out[feat_cols].copy()
                    for fc in feat_cols:
                        X_all[fc] = X_all[fc].fillna(X_all[fc].median())
                    reg = Ridge(alpha=1.0)
                    reg.fit(X_all.loc[obs_mask].to_numpy(dtype=float), out.loc[obs_mask, col].to_numpy(dtype=float))
                    miss_mask = out[col].isna()
                    preds = reg.predict(X_all.loc[miss_mask].to_numpy(dtype=float))
                    out.loc[miss_mask, col] = preds
                    continue
            # Fallback for non-numeric or insufficient numeric predictors
            modes = out[col].mode(dropna=True)
            if len(modes) > 0:
                out[col] = out[col].fillna(modes.iloc[0])
    else:
        raise ValueError(f"Unsupported O1_impute strategy: {strategy}")
    return out


def _op_o2_drop_missing_rows(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    cols = _select_columns(df, params.get("columns"))
    if not cols:
        return df.copy(deep=True)
    return df.dropna(subset=cols).copy(deep=True)


def _op_o3_outliers(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy(deep=True)
    method = params.get("method", "iqr")  # iqr | isolation_forest
    action = params.get("action", "clip")  # clip | drop
    target_col = params.get("target_col")
    cols = _select_columns(out, params.get("columns"))
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c]) and c != target_col]
    if not num_cols or len(out) < 4:
        return out

    if method == "iqr":
        k = float(params.get("iqr_k", 1.5))
        drop_mask = pd.Series(False, index=out.index)
        for col in num_cols:
            s = out[col].dropna()
            if len(s) < 4:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lo, hi = q1 - k * iqr, q3 + k * iqr
            col_out = (out[col] < lo) | (out[col] > hi)
            if action == "clip":
                if col_out.any():
                    out[col] = out[col].clip(lower=lo, upper=hi)
            elif action == "drop":
                drop_mask = drop_mask | col_out.fillna(False)
            else:
                raise ValueError(f"Unsupported O3 action: {action}")
        if action == "drop":
            out = out.loc[~drop_mask].copy(deep=True)
    elif method == "isolation_forest":
        contamination = float(params.get("contamination", 0.05))
        seed = int(params.get("seed", 42))
        X = out[num_cols].copy()
        for c in num_cols:
            med = X[c].median()
            X[c] = X[c].fillna(0.0 if pd.isna(med) else med)
        iso = IsolationForest(contamination=min(max(contamination, 0.005), 0.45), random_state=seed)
        preds = iso.fit_predict(X.to_numpy(dtype=float))
        is_outlier = pd.Series(preds == -1, index=out.index)
        if action == "drop":
            out = out.loc[~is_outlier].copy(deep=True)
        elif action == "clip":
            for col in num_cols:
                inliers = out.loc[~is_outlier, col].dropna()
                if len(inliers) >= 2:
                    lo, hi = inliers.quantile(0.01), inliers.quantile(0.99)
                    out.loc[is_outlier, col] = out.loc[is_outlier, col].clip(lower=lo, upper=hi)
        else:
            raise ValueError(f"Unsupported O3 action: {action}")
    else:
        raise ValueError(f"Unsupported O3 method: {method}")
    return out


def _op_o4_deduplicate(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    mode = params.get("mode", "exact")  # exact | fuzzy
    subset = _select_columns(df, params.get("columns"))
    keep = params.get("keep", "first")

    if mode == "exact":
        return df.drop_duplicates(subset=subset, keep=keep).copy(deep=True)
    elif mode == "fuzzy":
        threshold = float(params.get("threshold", 0.90))
        row_strs = []
        for _, row in df[subset].iterrows():
            parts = [
                "" if _is_missing(v) else re.sub(r"\s+", " ", str(v).strip().lower())
                for v in row.values
            ]
            row_strs.append("|".join(parts))

        keep_mask = [True] * len(df)
        kept_strs: List[str] = []
        for i, s in enumerate(row_strs):
            is_dup = False
            for ks in kept_strs:
                if s == ks or SequenceMatcher(None, s, ks).ratio() >= threshold:
                    is_dup = True
                    break
            if is_dup:
                keep_mask[i] = False
            else:
                kept_strs.append(s)
        return df.loc[keep_mask].copy(deep=True)
    else:
        raise ValueError(f"Unsupported O4 mode: {mode}")


def _op_o5_fd_repair(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy(deep=True)
    lhs = params.get("lhs_cols")
    rhs = params.get("rhs_col")
    min_group_size = int(params.get("min_group_size", 2))
    if not lhs or not rhs or rhs not in out.columns:
        return out
    lhs = [c for c in lhs if c in out.columns and c != rhs]
    if not lhs:
        return out

    grouped = out.groupby(lhs, dropna=True)
    for _, idx_list in grouped.groups.items():
        if len(idx_list) < min_group_size:
            continue
        rhs_vals = out.loc[idx_list, rhs].dropna()
        if len(rhs_vals) == 0:
            continue
        majority = rhs_vals.mode().iloc[0]
        out.loc[idx_list, rhs] = majority
    return out


_UNIT_SCALE = {
    "cm": ("m", 0.01),
    "mm": ("m", 0.001),
    "km": ("m", 1000.0),
    "g": ("kg", 0.001),
    "lb": ("kg", 0.45359237),
    "oz": ("kg", 0.0283495),
}


def _normalize_unit_cell(val: Any) -> Any:
    if _is_missing(val) or not isinstance(val, str):
        return val
    s = val.strip()
    m = re.match(r"^\$?\s*([-+]?\d*\.?\d+)\s*([a-zA-Z%]+)?$", s)
    if not m:
        return val
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "%":
        return round(num / 100.0, 6)
    if unit in _UNIT_SCALE:
        _, factor = _UNIT_SCALE[unit]
        return round(num * factor, 6)
    if s.startswith("$"):
        return num
    return val


def _op_o6_format_unit_norm(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy(deep=True)
    mode = params.get("mode", "case")  # case | date | unit
    cols = _select_columns(out, params.get("columns"))
    target_col = params.get("target_col")
    if target_col in cols and not params.get("include_target", False):
        cols = [c for c in cols if c != target_col]

    for col in cols:
        if mode == "case":
            case_style = params.get("case_style", "lower")
            if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
                def _norm_case(v: Any) -> Any:
                    if _is_missing(v) or not isinstance(v, str):
                        return v
                    s = re.sub(r"\s+", " ", v.strip())
                    if case_style == "lower":
                        return s.lower()
                    if case_style == "upper":
                        return s.upper()
                    if case_style == "title":
                        return s.title()
                    return s
                out[col] = out[col].map(_norm_case)
        elif mode == "date":
            if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
                def _norm_date(v: Any) -> Any:
                    if _is_missing(v) or not isinstance(v, str):
                        return v
                    dt = pd.to_datetime(v, errors="coerce")
                    if pd.isna(dt):
                        return v
                    return dt.strftime("%Y-%m-%d")
                out[col] = out[col].map(_norm_date)
        elif mode == "unit":
            if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
                out[col] = out[col].map(_normalize_unit_cell)
        else:
            raise ValueError(f"Unsupported O6 mode: {mode}")
    return out


def _op_o7_label_repair(df: pd.DataFrame, params: Dict[str, Any]) -> pd.DataFrame:
    out = df.copy(deep=True)
    target_col = params.get("target_col")
    if not target_col or target_col not in out.columns:
        return out
    action = params.get("action", "relabel")  # relabel | drop
    conf_threshold = float(params.get("conf_threshold", 0.75))
    seed = int(params.get("seed", 42))

    valid_mask = ~out[target_col].isna()
    if valid_mask.sum() < 12:
        return out

    y_raw = out.loc[valid_mask, target_col]
    classes, y_enc = np.unique(y_raw.astype(str), return_inverse=True)
    if len(classes) < 2:
        return out
    min_class_count = int(np.bincount(y_enc).min())
    n_splits = min(3, min_class_count)
    if n_splits < 2:
        return out

    feat_cols = [c for c in out.columns if c != target_col]
    X_df = out.loc[valid_mask, feat_cols].copy()
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(X_df[c]):
            med = X_df[c].median()
            X_df[c] = X_df[c].fillna(0.0 if pd.isna(med) else med)
        else:
            X_df[c] = pd.Categorical(X_df[c].astype(str)).codes.astype(float)
    X = X_df.to_numpy(dtype=float)

    oof_probs = np.zeros((len(y_enc), len(classes)), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(X, y_enc):
        clf = RandomForestClassifier(n_estimators=30, max_depth=6, random_state=seed)
        clf.fit(X[tr], y_enc[tr])
        probs = clf.predict_proba(X[va])
        for ci, cls_id in enumerate(clf.classes_):
            oof_probs[va, cls_id] = probs[:, ci]

    pred_cls = oof_probs.argmax(axis=1)
    pred_conf = oof_probs.max(axis=1)
    suspicious = (pred_cls != y_enc) & (pred_conf >= conf_threshold)
    valid_indices = out.index[valid_mask]
    sus_indices = valid_indices[suspicious]

    if action == "drop":
        out = out.drop(index=sus_indices).copy(deep=True)
    elif action == "relabel":
        orig_class_vals = {}
        for c_str in classes:
            sample_val = y_raw[y_raw.astype(str) == c_str].iloc[0]
            orig_class_vals[c_str] = sample_val
        for pos_i, is_sus in enumerate(suspicious):
            if is_sus:
                idx = valid_indices[pos_i]
                out.at[idx, target_col] = orig_class_vals[classes[pred_cls[pos_i]]]
    else:
        raise ValueError(f"Unsupported O7 action: {action}")
    return out


def _op_o8_human_verify_k(
    df: pd.DataFrame,
    params: Dict[str, Any],
    ground_truth: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, int]:
    out = df.copy(deep=True)
    if ground_truth is None:
        raise ValueError("O8_human_verify_k requires ground_truth table to return verified row values.")
    k = int(params.get("k", 5))
    if k <= 0 or len(out) == 0:
        return out, 0

    explicit_rows = params.get("row_indices")
    if explicit_rows is not None:
        chosen = [r for r in explicit_rows if r in out.index and r in ground_truth.index][:k]
    else:
        # Prioritize rows with missing values or deterministic seeded selection
        miss_counts = out.isna().sum(axis=1)
        if miss_counts.sum() > 0:
            chosen = list(miss_counts.sort_values(ascending=False).index[:k])
        else:
            rng = np.random.default_rng(int(params.get("seed", 42)))
            avail = [idx for idx in out.index if idx in ground_truth.index]
            chosen = list(rng.choice(avail, size=min(k, len(avail)), replace=False))

    cols = _select_columns(out, params.get("columns"))
    for idx in chosen:
        if idx not in ground_truth.index:
            continue
        for col in cols:
            if col in ground_truth.columns:
                gt_val = ground_truth.at[idx, col]
                if not _values_equal(out.at[idx, col], gt_val):
                    if out[col].dtype != ground_truth[col].dtype:
                        out[col] = out[col].astype(object)
                    out.at[idx, col] = gt_val
    return out, len(chosen)


def apply_operation(
    df: pd.DataFrame,
    op_name: str,
    params: Optional[Dict[str, Any]] = None,
    ground_truth: Optional[pd.DataFrame] = None,
) -> OperationResult:
    """Unified entry point for O1-O9 data operations."""
    if op_name not in ALLOWED_OPERATIONS:
        raise ValueError(f"Operation '{op_name}' is not in allowed O1-O9 taskbook operations.")
    params = dict(params or {})
    human_rows = 0

    if op_name == "O1_impute":
        df_new = _op_o1_impute(df, params)
    elif op_name == "O2_drop_missing_rows":
        df_new = _op_o2_drop_missing_rows(df, params)
    elif op_name == "O3_outliers":
        df_new = _op_o3_outliers(df, params)
    elif op_name == "O4_deduplicate":
        df_new = _op_o4_deduplicate(df, params)
    elif op_name == "O5_fd_repair":
        df_new = _op_o5_fd_repair(df, params)
    elif op_name == "O6_format_unit_norm":
        df_new = _op_o6_format_unit_norm(df, params)
    elif op_name == "O7_label_repair":
        df_new = _op_o7_label_repair(df, params)
    elif op_name == "O8_human_verify_k":
        df_new, human_rows = _op_o8_human_verify_k(df, params, ground_truth=ground_truth)
    elif op_name == "O9_noop":
        df_new = df.copy(deep=True)
    else:
        raise ValueError(f"Unhandled operation: {op_name}")

    log = _build_change_log(df, df_new, op_name=op_name, params=params, human_verified_rows=human_rows)
    return OperationResult(df_new=df_new, change_log=log)


class OperationExecutor:
    """Executes a sequence of operations, accumulates change logs, and supports exact rollback."""

    def __init__(self, df_initial: pd.DataFrame, ground_truth: Optional[pd.DataFrame] = None):
        self.df_initial = df_initial.copy(deep=True)
        self.df_current = df_initial.copy(deep=True)
        self.ground_truth = ground_truth
        self.history: List[ChangeLog] = []
        self.real_executions: int = 0
        self.total_human_verified_rows: int = 0

    def step(self, op_name: str, params: Optional[Dict[str, Any]] = None) -> OperationResult:
        res = apply_operation(self.df_current, op_name, params=params, ground_truth=self.ground_truth)
        self.df_current = res.df_new
        self.history.append(res.change_log)
        if op_name != "O9_noop":
            self.real_executions += 1
        self.total_human_verified_rows += res.change_log.human_verified_rows
        return res

    def run_sequence(self, steps: List[Tuple[str, Dict[str, Any]]]) -> pd.DataFrame:
        for op_name, params in steps:
            self.step(op_name, params)
        return self.df_current

    def rollback_all(self) -> pd.DataFrame:
        df = self.df_current.copy(deep=True)
        for log in reversed(self.history):
            df = revert_operation(df, log)
        return df


def compute_cell_fix_harm(
    df_clean: pd.DataFrame,
    df_dirty: pd.DataFrame,
    df_new: pd.DataFrame,
    change_log: ChangeLog,
) -> Dict[str, Any]:
    """
    Compute ground-truth n_fix, n_harm, and per-cell fix labels.
    Per Taskbook Section 10: row-deleting operations do NOT report n_fix / n_harm.
    """
    if change_log.has_row_deletions:
        return {"defined": False, "n_fix": None, "n_harm": None, "cell_labels": {}}

    n_fix = 0
    n_harm = 0
    cell_labels: Dict[Tuple[Any, str], int] = {}
    for ch in change_log.cell_changes:
        gt_val = df_clean.at[ch.row_index, ch.col]
        was_correct = _values_equal(ch.old_value, gt_val)
        now_correct = _values_equal(ch.new_value, gt_val)
        if not was_correct and now_correct:
            n_fix += 1
            cell_labels[(ch.row_index, ch.col)] = 1
        elif was_correct and not now_correct:
            n_harm += 1
            cell_labels[(ch.row_index, ch.col)] = 0
        else:
            cell_labels[(ch.row_index, ch.col)] = 1 if now_correct else 0
    return {"defined": True, "n_fix": n_fix, "n_harm": n_harm, "cell_labels": cell_labels}
