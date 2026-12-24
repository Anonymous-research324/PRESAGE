"""
T3 Synthetic Causal Prior Generator (v1 — Multi-core Parallel, Error-Matched Sampling, Table-Grouped Eval).

Upgrades from Pilot P1 diagnostics:
- 70% error-matched applicable operations + 30% random/noop operations -> healthy non-zero delta_u signal.
- Clean test split = 200 rows + continuous ROC-AUC metric -> high-SNR delta_u supervision.
- Per-sample deterministic seeding -> bit-identical reproducibility regardless of worker count.
- Table-grouped synthetic evaluation generator for per-table Spearman & paired Wilcoxon tests (Gate 1).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

from ops import apply_operation, compute_cell_fix_harm


HELDOUT_OPS = {"O5_fd_repair", "O7_label_repair"}
HELDOUT_ERRORS = {"fd_violation", "label_error"}

TRAIN_OPS = [
    "O1_impute",
    "O2_drop_missing_rows",
    "O3_outliers",
    "O4_deduplicate",
    "O6_format_unit_norm",
    "O8_human_verify_k",
    "O9_noop",
]

TRAIN_ERRORS = [
    "mcar_missing",
    "mar_missing",
    "mnar_missing",
    "numeric_outlier",
    "duplicate_rows",
    "format_unit_error",
]

ERROR_TO_APPLICABLE_OPS = {
    "mcar_missing": ["O1_impute", "O2_drop_missing_rows", "O8_human_verify_k"],
    "mar_missing": ["O1_impute", "O2_drop_missing_rows", "O8_human_verify_k"],
    "mnar_missing": ["O1_impute", "O2_drop_missing_rows", "O8_human_verify_k"],
    "numeric_outlier": ["O3_outliers", "O8_human_verify_k"],
    "duplicate_rows": ["O4_deduplicate"],
    "format_unit_error": ["O6_format_unit_norm", "O8_human_verify_k"],
    "fd_violation": ["O5_fd_repair", "O8_human_verify_k"],
    "label_error": ["O7_label_repair", "O8_human_verify_k"],
}


@dataclass
class PriorConfig:
    n_samples: int = 10000
    seed: int = 42
    mode: str = "train_holdout"  # train_holdout | eval_heldout_only | full
    min_rows: int = 100
    max_rows: int = 180
    clean_test_rows: int = 200
    min_cols: int = 6
    max_cols: int = 10
    max_tensor_rows: int = 128
    max_tensor_cols: int = 12
    matched_op_prob: float = 0.75
    metric: str = "roc_auc"  # roc_auc | accuracy
    downstream_learner: str = "gbdt_xgb"

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _sample_scm_clean_table(
    rng: np.random.Generator, n_rows: int, n_features: int
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    data: Dict[str, np.ndarray] = {}
    col_types: Dict[str, str] = {}
    fd_pair: Optional[Tuple[str, str]] = None

    for j in range(n_features):
        col = f"f{j}"
        parents = [f"f{p}" for p in range(j) if rng.random() < 0.35]
        noise = rng.normal(0.0, rng.uniform(0.3, 1.0), size=n_rows)
        if not parents:
            vals = rng.normal(rng.uniform(-1, 1), rng.uniform(0.8, 1.8), size=n_rows)
        else:
            lin = np.zeros(n_rows)
            for p in parents:
                pv = data[p]
                if pv.dtype.kind not in "iuf":
                    pv = pd.Categorical(pv).codes.astype(float)
                lin += rng.uniform(-1.5, 1.5) * pv
            mech = rng.choice(["linear", "tanh", "square", "sin"])
            if mech == "linear":
                vals = lin + noise
            elif mech == "tanh":
                vals = 2.0 * np.tanh(lin) + noise
            elif mech == "square":
                vals = 0.3 * (lin ** 2) + 0.5 * lin + noise
            else:
                vals = 1.5 * np.sin(lin) + noise

        if j >= 1 and rng.random() < 0.25:
            q = np.quantile(vals, [0.33, 0.66])
            cats = np.where(vals <= q[0], "cat_a", np.where(vals <= q[1], "cat_b", "cat_c"))
            data[col] = cats.astype(object)
            col_types[col] = "cat"
        else:
            data[col] = vals.astype(float)
            col_types[col] = "num"

    if n_features >= 4:
        lhs_col = f"f{n_features - 2}"
        rhs_col = f"f{n_features - 1}"
        raw_lhs = data[lhs_col]
        if raw_lhs.dtype.kind in "iuf":
            bins = np.quantile(raw_lhs, [0.25, 0.5, 0.75])
            grp = np.digitize(raw_lhs, bins)
            data[lhs_col] = np.array([f"g{g}" for g in grp], dtype=object)
            col_types[lhs_col] = "cat"
        mapping = {"g0": "r0", "g1": "r1", "g2": "r0", "g3": "r2", "cat_a": "r0", "cat_b": "r1", "cat_c": "r2"}
        data[rhs_col] = np.array([mapping.get(str(v), "r0") for v in data[lhs_col]], dtype=object)
        col_types[rhs_col] = "cat"
        fd_pair = (lhs_col, rhs_col)

    logits = np.zeros(n_rows)
    for j in range(n_features):
        col = f"f{j}"
        w = rng.uniform(-1.5, 1.5) if rng.random() < 0.8 else 0.0
        v = data[col]
        if v.dtype.kind not in "iuf":
            v = pd.Categorical(v).codes.astype(float)
        v_std = (v - np.mean(v)) / (np.std(v) + 1e-6)
        logits += w * v_std
    logits += rng.normal(0, 0.6, size=n_rows)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (probs >= np.median(probs)).astype(int)
    data["target"] = y
    col_types["target"] = "target"

    return pd.DataFrame(data), {"col_types": col_types, "fd_pair": fd_pair, "target_col": "target"}


def inject_errors(
    df_clean: pd.DataFrame,
    meta: Dict[str, Any],
    error_type: str,
    rng: np.random.Generator,
    rate: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = df_clean.copy(deep=True)
    n = len(df)
    target_col = meta["target_col"]
    num_cols = [c for c, t in meta["col_types"].items() if t == "num"]
    cat_cols = [c for c, t in meta["col_types"].items() if t == "cat"]
    feat_cols = [c for c in df.columns if c != target_col]
    rate = float(rate if rate is not None else rng.uniform(0.10, 0.35))
    info: Dict[str, Any] = {"error_type": error_type, "rate": round(rate, 4)}

    if error_type == "mcar_missing" and feat_cols:
        cols = list(rng.choice(feat_cols, size=max(1, min(3, len(feat_cols))), replace=False))
        for c in cols:
            df.loc[rng.random(n) < rate, c] = np.nan
        info["cols"] = cols
    elif error_type == "mar_missing" and len(num_cols) >= 2:
        driver, target_c = list(rng.choice(num_cols, size=2, replace=False))
        thresh = df[driver].quantile(1.0 - rate)
        df.loc[(df[driver] >= thresh) & (rng.random(n) < 0.85), target_c] = np.nan
        info["cols"] = [target_c]
    elif error_type == "mnar_missing" and num_cols:
        c = str(rng.choice(num_cols))
        thresh = df[c].quantile(1.0 - rate)
        df.loc[(df[c] >= thresh) & (rng.random(n) < 0.85), c] = np.nan
        info["cols"] = [c]
    elif error_type == "numeric_outlier" and num_cols:
        cols = list(rng.choice(num_cols, size=max(1, min(2, len(num_cols))), replace=False))
        for c in cols:
            std = float(df[c].std() or 1.0)
            mask = rng.random(n) < min(rate, 0.20)
            signs = rng.choice([-1.0, 1.0], size=int(mask.sum()))
            df.loc[mask, c] = df.loc[mask, c] + signs * rng.uniform(6.0, 18.0, size=int(mask.sum())) * std
        info["cols"] = cols
    elif error_type == "duplicate_rows":
        n_dup = max(4, int(n * min(rate, 0.25)))
        dup_idx = rng.choice(df.index, size=n_dup, replace=True)
        dup_rows = df.loc[dup_idx].copy(deep=True)
        max_idx = int(df.index.max()) + 1
        dup_rows.index = range(max_idx, max_idx + len(dup_rows))
        df = pd.concat([df, dup_rows], axis=0)
        info["n_duplicates_added"] = n_dup
    elif error_type == "format_unit_error" and cat_cols:
        c = str(rng.choice(cat_cols))
        mask = rng.random(n) < rate
        df[c] = df[c].astype(object)
        for idx in df.index[mask]:
            v = str(df.at[idx, c])
            df.at[idx, c] = f"  {v.upper()} " if rng.random() < 0.5 else f"{v.title()}  "
        info["cols"] = [c]
    elif error_type == "fd_violation" and meta.get("fd_pair"):
        lhs, rhs = meta["fd_pair"]
        mask = rng.random(n) < min(rate, 0.28)
        choices = ["r0", "r1", "r2"]
        for idx in df.index[mask]:
            cur = str(df.at[idx, rhs])
            alts = [x for x in choices if x != cur]
            df.at[idx, rhs] = str(rng.choice(alts))
        info["fd_pair"] = [lhs, rhs]
    elif error_type == "label_error":
        mask = rng.random(n) < min(rate, 0.25)
        uniq_y = list(df[target_col].dropna().unique())
        if len(uniq_y) >= 2:
            for idx in df.index[mask]:
                cur = df.at[idx, target_col]
                alts = [u for u in uniq_y if u != cur]
                if alts:
                    df.at[idx, target_col] = alts[int(rng.integers(0, len(alts)))]
        info["cols"] = [target_col]
    else:
        c = feat_cols[0]
        df.loc[rng.random(n) < rate, c] = np.nan
        info["error_type"] = "mcar_missing"
        info["cols"] = [c]

    return df, info


def _build_op_params(
    op: str, df_dirty: pd.DataFrame, meta: Dict[str, Any], rng: np.random.Generator
) -> Dict[str, Any]:
    target_col = meta["target_col"]
    num_cols = [c for c, t in meta["col_types"].items() if t == "num"]
    cat_cols = [c for c, t in meta["col_types"].items() if t == "cat"]
    feat_cols = [c for c in df_dirty.columns if c != target_col]

    if op == "O1_impute":
        strat = str(rng.choice(["mean", "median", "mode", "knn", "model"]))
        return {"strategy": strat, "columns": feat_cols, "target_col": target_col}
    if op == "O2_drop_missing_rows":
        cols = [str(rng.choice(feat_cols))] if rng.random() < 0.4 else feat_cols
        return {"columns": cols}
    if op == "O3_outliers":
        method = str(rng.choice(["iqr", "isolation_forest"]))
        action = str(rng.choice(["clip", "drop"]))
        return {"method": method, "action": action, "columns": num_cols, "target_col": target_col, "seed": int(rng.integers(0, 100000))}
    if op == "O4_deduplicate":
        return {"mode": "exact", "columns": feat_cols}
    if op == "O5_fd_repair":
        if meta.get("fd_pair"):
            lhs, rhs = meta["fd_pair"]
            return {"lhs_cols": [lhs], "rhs_col": rhs}
        return {"lhs_cols": [feat_cols[0]], "rhs_col": feat_cols[-1]}
    if op == "O6_format_unit_norm":
        cols = cat_cols if cat_cols else feat_cols[:1]
        return {"mode": "case", "case_style": "lower", "columns": cols, "target_col": target_col}
    if op == "O7_label_repair":
        action = str(rng.choice(["relabel", "drop"]))
        return {"target_col": target_col, "action": action, "conf_threshold": float(rng.choice([0.65, 0.75, 0.85])), "seed": int(rng.integers(0, 100000))}
    if op == "O8_human_verify_k":
        return {"k": int(rng.choice([8, 15, 25])), "seed": int(rng.integers(0, 100000))}
    return {}


def _encode_df_numeric(df: pd.DataFrame, target_col: str, ref_maps: Optional[Dict[str, Dict[str, float]]] = None):
    feat_cols = [c for c in df.columns if c != target_col]
    maps = {} if ref_maps is None else ref_maps
    cols_arr = []
    for c in feat_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            cols_arr.append(df[c].to_numpy(dtype=float))
        else:
            s = df[c].astype(object)
            if c not in maps:
                uniq = sorted({str(v) for v in s.dropna().unique()})
                maps[c] = {u: float(i) for i, u in enumerate(uniq)}
            m = maps[c]
            arr = np.array([np.nan if pd.isna(v) else m.get(str(v), -1.0) for v in s], dtype=float)
            cols_arr.append(arr)
    X = np.column_stack(cols_arr) if cols_arr else np.zeros((len(df), 1), dtype=float)
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
    return X, y, maps


def _eval_gbdt_metric(df_train: pd.DataFrame, df_eval: pd.DataFrame, target_col: str, seed: int, metric: str = "roc_auc") -> float:
    if len(df_train) < 12 or df_train[target_col].nunique(dropna=True) < 2 or df_eval[target_col].nunique(dropna=True) < 2:
        return 0.5
    X_tr, y_tr, maps = _encode_df_numeric(df_train, target_col)
    X_ev, y_ev, _ = _encode_df_numeric(df_eval, target_col, ref_maps=maps)
    clf = xgb.XGBClassifier(
        n_estimators=25,
        max_depth=3,
        learning_rate=0.15,
        subsample=0.9,
        random_state=seed,
        n_jobs=1,
        eval_metric="logloss",
        verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    if metric == "roc_auc":
        probs = clf.predict_proba(X_ev)[:, 1]
        return float(roc_auc_score(y_ev, probs))
    preds = clf.predict(X_ev)
    return float(accuracy_score(y_ev, preds))


def _table_pair_to_tensors(
    df_dirty: pd.DataFrame,
    df_new: pd.DataFrame,
    change_log,
    cell_fix_labels: Dict[Tuple[Any, str], int],
    target_col: str,
    max_rows: int,
    max_cols: int,
) -> Dict[str, np.ndarray]:
    cols = list(df_dirty.columns)[:max_cols]
    row_indices = list(df_dirty.index)[:max_rows]
    deleted_set = {r.row_index for r in change_log.deleted_rows}
    mod_map = {(c.row_index, c.col): c.new_value for c in change_log.cell_changes}

    x_old = np.zeros((max_rows, max_cols), dtype=np.float32)
    miss_old = np.zeros((max_rows, max_cols), dtype=np.float32)
    is_mod = np.zeros((max_rows, max_cols), dtype=np.float32)
    x_new = np.zeros((max_rows, max_cols), dtype=np.float32)
    miss_new = np.zeros((max_rows, max_cols), dtype=np.float32)
    is_tgt = np.zeros((max_rows, max_cols), dtype=np.float32)
    row_del = np.zeros((max_rows, max_cols), dtype=np.float32)
    valid_mask = np.zeros((max_rows, max_cols), dtype=np.float32)
    cell_fix_tgt = np.zeros((max_rows, max_cols), dtype=np.float32)
    cell_fix_mask = np.zeros((max_rows, max_cols), dtype=np.float32)

    for j, col in enumerate(cols):
        is_num = pd.api.types.is_numeric_dtype(df_dirty[col])
        vocab: Dict[str, float] = {}
        if not is_num:
            vals_all = list(df_dirty[col].dropna().astype(str).unique())
            if col in df_new.columns:
                vals_all += list(df_new[col].dropna().astype(str).unique())
            uniq = sorted(set(vals_all))
            vocab = {u: float(k) / max(1.0, float(len(uniq) - 1)) for k, u in enumerate(uniq)}
            mu, sd = 0.5, 0.5
        else:
            s_clean = pd.to_numeric(df_dirty[col], errors="coerce").dropna()
            mu = float(s_clean.mean()) if len(s_clean) else 0.0
            sd = float(s_clean.std()) if len(s_clean) > 1 and s_clean.std() > 1e-6 else 1.0

        for i, ridx in enumerate(row_indices):
            valid_mask[i, j] = 1.0
            if col == target_col:
                is_tgt[i, j] = 1.0
            ov = df_dirty.at[ridx, col]
            if pd.isna(ov):
                miss_old[i, j] = 1.0
            else:
                v_num = float(ov) if is_num else vocab.get(str(ov), 0.0)
                x_old[i, j] = float(np.clip((v_num - mu) / sd, -10.0, 10.0))

            if ridx in deleted_set:
                row_del[i, j] = 1.0
                miss_new[i, j] = 1.0
            else:
                if (ridx, col) in mod_map:
                    is_mod[i, j] = 1.0
                    nv = mod_map[(ridx, col)]
                    if (ridx, col) in cell_fix_labels:
                        cell_fix_tgt[i, j] = float(cell_fix_labels[(ridx, col)])
                        cell_fix_mask[i, j] = 1.0
                else:
                    nv = ov
                if pd.isna(nv):
                    miss_new[i, j] = 1.0
                else:
                    try:
                        v_num = float(nv) if is_num else vocab.get(str(nv), 0.0)
                    except Exception:
                        v_num = vocab.get(str(nv), 0.0)
                    x_new[i, j] = float(np.clip((v_num - mu) / sd, -10.0, 10.0))

    pair_feats = np.stack([x_old, miss_old, is_mod, x_new, miss_new, is_tgt, row_del], axis=-1)
    before_feats = np.stack([x_old, miss_old, is_tgt], axis=-1)
    after_feats = np.stack([x_new, miss_new, is_tgt], axis=-1)
    after_valid = valid_mask * (1.0 - row_del)
    return {
        "pair_feats": pair_feats,
        "before_feats": before_feats,
        "after_feats": after_feats,
        "valid_mask": valid_mask,
        "after_valid": after_valid,
        "cell_fix_tgt": cell_fix_tgt,
        "cell_fix_mask": cell_fix_mask,
    }


def _generate_one_sample(args: Tuple[int, Dict[str, Any]]) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    sample_id, cfg_dict = args
    cfg = PriorConfig(**cfg_dict)
    rng = np.random.default_rng(cfg.seed * 1_000_003 + sample_id)

    if cfg.mode == "train_holdout":
        allowed_ops = list(TRAIN_OPS)
        allowed_errors = list(TRAIN_ERRORS)
    elif cfg.mode == "eval_heldout_only":
        allowed_ops = sorted(HELDOUT_OPS)
        allowed_errors = sorted(HELDOUT_ERRORS)
    else:
        allowed_ops = list(TRAIN_OPS) + sorted(HELDOUT_OPS)
        allowed_errors = list(TRAIN_ERRORS) + sorted(HELDOUT_ERRORS)

    n_rows = int(rng.integers(cfg.min_rows, cfg.max_rows + 1))
    n_feats = int(rng.integers(cfg.min_cols - 1, cfg.max_cols))
    df_all, meta = _sample_scm_clean_table(rng, n_rows + cfg.clean_test_rows, n_feats)
    df_tr_clean, df_te_clean = train_test_split(
        df_all, test_size=cfg.clean_test_rows, random_state=int(rng.integers(0, 1_000_000)), stratify=df_all["target"]
    )
    df_tr_clean = df_tr_clean.reset_index(drop=True)
    df_te_clean = df_te_clean.reset_index(drop=True)

    err_type = str(rng.choice(allowed_errors))
    df_dirty, err_info = inject_errors(df_tr_clean, meta, err_type, rng)
    actual_err = err_info["error_type"]

    # Mixed op sampling: matched_op_prob applicable op, else random allowed op
    app_ops = [o for o in ERROR_TO_APPLICABLE_OPS.get(actual_err, []) if o in allowed_ops]
    if app_ops and rng.random() < cfg.matched_op_prob:
        op_name = str(rng.choice(app_ops))
    else:
        op_name = str(rng.choice(allowed_ops))
    op_params = _build_op_params(op_name, df_dirty, meta, rng)

    if cfg.mode == "train_holdout":
        assert op_name not in HELDOUT_OPS, f"Holdout op leak: {op_name}"
        assert actual_err not in HELDOUT_ERRORS, f"Holdout error leak: {actual_err}"

    gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
    res = apply_operation(df_dirty, op_name, params=op_params, ground_truth=gt_o8)
    df_new, clog = res.df_new, res.change_log

    eval_seed = int(rng.integers(0, 1_000_000))
    u_before = _eval_gbdt_metric(df_dirty, df_te_clean, "target", eval_seed, metric=cfg.metric)
    u_after = _eval_gbdt_metric(df_new, df_te_clean, "target", eval_seed, metric=cfg.metric)
    delta_u = u_after - u_before

    # Dirty validation proxy
    d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=eval_seed)
    u_dval_before = _eval_gbdt_metric(d_sub_tr, d_sub_va, "target", eval_seed, metric=cfg.metric)
    res_sub = apply_operation(d_sub_tr, op_name, params=op_params, ground_truth=df_tr_clean if op_name == "O8_human_verify_k" else None)
    u_dval_after = _eval_gbdt_metric(res_sub.df_new, d_sub_va, "target", eval_seed, metric=cfg.metric)
    delta_u_dirty_val = u_dval_after - u_dval_before

    if actual_err != "duplicate_rows" and not clog.has_row_deletions:
        fh = compute_cell_fix_harm(df_tr_clean, df_dirty, df_new, clog)
    else:
        fh = {"defined": False, "n_fix": None, "n_harm": None, "cell_labels": {}}

    tensors = _table_pair_to_tensors(
        df_dirty, df_new, clog, fh["cell_labels"], "target", cfg.max_tensor_rows, cfg.max_tensor_cols
    )
    rec = {
        "sample_id": sample_id,
        "table_id": sample_id,
        "error_type": actual_err,
        "op_name": op_name,
        "n_cells_modified": clog.n_cells_modified,
        "n_rows_deleted": clog.n_rows_deleted,
        "u_before": u_before,
        "u_after": u_after,
        "delta_u": delta_u,
        "delta_u_dirty_val": delta_u_dirty_val,
        "fix_harm_defined": fh["defined"],
        "n_fix": 0 if fh["n_fix"] is None else fh["n_fix"],
        "n_harm": 0 if fh["n_harm"] is None else fh["n_harm"],
    }
    return tensors, rec


def _generate_one_eval_table(args: Tuple[int, Dict[str, Any], int]) -> List[Tuple[Dict[str, np.ndarray], Dict[str, Any]]]:
    """Generate one unseen synthetic dirty table with K candidate operations for per-table Spearman evaluation."""
    table_id, cfg_dict, n_candidates = args
    cfg = PriorConfig(**cfg_dict)
    rng = np.random.default_rng(cfg.seed * 1_000_033 + table_id)

    if cfg.mode == "eval_heldout_only":
        allowed_errors = sorted(HELDOUT_ERRORS)
        cand_pool = [
            ("O5_fd_repair", {}),
            ("O7_label_repair", {"action": "relabel", "conf_threshold": 0.65}),
            ("O7_label_repair", {"action": "relabel", "conf_threshold": 0.80}),
            ("O7_label_repair", {"action": "drop", "conf_threshold": 0.70}),
            ("O8_human_verify_k", {"k": 10}),
            ("O8_human_verify_k", {"k": 25}),
            ("O1_impute", {"strategy": "median"}),
            ("O9_noop", {}),
        ]
    else:
        allowed_errors = list(TRAIN_ERRORS)
        cand_pool = [
            ("O1_impute", {"strategy": "mean"}),
            ("O1_impute", {"strategy": "median"}),
            ("O1_impute", {"strategy": "knn"}),
            ("O1_impute", {"strategy": "model"}),
            ("O2_drop_missing_rows", {}),
            ("O3_outliers", {"method": "iqr", "action": "clip"}),
            ("O3_outliers", {"method": "iqr", "action": "drop"}),
            ("O3_outliers", {"method": "isolation_forest", "action": "drop"}),
            ("O4_deduplicate", {"mode": "exact"}),
            ("O6_format_unit_norm", {"mode": "case", "case_style": "lower"}),
            ("O8_human_verify_k", {"k": 15}),
            ("O9_noop", {}),
        ]

    n_rows = int(rng.integers(cfg.min_rows, cfg.max_rows + 1))
    n_feats = int(rng.integers(cfg.min_cols - 1, cfg.max_cols))
    df_all, meta = _sample_scm_clean_table(rng, n_rows + cfg.clean_test_rows, n_feats)
    df_tr_clean, df_te_clean = train_test_split(
        df_all, test_size=cfg.clean_test_rows, random_state=int(rng.integers(0, 1_000_000)), stratify=df_all["target"]
    )
    df_tr_clean = df_tr_clean.reset_index(drop=True)
    df_te_clean = df_te_clean.reset_index(drop=True)

    # Inject 2 errors per table so multiple candidate ops have meaningful effects
    chosen_errs = list(rng.choice(allowed_errors, size=min(2, len(allowed_errors)), replace=False))
    df_dirty = df_tr_clean.copy(deep=True)
    has_dup = False
    for et in chosen_errs:
        df_dirty, einfo = inject_errors(df_dirty, meta, str(et), rng)
        if einfo["error_type"] == "duplicate_rows":
            has_dup = True

    eval_seed = int(rng.integers(0, 1_000_000))
    u_before = _eval_gbdt_metric(df_dirty, df_te_clean, "target", eval_seed, metric=cfg.metric)
    d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=eval_seed)
    u_dval_before = _eval_gbdt_metric(d_sub_tr, d_sub_va, "target", eval_seed, metric=cfg.metric)

    out_items = []
    target_col = meta["target_col"]
    num_cols = [c for c, t in meta["col_types"].items() if t == "num"]
    cat_cols = [c for c, t in meta["col_types"].items() if t == "cat"]
    feat_cols = [c for c in df_dirty.columns if c != target_col]

    for cid, (op_name, base_p) in enumerate(cand_pool[:n_candidates]):
        params = dict(base_p)
        params.setdefault("target_col", target_col)
        if op_name in ("O1_impute", "O2_drop_missing_rows", "O4_deduplicate"):
            params.setdefault("columns", feat_cols)
        elif op_name == "O3_outliers":
            params.setdefault("columns", num_cols)
            params.setdefault("seed", eval_seed)
        elif op_name == "O5_fd_repair":
            if meta.get("fd_pair"):
                params["lhs_cols"], params["rhs_col"] = [meta["fd_pair"][0]], meta["fd_pair"][1]
        elif op_name == "O6_format_unit_norm":
            params.setdefault("columns", cat_cols if cat_cols else feat_cols[:1])
        elif op_name in ("O7_label_repair", "O8_human_verify_k"):
            params.setdefault("seed", eval_seed)

        gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
        res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
        df_new, clog = res.df_new, res.change_log

        u_after = _eval_gbdt_metric(df_new, df_te_clean, "target", eval_seed, metric=cfg.metric)
        delta_u = u_after - u_before

        res_sub = apply_operation(d_sub_tr, op_name, params=params, ground_truth=df_tr_clean if op_name == "O8_human_verify_k" else None)
        u_dval_after = _eval_gbdt_metric(res_sub.df_new, d_sub_va, "target", eval_seed, metric=cfg.metric)
        delta_u_dirty_val = u_dval_after - u_dval_before

        if not has_dup and not clog.has_row_deletions:
            fh = compute_cell_fix_harm(df_tr_clean, df_dirty, df_new, clog)
        else:
            fh = {"defined": False, "n_fix": None, "n_harm": None, "cell_labels": {}}

        tensors = _table_pair_to_tensors(
            df_dirty, df_new, clog, fh["cell_labels"], "target", cfg.max_tensor_rows, cfg.max_tensor_cols
        )
        rec = {
            "sample_id": table_id * 100 + cid,
            "table_id": table_id,
            "error_type": "+".join(chosen_errs),
            "op_name": op_name,
            "n_cells_modified": clog.n_cells_modified,
            "n_rows_deleted": clog.n_rows_deleted,
            "u_before": u_before,
            "u_after": u_after,
            "delta_u": delta_u,
            "delta_u_dirty_val": delta_u_dirty_val,
            "fix_harm_defined": fh["defined"],
            "n_fix": 0 if fh["n_fix"] is None else fh["n_fix"],
            "n_harm": 0 if fh["n_harm"] is None else fh["n_harm"],
        }
        out_items.append((tensors, rec))
    return out_items


def _pack_results(items: List[Tuple[Dict[str, np.ndarray], Dict[str, Any]]], cfg: PriorConfig):
    records = [r for _, r in items]
    keys = ["pair_feats", "before_feats", "after_feats", "valid_mask", "after_valid", "cell_fix_tgt", "cell_fix_mask"]
    arrays = {k: np.stack([t[k] for t, _ in items], axis=0) for k in keys}
    arrays["table_id"] = np.array([r["table_id"] for r in records], dtype=np.int32)
    arrays["u_before"] = np.array([r["u_before"] for r in records], dtype=np.float32)
    arrays["u_after"] = np.array([r["u_after"] for r in records], dtype=np.float32)
    arrays["delta_u"] = np.array([r["delta_u"] for r in records], dtype=np.float32)
    arrays["delta_u_dirty_val"] = np.array([r["delta_u_dirty_val"] for r in records], dtype=np.float32)
    arrays["fix_harm_defined"] = np.array([1.0 if r["fix_harm_defined"] else 0.0 for r in records], dtype=np.float32)
    arrays["n_fix"] = np.array([r["n_fix"] for r in records], dtype=np.float32)
    arrays["n_harm"] = np.array([r["n_harm"] for r in records], dtype=np.float32)

    du = arrays["delta_u"]
    stats = {
        "config_hash": cfg.config_hash(),
        "mode": cfg.mode,
        "metric": cfg.metric,
        "n_samples": len(records),
        "frac_harmful_delta_u_lt_0": float(np.mean(du < -1e-6)),
        "frac_neutral_delta_u_eq_0": float(np.mean(np.abs(du) <= 1e-6)),
        "frac_helpful_delta_u_gt_0": float(np.mean(du > 1e-6)),
        "delta_u_mean": float(np.mean(du)),
        "delta_u_std": float(np.std(du)),
        "delta_u_p10": float(np.quantile(du, 0.10)),
        "delta_u_p50": float(np.quantile(du, 0.50)),
        "delta_u_p90": float(np.quantile(du, 0.90)),
        "ops_counts": pd.Series([r["op_name"] for r in records]).value_counts().to_dict(),
        "error_counts": pd.Series([r["error_type"] for r in records]).value_counts().to_dict(),
        "heldout_leak_detected": bool(
            cfg.mode == "train_holdout"
            and (
                any(r["op_name"] in HELDOUT_OPS for r in records)
                or any(r["error_type"] in HELDOUT_ERRORS for r in records)
            )
        ),
    }
    return arrays, records, stats


def generate_synthetic_prior_dataset(cfg: PriorConfig, n_workers: int = 16):
    cfg_dict = asdict(cfg)
    tasks = [(i, cfg_dict) for i in range(cfg.n_samples)]
    if n_workers > 1 and cfg.n_samples >= 20:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            items = list(ex.map(_generate_one_sample, tasks, chunksize=max(1, cfg.n_samples // (n_workers * 4))))
    else:
        items = [_generate_one_sample(t) for t in tasks]
    return _pack_results(items, cfg)


def generate_grouped_eval_dataset(cfg: PriorConfig, n_tables: int = 40, n_candidates: int = 12, n_workers: int = 16):
    cfg_dict = asdict(cfg)
    tasks = [(tid, cfg_dict, n_candidates) for tid in range(n_tables)]
    if n_workers > 1 and n_tables >= 4:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            nested = list(ex.map(_generate_one_eval_table, tasks))
    else:
        nested = [_generate_one_eval_table(t) for t in tasks]
    items = [it for sub in nested for it in sub]
    return _pack_results(items, cfg)
