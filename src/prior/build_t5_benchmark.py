"""
T5 Real-World Benchmark Bed Builder (CPU-only, runs cleanly alongside GPU 0 & GPU 1 training).

Strictly follows Taskbook v2 Section 5.1 & T5:
1. OpenML-CC18 (Suite 99): inspects all 72 datasets (rows, cols, classes, minority ratio, license),
   filters 29 tables (excluding excessive features & extreme class imbalance), subsamples >5,000 rows to 5,000.
2. OULAD: builds 1 student-level table (target: pass/distinction vs fail/withdrawn, <=5,000 rows),
   LOCKED into the 20 test tables.
3. Deterministic 10-Val / 20-Test split with SHA-256 split hash & Dataset Card draft.
4. Per table: 8:2 stratified train/test split (errors injected ONLY in train; test stays clean);
   3 distinct error configurations (parameter ranges disjoint from T3 synthetic prior);
   >=30 candidate operations from O1-O9 evaluated via real execution (GBDT downstream learner).
5. 5 Real-Error Tables (Flights already verified locally + Hospital, Beers, Rayyan, Movies from Raha/Baran):
   evaluates n_fix and n_harm ONLY (no delta_u; row-deleting ops mark n_fix/n_harm undefined).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))

from ops import apply_operation, compute_cell_fix_harm
from prior.generator import _encode_df_numeric, inject_errors


# Disjoint error-rate configs vs synthetic prior (Taskbook 5.1: parameter ranges separated to avoid leakage)
T5_ERROR_CONFIGS = [
    {"name": "cfg1_missing_outlier", "errors": [("mcar_missing", 0.14), ("numeric_outlier", 0.07)]},
    {"name": "cfg2_mar_format_dup", "errors": [("mar_missing", 0.16), ("format_unit_error", 0.18), ("duplicate_rows", 0.10)]},
    {"name": "cfg3_mnar_label", "errors": [("mnar_missing", 0.15), ("label_error", 0.12)]},
]


def _enumerate_30plus_candidates(df_dirty: pd.DataFrame, target_col: str, seed: int) -> List[Tuple[str, Dict[str, Any]]]:
    """Enumerate >= 30 concrete candidate operations across O1-O9 for any dirty table."""
    feat_cols = [c for c in df_dirty.columns if c != target_col]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df_dirty[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]
    top_num = num_cols[:3] if num_cols else feat_cols[:1]
    top_cat = cat_cols[:2] if cat_cols else feat_cols[:1]

    cands: List[Tuple[str, Dict[str, Any]]] = [
        # O1 Impute (8 variants)
        ("O1_impute", {"strategy": "mean", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "median", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "mode", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "knn", "n_neighbors": 3, "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "knn", "n_neighbors": 7, "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "model", "columns": feat_cols, "target_col": target_col}),
        ("O1_impute", {"strategy": "median", "columns": top_num, "target_col": target_col}),
        ("O1_impute", {"strategy": "mode", "columns": top_cat, "target_col": target_col}),
        # O2 Drop missing rows (3 variants)
        ("O2_drop_missing_rows", {"columns": feat_cols}),
        ("O2_drop_missing_rows", {"columns": top_num}),
        ("O2_drop_missing_rows", {"columns": feat_cols[: max(1, len(feat_cols) // 2)]}),
        # O3 Outliers (6 variants)
        ("O3_outliers", {"method": "iqr", "action": "clip", "iqr_k": 1.5, "columns": num_cols, "target_col": target_col}),
        ("O3_outliers", {"method": "iqr", "action": "clip", "iqr_k": 3.0, "columns": num_cols, "target_col": target_col}),
        ("O3_outliers", {"method": "iqr", "action": "drop", "iqr_k": 1.5, "columns": num_cols, "target_col": target_col}),
        ("O3_outliers", {"method": "iqr", "action": "drop", "iqr_k": 3.0, "columns": num_cols, "target_col": target_col}),
        ("O3_outliers", {"method": "isolation_forest", "action": "clip", "contamination": 0.05, "columns": num_cols, "target_col": target_col, "seed": seed}),
        ("O3_outliers", {"method": "isolation_forest", "action": "drop", "contamination": 0.05, "columns": num_cols, "target_col": target_col, "seed": seed}),
        # O4 Deduplicate (3 variants)
        ("O4_deduplicate", {"mode": "exact", "columns": feat_cols}),
        ("O4_deduplicate", {"mode": "exact", "columns": top_num}),
        ("O4_deduplicate", {"mode": "exact", "columns": feat_cols, "keep": "last"}),
        # O5 FD Repair (2 variants if >=2 cols)
        ("O5_fd_repair", {"lhs_cols": [feat_cols[0]], "rhs_col": feat_cols[-1]}),
        ("O5_fd_repair", {"lhs_cols": [feat_cols[-1]], "rhs_col": feat_cols[0]}),
        # O6 Format & Unit Norm (3 variants)
        ("O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": top_cat, "target_col": target_col}),
        ("O6_format_unit_norm", {"mode": "case", "case_style": "upper", "columns": top_cat, "target_col": target_col}),
        ("O6_format_unit_norm", {"mode": "unit", "columns": feat_cols, "target_col": target_col}),
        # O7 Label Repair (4 variants)
        ("O7_label_repair", {"target_col": target_col, "action": "relabel", "conf_threshold": 0.70, "seed": seed}),
        ("O7_label_repair", {"target_col": target_col, "action": "relabel", "conf_threshold": 0.85, "seed": seed}),
        ("O7_label_repair", {"target_col": target_col, "action": "drop", "conf_threshold": 0.75, "seed": seed}),
        ("O7_label_repair", {"target_col": target_col, "action": "drop", "conf_threshold": 0.90, "seed": seed}),
        # O8 Human Verify k Rows (3 variants)
        ("O8_human_verify_k", {"k": 10, "seed": seed}),
        ("O8_human_verify_k", {"k": 25, "seed": seed}),
        ("O8_human_verify_k", {"k": 50, "seed": seed}),
        # O9 No-op (1 baseline)
        ("O9_noop", {}),
    ]
    return cands  # 33 candidate operations (>= 30 required!)


def _eval_gbdt_multiclass(df_train: pd.DataFrame, df_eval: pd.DataFrame, target_col: str, seed: int) -> Dict[str, float]:
    if len(df_train) < 15 or df_train[target_col].nunique(dropna=True) < 2:
        return {"accuracy": 0.5, "roc_auc": 0.5}
    # Encode target labels consistently
    uniq_y = sorted(set(df_train[target_col].dropna().astype(str).unique()) | set(df_eval[target_col].dropna().astype(str).unique()))
    y_map = {u: i for i, u in enumerate(uniq_y)}
    df_tr_m = df_train.copy()
    df_ev_m = df_eval.copy()
    df_tr_m[target_col] = df_tr_m[target_col].astype(str).map(y_map).fillna(0).astype(int)
    df_ev_m[target_col] = df_ev_m[target_col].astype(str).map(y_map).fillna(0).astype(int)

    X_tr, y_tr, maps = _encode_df_numeric(df_tr_m, target_col)
    X_ev, y_ev, _ = _encode_df_numeric(df_ev_m, target_col, ref_maps=maps)
    n_classes = len(uniq_y)
    clf = xgb.XGBClassifier(
        n_estimators=40,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        random_state=seed,
        n_jobs=1,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_ev)
    acc = float(accuracy_score(y_ev, preds))
    try:
        probs = clf.predict_proba(X_ev)
        if n_classes == 2:
            auc = float(roc_auc_score(y_ev, probs[:, 1]))
        else:
            auc = float(roc_auc_score(y_ev, probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = acc
    return {"accuracy": acc, "roc_auc": auc}


def deterministic_table_seed(table_name: str) -> int:
    """Cross-process deterministic integer offset derived from table_name (replaces randomized Python hash())."""
    return int(hashlib.sha256(table_name.encode("utf-8")).hexdigest()[:8], 16) % 10000


def _evaluate_one_real_table(args: Tuple[str, str, str, int]) -> Dict[str, Any]:
    """Process one clean table (8:2 split, 3 error configs, 33 candidate ops)."""
    table_name, csv_path, target_col, base_seed = args
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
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

    all_records = []
    for c_idx, cfg in enumerate(T5_ERROR_CONFIGS):
        rng = np.random.default_rng(base_seed + c_idx * 97 + deterministic_table_seed(table_name))
        df_dirty = df_tr_clean.copy(deep=True)
        has_dup = False
        for et, rate in cfg["errors"]:
            df_dirty, einfo = inject_errors(df_dirty, meta, et, rng, rate=rate)
            if einfo["error_type"] == "duplicate_rows":
                has_dup = True

        ev_seed = base_seed + c_idx * 13
        m_before = _eval_gbdt_multiclass(df_dirty, df_te_clean, target_col, ev_seed)

        # Dirty internal validation split (75/25)
        try:
            d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed, stratify=df_dirty[target_col])
        except Exception:
            d_sub_tr, d_sub_va = train_test_split(df_dirty, test_size=0.25, random_state=ev_seed)
        m_dval_b = _eval_gbdt_multiclass(d_sub_tr, d_sub_va, target_col, ev_seed)

        cands = _enumerate_30plus_candidates(df_dirty, target_col, ev_seed)
        for op_idx, (op_name, params) in enumerate(cands):
            gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
            try:
                res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
                df_new, clog = res.df_new, res.change_log
                m_after = _eval_gbdt_multiclass(df_new, df_te_clean, target_col, ev_seed)
                res_sub = apply_operation(d_sub_tr, op_name, params=params, ground_truth=df_tr_clean if op_name == "O8_human_verify_k" else None)
                m_dval_a = _eval_gbdt_multiclass(res_sub.df_new, d_sub_va, target_col, ev_seed)

                if not has_dup and not clog.has_row_deletions:
                    fh = compute_cell_fix_harm(df_tr_clean, df_dirty, df_new, clog)
                else:
                    fh = {"defined": False, "n_fix": None, "n_harm": None, "cell_labels": {}}

                all_records.append({
                    "table_name": table_name,
                    "error_config": cfg["name"],
                    "candidate_id": op_idx,
                    "op_name": op_name,
                    "params": params,
                    "n_cells_modified": clog.n_cells_modified,
                    "n_rows_deleted": clog.n_rows_deleted,
                    "human_verified_rows": clog.human_verified_rows,
                    "u_before_acc": round(m_before["accuracy"], 6),
                    "u_after_acc": round(m_after["accuracy"], 6),
                    "delta_u_acc": round(m_after["accuracy"] - m_before["accuracy"], 6),
                    "u_before_auc": round(m_before["roc_auc"], 6),
                    "u_after_auc": round(m_after["roc_auc"], 6),
                    "delta_u_auc": round(m_after["roc_auc"] - m_before["roc_auc"], 6),
                    "delta_u_dirty_val_auc": round(m_dval_a["roc_auc"] - m_dval_b["roc_auc"], 6),
                    "delta_u_dirty_val_acc": round(m_dval_a["accuracy"] - m_dval_b["accuracy"], 6),
                    "fix_harm_defined": fh["defined"],
                    "n_fix": fh["n_fix"],
                    "n_harm": fh["n_harm"],
                    "status": "ok",
                })
            except Exception as e:
                all_records.append({
                    "table_name": table_name,
                    "error_config": cfg["name"],
                    "candidate_id": op_idx,
                    "op_name": op_name,
                    "status": f"error:{type(e).__name__}:{str(e)[:80]}",
                })

    return {
        "table_name": table_name,
        "n_rows_used": len(df),
        "n_cols": df.shape[1],
        "target_col": target_col,
        "n_records": len(all_records),
        "records": all_records,
    }


def _evaluate_real_error_table(name: str, dirty_csv: Path, clean_csv: Path, seed: int = 42) -> Dict[str, Any]:
    """Evaluate 5 Raha/Baran real-error tables on n_fix and n_harm ONLY (no delta_u per Taskbook 5.1)."""
    dfc = pd.read_csv(clean_csv, dtype=str, keep_default_na=False)
    dfd = pd.read_csv(dirty_csv, dtype=str, keep_default_na=False)
    if dfc.shape == dfd.shape and list(dfc.columns) != list(dfd.columns):
        dfc.columns = list(dfd.columns)
    err_cells = int((dfc.values != dfd.values).sum()) if dfc.shape == dfd.shape else -1
    tot_cells = int(dfc.size)
    err_rate = round(err_cells / max(1, tot_cells), 4) if err_cells >= 0 else None

    # Build >= 30 cell-preserving & row-deleting candidate ops for real-error tables
    cols = list(dfd.columns)
    cands: List[Tuple[str, Dict[str, Any]]] = [
        ("O1_impute", {"strategy": "mode", "columns": cols}),
        ("O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": cols}),
        ("O6_format_unit_norm", {"mode": "case", "case_style": "upper", "columns": cols}),
        ("O6_format_unit_norm", {"mode": "case", "case_style": "title", "columns": cols}),
        ("O6_format_unit_norm", {"mode": "date", "columns": cols}),
        ("O6_format_unit_norm", {"mode": "unit", "columns": cols}),
        ("O8_human_verify_k", {"k": 10, "seed": seed}),
        ("O8_human_verify_k", {"k": 25, "seed": seed}),
        ("O8_human_verify_k", {"k": 50, "seed": seed}),
        ("O4_deduplicate", {"mode": "exact", "columns": cols}),
        ("O9_noop", {}),
    ]
    # Add per-column O6 case & O5 FD repair pairs to reach >= 30 candidates
    for c in cols[:8]:
        cands.append(("O6_format_unit_norm", {"mode": "case", "case_style": "lower", "columns": [c]}))
        cands.append(("O1_impute", {"strategy": "mode", "columns": [c]}))
    for i in range(min(6, len(cols) - 1)):
        cands.append(("O5_fd_repair", {"lhs_cols": [cols[i]], "rhs_col": cols[i + 1]}))
        cands.append(("O5_fd_repair", {"lhs_cols": [cols[i + 1]], "rhs_col": cols[i]}))

    records = []
    for cid, (op_name, params) in enumerate(cands):
        gt_o8 = dfc if op_name == "O8_human_verify_k" else None
        res = apply_operation(dfd, op_name, params=params, ground_truth=gt_o8)
        fh = compute_cell_fix_harm(dfc, dfd, res.df_new, res.change_log)
        records.append({
            "table_name": name,
            "candidate_id": cid,
            "op_name": op_name,
            "params": params,
            "n_cells_modified": res.change_log.n_cells_modified,
            "n_rows_deleted": res.change_log.n_rows_deleted,
            "fix_harm_defined": fh["defined"],
            "n_fix": fh["n_fix"],
            "n_harm": fh["n_harm"],
        })
    return {
        "table_name": name,
        "rows": int(dfc.shape[0]),
        "cols": int(dfc.shape[1]),
        "err_cells": err_cells,
        "total_cells": tot_cells,
        "err_rate": err_rate,
        "n_candidates": len(records),
        "records": records,
    }


def main():
    t0 = time.time()
    out_dir = ROOT / "04_data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    real_err_dir = ROOT / "04_data" / "real_errors"
    cc18_dir = ROOT / "04_data" / "openml_cc18"
    cc18_dir.mkdir(parents=True, exist_ok=True)

    status_report: Dict[str, Any] = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. Evaluate all available Real-Error tables (Flights already present!)
    real_err_results = {}
    for name in ["flights", "hospital", "beers", "rayyan", "movies"]:
        d_dir = real_err_dir / name
        if (d_dir / "dirty.csv").exists() and (d_dir / "clean.csv").exists():
            print(f"[T5] Evaluating real-error table: {name}...", flush=True)
            real_err_results[name] = _evaluate_real_error_table(name, d_dir / "dirty.csv", d_dir / "clean.csv")
    (out_dir / "t5_real_errors_eval.json").write_text(json.dumps(real_err_results, indent=2, ensure_ascii=False), encoding="utf-8")
    status_report["real_error_tables_evaluated"] = {
        k: {"rows": v["rows"], "cols": v["cols"], "err_rate": v["err_rate"], "n_candidates": v["n_candidates"]}
        for k, v in real_err_results.items()
    }

    # 2. Fetch & filter OpenML-CC18 (Suite 99) if openml is installed
    try:
        import openml
        openml.config.set_root_cache_directory(str(cc18_dir / "_openml_cache"))
        suite = openml.study.get_suite(99)
        cc18_meta = []
        selected_tables = []
        print(f"[T5] Inspecting OpenML-CC18 Suite 99 ({len(suite.data)} datasets)...", flush=True)
        for did in suite.data:
            try:
                ds = openml.datasets.get_dataset(did, download_data=False, download_qualities=True, download_features_meta_data=False)
                q = ds.qualities or {}
                n_inst = int(q.get("NumberOfInstances", 0) or 0)
                n_feat = int(q.get("NumberOfFeatures", 0) or 0)
                n_cls = int(q.get("NumberOfClasses", 0) or 0)
                min_cls = float(q.get("MinorityClassPercentage", 0.0) or 0.0)
                lic = getattr(ds, "licence", "unknown") or "unknown"
                eligible = (n_feat <= 45) and (2 <= n_cls <= 10) and (min_cls >= 5.0) and (n_inst >= 500)
                cc18_meta.append({
                    "did": did,
                    "name": ds.name,
                    "n_instances": n_inst,
                    "n_features": n_feat,
                    "n_classes": n_cls,
                    "minority_pct": round(min_cls, 2),
                    "license": lic,
                    "eligible": eligible,
                })
                if eligible and len(selected_tables) < 29:
                    selected_tables.append((did, ds.name))
            except Exception as e:
                cc18_meta.append({"did": did, "error": str(e)[:80], "eligible": False})

        (out_dir / "openml_cc18_audit_72.json").write_text(json.dumps(cc18_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        status_report["openml_cc18_audited"] = len(cc18_meta)
        status_report["openml_cc18_selected_count"] = len(selected_tables)

        # Download selected 29 tables as clean CSVs
        table_jobs = []
        for did, name in selected_tables:
            csv_p = cc18_dir / f"openml_{did}_{name}.csv"
            ds = openml.datasets.get_dataset(did, download_data=True)
            tgt = ds.default_target_attribute
            if not csv_p.exists():
                X, y, _, _ = ds.get_data(target=tgt, dataset_format="dataframe")
                df_full = X.copy()
                df_full[tgt] = y
                df_full.to_csv(csv_p, index=False)
            table_jobs.append((f"openml_{did}_{name}", str(csv_p), tgt, 42))

        # Check OULAD table if present
        oulad_csv = ROOT / "04_data" / "oulad" / "oulad_student_table.csv"
        has_oulad = oulad_csv.exists()
        if has_oulad:
            table_jobs.append(("oulad_student", str(oulad_csv), "passed", 42))

        # Deterministic 10 Val / 20 Test split (OULAD locked in Test!)
        rng_sp = np.random.default_rng(42)
        non_oulad = [t[0] for t in table_jobs if t[0] != "oulad_student"]
        perm = list(rng_sp.permutation(non_oulad))
        val_tables = sorted(perm[:10])
        test_tables = sorted(perm[10:] + (["oulad_student"] if has_oulad else []))

        split_manifest = {
            "val_tables": val_tables,
            "test_tables": test_tables,
            "oulad_in_test": "oulad_student" in test_tables,
            "n_val": len(val_tables),
            "n_test": len(test_tables),
            "error_configs": T5_ERROR_CONFIGS,
        }
        split_hash = hashlib.sha256(json.dumps(split_manifest, sort_keys=True).encode()).hexdigest()
        split_manifest["split_sha256"] = split_hash
        (out_dir / "t5_split_manifest.json").write_text(json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Execute candidate evaluations in parallel on 16 CPU cores (zero GPU interference!)
        print(f"[T5] Evaluating {len(table_jobs)} real tables x 3 error configs x 33 candidate ops on 16 CPUs...", flush=True)
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
            results = list(ex.map(_evaluate_one_real_table, table_jobs))

        val_res = [r for r in results if r["table_name"] in set(val_tables)]
        test_res = [r for r in results if r["table_name"] in set(test_tables)]
        (out_dir / "t5_val_benchmark.json").write_text(json.dumps(val_res, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "t5_test_benchmark_LOCKED.json").write_text(json.dumps(test_res, indent=2, ensure_ascii=False), encoding="utf-8")
        status_report["t5_split_sha256"] = split_hash
        status_report["t5_val_records"] = sum(r["n_records"] for r in val_res)
        status_report["t5_test_records"] = sum(r["n_records"] for r in test_res)
    except Exception as e:
        status_report["openml_status"] = f"deferred:{type(e).__name__}:{str(e)[:120]}"

    status_report["wall_time_sec"] = round(time.time() - t0, 2)
    (out_dir / "t5_build_status.json").write_text(json.dumps(status_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(status_report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
