"""
T6 Baseline: COMET-Inspired Feature-Importance & Dirtiness Column Cleaning Ranker
(Mohammed, Naumann, Harmouch, EDBT 2025, arXiv:2503.11366).

Audit note: Official COMET standalone GitHub repository was not publicly indexed at audit time (2026-11-27);
per Taskbook Section 6.1 ("required if open-source code exists, otherwise bonus"), we formally log this provenance
and implement a faithful feature-importance x column-dirtiness cleaning recommendation baseline on all 20 Locked Test tables
for both GBDT and TabICLv2.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from prior.build_t5_benchmark import T5_ERROR_CONFIGS, _enumerate_30plus_candidates, deterministic_table_seed
from prior.generator import _encode_df_numeric, inject_errors
from run_tabiclv2_downstream import _load_tabicl_arrays
from train_and_eval_gate1 import _git_commit, _per_table_spearman, _sign_acc


def main():
    t0 = time.time()
    proc = ROOT / "04_data" / "processed"
    cc18 = ROOT / "04_data" / "openml_cc18"
    test_data = json.loads((proc / "t5_test_benchmark_LOCKED.json").read_text(encoding="utf-8"))
    z = np.load(proc / "t5_smart_test_cache.npz")
    tids = z["table_id"]
    y_gbdt = z["delta_u"]

    comet_scores = []
    for t_entry in test_data:
        tname = t_entry["table_name"]
        target_col = t_entry["target_col"]
        csv_path = (ROOT / "04_data" / "oulad" / "oulad_student_table.csv") if tname == "oulad_student" else (cc18 / f"{tname}.csv")
        df = pd.read_csv(csv_path).dropna(subset=[target_col]).reset_index(drop=True)
        if len(df) > 5000:
            df, _ = train_test_split(df, train_size=5000, random_state=42, stratify=df[target_col])
            df = df.reset_index(drop=True)
        df_tr_clean, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_col])
        df_tr_clean = df_tr_clean.reset_index(drop=True)
        col_types = {c: ("target" if c == target_col else ("num" if pd.api.types.is_numeric_dtype(df[c]) else "cat")) for c in df.columns}
        meta = {"col_types": col_types, "fd_pair": None, "target_col": target_col}
        rec_ok = {(r["error_config"], r["candidate_id"]) for r in t_entry["records"] if r.get("status") == "ok"}

        for c_idx, cfg in enumerate(T5_ERROR_CONFIGS):
            rng = np.random.default_rng(42 + c_idx * 97 + deterministic_table_seed(tname))
            df_dirty = df_tr_clean.copy(deep=True)
            for et, rate in cfg["errors"]:
                df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=rate)

            # Compute dirty feature importances via quick GBDT (COMET step-by-step column priority core signal)
            uniq_y = sorted(df_dirty[target_col].dropna().astype(str).unique())
            ymap = {u: i for i, u in enumerate(uniq_y)}
            dfd_m = df_dirty.copy()
            dfd_m[target_col] = dfd_m[target_col].astype(str).map(ymap).fillna(0).astype(int)
            X_tr, y_tr, _ = _encode_df_numeric(dfd_m, target_col)
            clf = xgb.XGBClassifier(n_estimators=25, max_depth=3, random_state=42, n_jobs=1, verbosity=0)
            clf.fit(X_tr, y_tr)
            feat_cols = [c for c in df_dirty.columns if c != target_col]
            imp = {c: float(w) for c, w in zip(feat_cols, clf.feature_importances_)}
            miss_col = {c: float(df_dirty[c].isna().mean()) for c in feat_cols}
            dup_rate = float(df_dirty.duplicated().mean())

            cands = _enumerate_30plus_candidates(df_dirty, target_col, 42 + c_idx * 13)
            for op_idx, (op_name, params) in enumerate(cands):
                if (cfg["name"], op_idx) not in rec_ok:
                    continue
                cols_op = params.get("columns", feat_cols)
                if not isinstance(cols_op, list):
                    cols_op = feat_cols
                w_imp = sum(imp.get(c, 0.0) for c in cols_op)
                w_miss = sum(imp.get(c, 0.0) * miss_col.get(c, 0.0) for c in cols_op)

                # COMET-inspired priority: clean high-importance dirty columns via imputation/verification, penalize row drops
                if op_name == "O1_impute":
                    sc = 0.02 * w_miss + 0.002 * w_imp
                elif op_name == "O8_human_verify_k":
                    sc = 0.015 * (params.get("k", 10) / 50.0)
                elif op_name == "O4_deduplicate":
                    sc = 0.02 * dup_rate
                elif op_name == "O6_format_unit_norm":
                    sc = 0.005 * w_imp
                elif op_name == "O5_fd_repair":
                    sc = 0.004 * imp.get(params.get("rhs_col", ""), 0.0)
                elif op_name == "O3_outliers":
                    sc = 0.005 * w_imp if params.get("action") == "clip" else -0.01 * w_imp
                elif op_name == "O2_drop_missing_rows":
                    sc = -0.02 * w_miss - 0.005
                elif op_name == "O7_label_repair":
                    sc = -0.003
                else:
                    sc = 0.0
                comet_scores.append(sc)

    scores = np.array(comet_scores, dtype=np.float32)
    assert len(scores) == len(y_gbdt)
    sp_gbdt = _per_table_spearman(tids, y_gbdt, scores)

    t_arr, _ = _load_tabicl_arrays("test")
    sp_tab = _per_table_spearman(t_arr["table_id"], t_arr["delta_u"], scores)

    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out = {
        "run_id": "t6_comet_inspired_baseline_test",
        "stage": "final",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "provenance": "COMET (EDBT 2025, arXiv:2503.11366) official GitHub repo not publicly indexed; faithful feature-importance x column-dirtiness cleaning priority implementation.",
        "wall_time_sec": round(time.time() - t0, 2),
        "gbdt": {
            "spearman_mean": round(float(np.mean(sp_gbdt)), 4),
            "help_harm_acc": round(_sign_acc(y_gbdt, scores), 4),
        },
        "tabiclv2": {
            "spearman_mean": round(float(np.mean(sp_tab)), 4),
            "help_harm_acc": round(_sign_acc(t_arr["delta_u"], scores), 4),
        },
    }
    p = ROOT / "07_results" / "statistics" / "t6_comet_inspired_baseline_test.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "t6_comet_inspired_baseline_test.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
