"""
Build T3 Stage-1 Synthetic Prior Dataset (10,000 train_holdout + grouped in-dist & held-out O5/O7 test sets).
Verifies determinism, holdout isolation, and healthy delta_u distribution.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))

from prior.generator import PriorConfig, generate_grouped_eval_dataset, generate_synthetic_prior_dataset


def main():
    t0 = time.time()
    out_dir = ROOT / "04_data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Determinism check (same config hash across 1 worker vs 4 workers)
    det_cfg = PriorConfig(n_samples=24, seed=999, mode="train_holdout")
    a1, _, s1 = generate_synthetic_prior_dataset(det_cfg, n_workers=1)
    a2, _, s2 = generate_synthetic_prior_dataset(det_cfg, n_workers=4)
    det_ok = bool(np.allclose(a1["delta_u"], a2["delta_u"]) and s1["config_hash"] == s2["config_hash"])
    assert det_ok, "Determinism check FAILED!"

    # 2. 10,000 train_holdout samples (24 CPU workers)
    tr_cfg = PriorConfig(n_samples=10000, seed=42, mode="train_holdout", matched_op_prob=0.75, metric="roc_auc")
    print(f"[T3] Generating 10,000 train_holdout samples (hash={tr_cfg.config_hash()}) with 24 workers...", flush=True)
    tr_arr, _, tr_stats = generate_synthetic_prior_dataset(tr_cfg, n_workers=24)
    assert not tr_stats["heldout_leak_detected"], "Holdout leak detected in 10k train_holdout!"
    np.savez_compressed(out_dir / "prior_10k_train_holdout.npz", **tr_arr)

    # 3. Grouped In-Distribution Synthetic Test (40 unseen tables x 12 ops = 480)
    id_cfg = PriorConfig(n_samples=480, seed=4201, mode="train_holdout", metric="roc_auc")
    print(f"[T3] Generating 40x12 in-dist grouped test tables (hash={id_cfg.config_hash()})...", flush=True)
    id_arr, id_recs, id_stats = generate_grouped_eval_dataset(id_cfg, n_tables=40, n_candidates=12, n_workers=20)
    np.savez_compressed(out_dir / "eval_indist_40x12.npz", **id_arr)

    # 4. Grouped Held-Out O5/O7 Test (30 unseen tables x 8 ops = 240)
    ho_cfg = PriorConfig(n_samples=240, seed=4202, mode="eval_heldout_only", metric="roc_auc")
    print(f"[T3] Generating 30x8 held-out O5/O7 grouped test tables (hash={ho_cfg.config_hash()})...", flush=True)
    ho_arr, ho_recs, ho_stats = generate_grouped_eval_dataset(ho_cfg, n_tables=30, n_candidates=8, n_workers=20)
    np.savez_compressed(out_dir / "eval_heldout_30x8.npz", **ho_arr)

    report = {
        "determinism_ok": det_ok,
        "wall_time_sec": round(time.time() - t0, 2),
        "train_holdout_10k": tr_stats,
        "eval_indist_40x12": id_stats,
        "eval_heldout_30x8": ho_stats,
    }
    (out_dir / "prior_10k_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "eval_indist_records.json").write_text(json.dumps(id_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "eval_heldout_records.json").write_text(json.dumps(ho_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
