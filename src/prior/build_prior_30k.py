"""
Build T3 Stage-B 30,000-sample Synthetic Prior Dataset (24 CPU cores, deterministic, zero holdout leak).
Reuses existing eval_indist_40x12.npz and eval_heldout_30x8.npz for strict apples-to-apples A vs B comparison.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))

from prior.generator import PriorConfig, generate_synthetic_prior_dataset


def main():
    out_dir = ROOT / "04_data" / "synthetic"
    out_path = out_dir / "prior_30k_train_holdout.npz"
    stats_path = out_dir / "prior_30k_stats.json"
    if out_path.exists() and stats_path.exists():
        print(f"[T3-30k] Already exists at {out_path}, skipping regeneration.", flush=True)
        return

    t0 = time.time()
    cfg = PriorConfig(
        n_samples=30000,
        seed=2026,
        mode="train_holdout",
        matched_op_prob=0.75,
        metric="roc_auc",
    )
    print(f"[T3-30k] Generating 30,000 train_holdout samples (hash={cfg.config_hash()}) with 24 workers...", flush=True)
    arr, _, stats = generate_synthetic_prior_dataset(cfg, n_workers=24)
    assert not stats["heldout_leak_detected"], "Holdout leak detected in 30k train_holdout!"
    np.savez_compressed(out_path, **arr)
    stats["wall_time_sec"] = round(time.time() - t0, 2)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T3-30k] DONE in {stats['wall_time_sec']}s: harmful={stats['frac_harmful_delta_u_lt_0']:.3f}, neutral={stats['frac_neutral_delta_u_eq_0']:.3f}, helpful={stats['frac_helpful_delta_u_gt_0']:.3f}", flush=True)


if __name__ == "__main__":
    main()
