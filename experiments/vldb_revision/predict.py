from pathlib import Path
import argparse
import sys

import numpy as np
import torch

root = Path.cwd()
sys.path.insert(0, str(root / "experiments" / "real_world"))
from run_vldb_unified_eval import (
    GLOBAL_STAT_DIM, CrossCandidateWorldModelV4, _load_real_bundle, _subset_bundle,
    _run_source_table_5fold, _compute_local_scale, LocallyScaledCQR,
    select_abstention_threshold,
)
parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int)
parser.add_argument("--learner", default="both", choices=("both", "gbdt", "tabiclv2"))
args = parser.parse_args()
seed = args.seed
device = torch.device("cuda")
torch.set_num_threads(1)
ckpt = torch.load(root / "checkpoints/wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
prior = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2,
                                  d_model=384, n_heads=8, n_layers=6, dropout=0.1)
prior.load_state_dict(ckpt["model"])
dest = root / "results/statistics/v38_revision"
for learner, lid in [("gbdt", 0), ("tabiclv2", 1)]:
    if args.learner not in ("both", learner):
        continue
    val, vr = _load_real_bundle("val", learner)
    test, tr = _load_real_bundle("test", learner)
    for pool in ("o8free", "full"):
        vm = np.array([pool == "full" or not r["op_name"].startswith("O8") for r in vr])
        tm = np.array([pool == "full" or not r["op_name"].startswith("O8") for r in tr])
        va = _subset_bundle(val, vm)
        te = _subset_bundle(test, tm)
        y, m, low, hi, tid, tm_pred, tlow, thi = _run_source_table_5fold(
            prior, va, te, float(ckpt["du_scale"]), device, seed, lid)
        sc = _compute_local_scale(tid, m, low, hi)
        cqr = LocallyScaledCQR(alpha=0.10)
        cqr.fit(y, low, hi, sc)
        oof_qlo, _ = cqr.predict_interval(low, hi, sc)
        lo, _ = cqr.predict_interval(tlow, thi, _compute_local_scale(te["table_id"], tm_pred, tlow, thi))
        tau = float(select_abstention_threshold(y, oof_qlo, m, min_coverage=0.70))
        raw_tau = float(select_abstention_threshold(y, low, m, min_coverage=0.70))
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"pred_{learner}_{pool}_{seed}.npz"
        with target.with_suffix(".tmp").open("wb") as outf:
            np.savez_compressed(outf, med=tm_pred, lo=lo, cutoff=tau, raw_lo=tlow, raw_cutoff=raw_tau,
                                y=te["delta_u"], proxy=te["delta_u_dirty_val"], tid=te["table_id"],
                                source=te["raw_table_idx"], orig=np.flatnonzero(tm))
        target.with_suffix(".tmp").replace(target)
        print(f"complete {learner} {pool} {seed} {len(tm_pred)}", flush=True)
