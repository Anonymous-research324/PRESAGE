"""
Stage B4 Scaling & Cross-Candidate Ranking (`wm_v4`):
1. `--build-prior` (32 CPUs): Generates 8,000 diverse wide/realistic synthetic dirty tables x 12 ops = 96,000 grouped samples
   under native XGBoost NaN handling (strictly holding out O5/O7 and fd_violation/label_error), stored cleanly in
   `04_data/synthetic/prior_v4_96k_train.npz` (uncompressed `np.savez` for instant zero-CPU-overhead RAM loading!).
2. `CrossCandidateWorldModelV4`:
   - Same 15M-param 6-layer AxialTabularBlock cell backbone (`d_model=384, n_heads=8, n_layers=6`).
   - 32-dim global diff summary: 16-dim absolute full-table diff stats + 16-dim within-table centered relative diff stats (NO op names!).
   - 2-layer Cross-Candidate Self-Attention over candidate embeddings sharing the same dirty table, enabling direct comparative ranking!
   - Trained with Pinball Loss + Within-Table Pairwise Ranking Loss + ListNet Loss + Sign BCE + Fix/Harm + Cell p_fix.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import (
    GLOBAL_STAT_DIM,
    extract_global_diff_stats,
    within_table_ranking_loss,
)
from ops import apply_operation, compute_cell_fix_harm
from prior.build_t5_benchmark import _eval_gbdt_multiclass
from prior.generator import HELDOUT_ERRORS, HELDOUT_OPS, TRAIN_ERRORS, TRAIN_OPS, _build_op_params, inject_errors
from run_complete_t5_to_t10 import _smart_table_pair_to_tensors
from train_and_eval_gate1 import _per_table_spearman, _set_seed, _sign_acc
from wm.model import QUANTILES, AxialTabularBlock, TableToMetricDiffModel, count_parameters, pinball_loss


def add_within_table_relative_stats(gstats: np.ndarray, table_ids: np.ndarray) -> np.ndarray:
    """Build 32-dim [absolute_16, within_table_centered_16] features (purely unsupervised across candidates of same dirty table)."""
    rel = np.zeros_like(gstats, dtype=np.float32)
    for tid in np.unique(table_ids):
        m = table_ids == tid
        mu = gstats[m].mean(axis=0, keepdims=True)
        sd = gstats[m].std(axis=0, keepdims=True) + 1e-4
        rel[m] = np.clip((gstats[m] - mu) / sd, -5.0, 5.0)
    return np.concatenate([gstats, rel], axis=-1).astype(np.float32)


def _sample_wide_realistic_scm(rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Wider & more realistic tabular SCM: 6-30 features, 2-6 classes, 360-900 rows, mixed normal/skewed/heavy-tail/discrete."""
    n_rows = int(rng.integers(360, 880))
    n_features = int(rng.integers(6, 29))
    n_classes = int(rng.choice([2, 2, 2, 3, 4, 5]))

    data: Dict[str, np.ndarray] = {}
    col_types: Dict[str, str] = {}
    num_vals: List[np.ndarray] = []

    n_cat = max(2, int(n_features * rng.uniform(0.12, 0.38)))
    n_num = n_features - n_cat

    for j in range(n_num):
        col = f"f{j}"
        dist_kind = rng.choice(["normal", "skewed", "heavy_tail", "uniform"])
        if dist_kind == "normal":
            base = rng.normal(0.0, rng.uniform(0.7, 3.0), size=n_rows)
        elif dist_kind == "skewed":
            base = np.exp(rng.normal(0.0, rng.uniform(0.5, 1.2), size=n_rows))
        elif dist_kind == "heavy_tail":
            base = rng.standard_t(df=rng.uniform(2.5, 5.5), size=n_rows)
        else:
            base = rng.uniform(-3.0, 3.0, size=n_rows)
        if num_vals and rng.random() < 0.72:
            k_par = min(len(num_vals), int(rng.integers(1, 4)))
            par_idx = rng.choice(len(num_vals), size=k_par, replace=False)
            for pi in par_idx:
                base = base + rng.uniform(-0.85, 0.85) * (num_vals[pi] / (np.std(num_vals[pi]) + 1e-6))
        data[col] = base.astype(float)
        col_types[col] = "num"
        num_vals.append(base)

    ref_num = num_vals[0]
    for j in range(n_num, n_features - 2):
        col = f"f{j}"
        k_bins = int(rng.integers(3, 7))
        qs = np.quantile(ref_num + rng.normal(0, 0.5 * np.std(ref_num) + 1e-6, size=n_rows), np.linspace(0, 1, k_bins + 1)[1:-1])
        grp = np.digitize(ref_num, qs)
        data[col] = np.array([f"c{j}_{g}" for g in grp], dtype=object)
        col_types[col] = "cat"

    lhs_col, rhs_col = f"f{n_features - 2}", f"f{n_features - 1}"
    qs = np.quantile(ref_num, [0.25, 0.5, 0.75])
    grp = np.digitize(ref_num, qs)
    data[lhs_col] = np.array([f"g{g}" for g in grp], dtype=object)
    data[rhs_col] = np.array(["r0" if g < 2 else "r1" for g in grp], dtype=object)
    col_types[lhs_col] = col_types[rhs_col] = "cat"

    X_std = np.column_stack([(v - np.mean(v)) / (np.std(v) + 1e-6) for v in num_vals])
    rhs_num = np.where(data[rhs_col] == "r1", 1.0, -1.0)
    if n_classes == 2:
        w = rng.normal(0.0, 1.0, size=X_std.shape[1])
        w[rng.random(len(w)) < 0.40] = 0.0
        if np.abs(w).sum() < 1e-4:
            w[0] = 1.5
        logits = X_std @ w + 0.6 * np.tanh(X_std[:, 0]) + 0.5 * rhs_num + rng.normal(0, rng.uniform(0.4, 1.2), size=n_rows)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        thr = np.quantile(probs, rng.uniform(0.30, 0.70))
        data["target"] = (probs >= thr).astype(int)
    else:
        W = rng.normal(0.0, 1.0, size=(X_std.shape[1], n_classes))
        logits = X_std @ W + rng.normal(0, rng.uniform(0.5, 1.1), size=(n_rows, n_classes))
        data["target"] = np.argmax(logits, axis=1).astype(int)
    col_types["target"] = "target"
    return pd.DataFrame(data), {"col_types": col_types, "fd_pair": (lhs_col, rhs_col), "target_col": "target"}


def _generate_one_v4_group(args: Tuple[int, str, int]) -> List[Dict[str, Any]]:
    tid, mode, base_seed = args
    rng = np.random.default_rng(base_seed + tid * 7919)
    df_full, meta = _sample_wide_realistic_scm(rng)
    target_col = "target"
    try:
        df_tr_clean, df_te_clean = train_test_split(df_full, test_size=0.25, random_state=int(rng.integers(0, 100000)), stratify=df_full[target_col])
    except Exception:
        df_tr_clean, df_te_clean = train_test_split(df_full, test_size=0.25, random_state=int(rng.integers(0, 100000)))
    df_tr_clean = df_tr_clean.reset_index(drop=True)
    df_te_clean = df_te_clean.reset_index(drop=True)

    if mode == "heldout_only":
        err_pool = list(HELDOUT_ERRORS)
        chosen_errs = [str(rng.choice(err_pool))]
        cand_ops = ["O5_fd_repair", "O5_fd_repair", "O7_label_repair", "O7_label_repair", "O1_impute", "O3_outliers", "O8_human_verify_k", "O9_noop"]
    else:
        n_err = int(rng.choice([1, 2, 2]))
        chosen_errs = list(rng.choice(list(TRAIN_ERRORS), size=n_err, replace=False))
        cand_ops = [
            "O1_impute", "O1_impute", "O1_impute",
            "O2_drop_missing_rows",
            "O3_outliers", "O3_outliers",
            "O4_deduplicate",
            "O6_format_unit_norm",
            "O8_human_verify_k", "O8_human_verify_k",
            "O9_noop",
            str(rng.choice(list(TRAIN_OPS))),
        ]

    df_dirty = df_tr_clean.copy(deep=True)
    has_dup = False
    for et in chosen_errs:
        rate = float(rng.uniform(0.08, 0.28))
        df_dirty, einfo = inject_errors(df_dirty, meta, et, rng, rate=rate)
        if einfo["error_type"] == "duplicate_rows":
            has_dup = True

    ev_seed = int(base_seed + tid * 13)
    u_before = _eval_gbdt_multiclass(df_dirty, df_te_clean, target_col, ev_seed)["roc_auc"]

    rows_out = []
    for op_name in cand_ops:
        params = _build_op_params(op_name, df_dirty, meta, rng)
        gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
        try:
            res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
            df_new, clog = res.df_new, res.change_log
            u_after = _eval_gbdt_multiclass(df_new, df_te_clean, target_col, ev_seed)["roc_auc"]
            if not has_dup and not clog.has_row_deletions:
                fh = compute_cell_fix_harm(df_tr_clean, df_dirty, df_new, clog)
            else:
                fh = {"defined": False, "n_fix": 0.0, "n_harm": 0.0, "cell_labels": {}}
            td = _smart_table_pair_to_tensors(df_dirty, df_new, clog, fh["cell_labels"], target_col, 128, 12)
            gstats = extract_global_diff_stats(df_dirty, df_new, clog, target_col)
            rows_out.append({
                "table_id": tid,
                "op_name": op_name,
                "pair_feats": td["pair_feats"].astype(np.float16),
                "valid_mask": td["valid_mask"].astype(np.float16),
                "cell_fix_tgt": td["cell_fix_tgt"].astype(np.float16),
                "cell_fix_mask": td["cell_fix_mask"].astype(np.float16),
                "global_stats": gstats,
                "u_before": np.float32(u_before),
                "u_after": np.float32(u_after),
                "delta_u": np.float32(u_after - u_before),
                "fix_harm_defined": np.float32(1.0 if fh["defined"] else 0.0),
                "n_fix": np.float32(fh["n_fix"] or 0.0),
                "n_harm": np.float32(fh["n_harm"] or 0.0),
            })
        except Exception:
            continue
    return rows_out


def build_prior_v4(n_train_tables: int = 8000):
    t0 = time.time()
    out_dir = ROOT / "04_data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    # Build in chunks of 2,000 tables to keep peak RAM modest while generating 96,000 samples fast on 32 CPUs
    all_flat = []
    chunk = 2000
    for c0 in range(0, n_train_tables, chunk):
        ts = time.time()
        jobs = [(tid, "train_holdout", 202801) for tid in range(c0, min(n_train_tables, c0 + chunk))]
        with ProcessPoolExecutor(max_workers=32, mp_context=ctx) as ex:
            nested = list(ex.map(_generate_one_v4_group, jobs))
        flat = [item for sub in nested for item in sub]
        ops_present = {r["op_name"] for r in flat}
        assert not (ops_present & set(HELDOUT_OPS)), f"LEAKAGE DETECTED: {ops_present & set(HELDOUT_OPS)}"
        all_flat.extend(flat)
        print(f"[PriorV4] Chunk {c0}-{c0+len(jobs)} done: total={len(all_flat)} samples ({time.time()-ts:.1f}s)", flush=True)

    arrays = {
        k: np.stack([r[k] for r in all_flat], axis=0)
        for k in ("pair_feats", "valid_mask", "cell_fix_tgt", "cell_fix_mask", "global_stats")
    }
    for k in ("table_id", "u_before", "u_after", "delta_u", "fix_harm_defined", "n_fix", "n_harm"):
        dtype = np.int32 if k == "table_id" else np.float32
        arrays[k] = np.array([r[k] for r in all_flat], dtype=dtype)

    out_p = out_dir / "prior_v4_96k_train.npz"
    # Uncompressed npz for instant RAM loading across 5 GPUs!
    np.savez(out_p, **arrays)
    du = arrays["delta_u"]
    print(
        f"[PriorV4] Saved {out_p.name}: n={len(du)} ({n_train_tables} tables) in {time.time()-t0:.1f}s | "
        f"du mean={du.mean():.5f} std={du.std():.5f} | help={(du>1e-6).mean():.3f} harm={(du<-1e-6).mean():.3f}",
        flush=True,
    )


class CrossCandidateWorldModelV4(nn.Module):
    """
    15.5M-param Axial Tabular Transformer + 32-dim (Absolute + Within-Table Relative) Diff Fusion
    + 2-layer Cross-Candidate Self-Attention over candidates sharing the same dirty table.
    """

    def __init__(
        self,
        in_features: int = 7,
        global_stat_dim: int = GLOBAL_STAT_DIM * 2,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 6,
        n_learners: int = 2,
        n_metrics: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.cell_embed = nn.Sequential(nn.Linear(in_features, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.learner_embed = nn.Embedding(n_learners, d_model)
        self.metric_embed = nn.Embedding(n_metrics, d_model)
        self.blocks = nn.ModuleList([AxialTabularBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

        self.global_proj = nn.Sequential(
            nn.LayerNorm(global_stat_dim),
            nn.Linear(global_stat_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 2),
            nn.GELU(),
        )
        self.cand_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 2-layer Cross-Candidate Self-Attention across candidate operations of the same dirty table!
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.cross_cand_attn = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.delta_u_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, len(QUANTILES)),
        )
        self.fix_harm_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.cell_fix_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def encode_candidates(
        self,
        pair_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        global_stats_32: torch.Tensor,
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode each candidate cell tensor -> [B, D] candidate vector + [B, R, C] cell_fix_logits."""
        cond = self.learner_embed(learner_id) + self.metric_embed(metric_id)
        h = self.cell_embed(pair_feats) + cond[:, None, None, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        vm = valid_mask.unsqueeze(-1)
        g_mean = (h * vm).sum(dim=(1, 2)) / vm.sum(dim=(1, 2)).clamp(min=1.0)
        act_mask = ((pair_feats[..., 2] > 0.5) | (pair_feats[..., 6] > 0.5)).float() * valid_mask
        am = act_mask.unsqueeze(-1)
        mod_mean = (h * am).sum(dim=(1, 2)) / am.sum(dim=(1, 2)).clamp(min=1.0)
        gs_emb = self.global_proj(global_stats_32)
        cand_vec = self.cand_fuse(torch.cat([g_mean, mod_mean, gs_emb], dim=-1))
        cell_logits = self.cell_fix_head(h).squeeze(-1)
        return cand_vec, cell_logits

    def predict_from_candidate_set(self, cand_vecs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Cross-candidate reasoning over all M candidate operations of one dirty table:
        cand_vecs: [M, D] -> outputs quantiles [M, 7], median [M], log_n_fix [M], log_n_harm [M].
        """
        ctx = self.cross_cand_attn(cand_vecs.unsqueeze(0)).squeeze(0)  # [M, D]
        combined = torch.cat([cand_vecs, ctx], dim=-1)  # [M, 2D]
        q_raw = self.delta_u_head(combined)
        q_sorted, _ = torch.sort(q_raw, dim=-1)
        fh_pred = F.softplus(self.fix_harm_head(cand_vecs))
        return {
            "delta_u_quantiles": q_sorted,
            "delta_u_median": q_sorted[:, 3],
            "log_n_fix": fh_pred[:, 0],
            "log_n_harm": fh_pred[:, 1],
        }

    def forward(
        self,
        pair_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        global_stats_32: torch.Tensor,
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward for a single table's batch of M candidates (M <= 16 fits in <2.5 GB VRAM)."""
        cand_vecs, cell_logits = self.encode_candidates(pair_feats, valid_mask, global_stats_32, learner_id, metric_id)
        out = self.predict_from_candidate_set(cand_vecs)
        out["cell_fix_logits"] = cell_logits
        return out


def listnet_loss(pred: torch.Tensor, target: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    if len(pred) < 2 or target.std() < 1e-5:
        return torch.tensor(0.0, device=pred.device)
    p_true = F.softmax(target / temp, dim=0)
    log_p_pred = F.log_softmax(pred / temp, dim=0)
    return -(p_true * log_p_pred).sum()


def train_seed_v4(seed: int, epochs: int = 8):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    syn_dir = ROOT / "04_data" / "synthetic"
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v4_stageB4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_f = np.load(syn_dir / "prior_v4_96k_train.npz")
    tr = {k: tr_f[k] for k in tr_f.files}
    tr["global_stats_32"] = add_within_table_relative_stats(tr["global_stats"], tr["table_id"])

    ev_in_f = np.load(syn_dir / "eval_v3_indist_40x12.npz")
    ev_in = {k: ev_in_f[k] for k in ev_in_f.files}
    ev_in["global_stats_32"] = add_within_table_relative_stats(ev_in["global_stats"], ev_in["table_id"])

    ev_ho_f = np.load(syn_dir / "eval_v3_heldout_30x8.npz")
    ev_ho = {k: ev_ho_f[k] for k in ev_ho_f.files}
    ev_ho["global_stats_32"] = add_within_table_relative_stats(ev_ho["global_stats"], ev_ho["table_id"])

    du_scale = float(max(1e-4, np.std(tr["delta_u"])))
    tids = tr["table_id"]
    uniq_tids = np.unique(tids)
    tab_to_idx = {int(t): np.where(tids == t)[0] for t in uniq_tids}
    print(f"[WM-v4] seed={seed} loaded 96k prior ({len(tr['delta_u'])} samples, {len(uniq_tids)} tables) in {time.time()-t0:.1f}s", flush=True)

    wm = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1).to(device)
    opt_w = torch.optim.AdamW(wm.parameters(), lr=2.2e-4, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=epochs)

    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        wm.train()
        perm_tabs = rng.permutation(uniq_tids)
        opt_w.zero_grad(set_to_none=True)
        accum = 2  # gradient accumulation over 2 tables (~24 ops) for smoother updates
        for step_i, t_id in enumerate(perm_tabs):
            idx = tab_to_idx[int(t_id)]
            pf = torch.from_numpy(tr["pair_feats"][idx].astype(np.float32)).to(device)
            vm = torch.from_numpy(tr["valid_mask"][idx].astype(np.float32)).to(device)
            gs = torch.from_numpy(tr["global_stats_32"][idx]).to(device)
            cft = torch.from_numpy(tr["cell_fix_tgt"][idx].astype(np.float32)).to(device)
            cfm = torch.from_numpy(tr["cell_fix_mask"][idx].astype(np.float32)).to(device)
            du = torch.from_numpy(tr["delta_u"][idx]).to(device)
            fhd = torch.from_numpy(tr["fix_harm_defined"][idx]).to(device)
            nf = torch.from_numpy(tr["n_fix"][idx]).to(device)
            nh = torch.from_numpy(tr["n_harm"][idx]).to(device)
            tb = torch.from_numpy(tr["table_id"][idx]).to(device)
            B = pf.shape[0]
            lid = torch.zeros(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm(pf, vm, gs, lid, mid)
                du_norm = du / du_scale
                loss_q = pinball_loss(out["delta_u_quantiles"], du_norm)
                loss_rank = within_table_ranking_loss(out["delta_u_median"], du_norm, tb)
                loss_list = listnet_loss(out["delta_u_median"], du_norm, temp=1.0)
                nz = du.abs() > 1e-5
                loss_sign = F.binary_cross_entropy_with_logits(out["delta_u_median"][nz] * 2.0, (du[nz] > 0).float()) if nz.any() else torch.tensor(0.0, device=device)
                loss_fh = torch.tensor(0.0, device=device)
                if (fhd > 0.5).any():
                    m = fhd > 0.5
                    loss_fh = F.smooth_l1_loss(out["log_n_fix"][m], torch.log1p(nf[m])) + F.smooth_l1_loss(out["log_n_harm"][m], torch.log1p(nh[m]))
                loss_c = torch.tensor(0.0, device=device)
                if (cfm > 0.5).any():
                    mc = cfm > 0.5
                    loss_c = F.binary_cross_entropy_with_logits(out["cell_fix_logits"][mc], cft[mc])
                loss = (loss_q + 0.7 * loss_rank + 0.15 * loss_list + 0.25 * loss_sign + 0.03 * loss_fh + 0.05 * loss_c) / accum
            loss.backward()
            if (step_i + 1) % accum == 0 or (step_i + 1) == len(perm_tabs):
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                opt_w.step()
                opt_w.zero_grad(set_to_none=True)
        sched_w.step()
        print(f"[WM-v4] seed={seed} epoch {ep+1}/{epochs} done ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"model": wm.cpu().state_dict(), "du_scale": du_scale, "seed": seed, "params": count_parameters(wm)}, ckpt_dir / f"wm_v4_96k_seed{seed}.pt")
    wm = wm.to(device).eval()

    def _eval_wm(arr):
        ym, q0, q6 = np.zeros(len(arr["delta_u"])), np.zeros(len(arr["delta_u"])), np.zeros(len(arr["delta_u"]))
        with torch.no_grad():
            for tid in np.unique(arr["table_id"]):
                idx = np.where(arr["table_id"] == tid)[0]
                pf = torch.from_numpy(arr["pair_feats"][idx].astype(np.float32)).to(device)
                vm = torch.from_numpy(arr["valid_mask"][idx].astype(np.float32)).to(device)
                gs = torch.from_numpy(arr["global_stats_32"][idx]).to(device)
                B = pf.shape[0]
                lid = torch.zeros(B, dtype=torch.long, device=device)
                mid = torch.full((B,), 2, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = wm(pf, vm, gs, lid, mid)
                ym[idx] = (out["delta_u_median"].float() * du_scale).cpu().numpy()
                q0[idx] = (out["delta_u_quantiles"][:, 0].float() * du_scale).cpu().numpy()
                q6[idx] = (out["delta_u_quantiles"][:, 6].float() * du_scale).cpu().numpy()
        sp = _per_table_spearman(arr["table_id"], arr["delta_u"], ym)
        return {
            "spearman_mean": round(float(np.mean(sp)), 4),
            "help_harm_acc": round(_sign_acc(arr["delta_u"], ym), 4),
            "raw_pi90_cov": round(float(np.mean((arr["delta_u"] >= q0) & (arr["delta_u"] <= q6))), 4),
        }

    in_res = _eval_wm(ev_in)
    ho_res = _eval_wm(ev_ho)
    out = {"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "du_scale": round(du_scale, 6), "indist_wm": in_res, "heldout_wm": ho_res}
    (ckpt_dir / f"gate1_v4_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[WM-v4] seed={seed} DONE ({out['wall_time_sec']}s) | InDist={in_res['spearman_mean']} (Acc {in_res['help_harm_acc']}) | Heldout O5/O7={ho_res['spearman_mean']} (Acc {ho_res['help_harm_acc']})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-prior", action="store_true")
    parser.add_argument("--n-tables", type=int, default=8000)
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.build_prior:
        build_prior_v4(n_train_tables=args.n_tables)
    elif args.train_seed is not None:
        train_seed_v4(args.train_seed, epochs=args.epochs)


if __name__ == "__main__":
    main()
