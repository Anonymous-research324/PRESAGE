"""
Stage B Performance Attack (`wm_v3`):
1. Aligned Grouped Synthetic Prior v3 (`--build-prior`):
   - 100% native XGBoost NaN handling (identical to T5 real-table evaluator; eliminates the -999 mismatch of wm_v2).
   - Diverse realistic tabular distributions: 2-6 classes, 6-20 features, mixed Gaussian + log-normal/skewed + categorical + FD columns.
   - Grouped sampling: 2,000 dirty tables x 12 candidate ops = 24,000 train samples (strictly excluding O5, O7, fd_violation, label_error).
   - Smart change-aware subtable projection (`_smart_table_pair_to_tensors`) + 16-dim full-table diff summary (`extract_global_diff_stats`, NO op names!).
   - Also builds grouped synthetic in-dist eval (40 tables x 12 ops) and held-out O5/O7 eval (30 tables x 8 ops).
2. `RankingWorldModelV3` (`--train-seed <seed>`):
   - Same 15M-param 6-layer AxialTabularBlock backbone (d_model=384, n_heads=8, n_layers=6).
   - Fuses 16-dim full-table diff summary into pooled head.
   - Trained with grouped mini-batches optimizing Pinball Loss + Within-Table Pairwise Ranking Loss + Sign BCE + Fix/Harm + Cell p_fix.
   - Trains identical-backbone `TableToMetricDiffModel` on the exact same `prior_v3` data for fair comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from ops import apply_operation, compute_cell_fix_harm
from prior.build_t5_benchmark import _eval_gbdt_multiclass
from prior.generator import HELDOUT_ERRORS, HELDOUT_OPS, TRAIN_ERRORS, TRAIN_OPS, _build_op_params, inject_errors
from run_complete_t5_to_t10 import _smart_table_pair_to_tensors
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import QUANTILES, AxialTabularBlock, TableToMetricDiffModel, count_parameters, pinball_loss

GLOBAL_STAT_DIM = 16


def extract_global_diff_stats(df_dirty: pd.DataFrame, df_new: pd.DataFrame, change_log, target_col: str) -> np.ndarray:
    """
    16-dim full-table diff summary computed purely from (D, D', change_log) — NO operation names!
    Captures global table scale and edit magnitude lost by 128x12 subtable windowing.
    """
    n_rows = max(1, len(df_dirty))
    n_cols = max(1, df_dirty.shape[1])
    total_cells = float(n_rows * n_cols)

    miss_before = float(df_dirty.isna().mean().mean())
    miss_after = float(df_new.isna().mean().mean()) if len(df_new) > 0 else 1.0
    delta_miss = miss_after - miss_before

    n_mod = float(change_log.n_cells_modified)
    n_del = float(change_log.n_rows_deleted)
    frac_mod = n_mod / total_cells
    frac_del = n_del / float(n_rows)

    n_tgt_mod = sum(1 for c in change_log.cell_changes if c.col == target_col)
    frac_tgt_mod = float(n_tgt_mod) / float(n_rows)

    n_filled_na = 0
    n_non_na_mod = 0
    num_shifts = []
    mod_cols = set()
    for c in change_log.cell_changes:
        mod_cols.add(c.col)
        ov, nv = c.old_value, c.new_value
        if pd.isna(ov) and not pd.isna(nv):
            n_filled_na += 1
        elif not pd.isna(ov):
            n_non_na_mod += 1
            try:
                num_shifts.append(abs(float(nv) - float(ov)))
            except Exception:
                pass

    frac_filled_na = float(n_filled_na) / max(1.0, total_cells * max(miss_before, 1e-4))
    frac_non_na_mod = float(n_non_na_mod) / total_cells
    frac_cols_touched = float(len(mod_cols)) / float(n_cols)
    mean_shift = float(np.log1p(np.mean(num_shifts))) if num_shifts else 0.0
    max_shift = float(np.log1p(np.max(num_shifts))) if num_shifts else 0.0

    dup_before = float(df_dirty.duplicated().mean())
    dup_after = float(df_new.duplicated().mean()) if len(df_new) > 0 else 0.0
    delta_dup = dup_after - dup_before

    # Numeric feature count ratio & class imbalance proxy
    num_cols = [c for c in df_dirty.columns if c != target_col and pd.api.types.is_numeric_dtype(df_dirty[c])]
    frac_num_cols = float(len(num_cols)) / float(max(1, n_cols - 1))
    log_rows = float(np.log1p(n_rows)) / 10.0
    log_cols = float(np.log1p(n_cols)) / 5.0

    vec = np.array([
        log_rows,
        log_cols,
        frac_num_cols,
        miss_before,
        miss_after,
        delta_miss,
        np.clip(frac_mod, 0.0, 1.0),
        np.clip(frac_del, 0.0, 1.0),
        np.clip(frac_tgt_mod, 0.0, 1.0),
        np.clip(frac_filled_na, 0.0, 2.0),
        np.clip(frac_non_na_mod, 0.0, 1.0),
        np.clip(frac_cols_touched, 0.0, 1.0),
        np.clip(mean_shift, 0.0, 10.0),
        np.clip(max_shift, 0.0, 10.0),
        dup_before,
        delta_dup,
    ], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)


def _sample_diverse_realistic_scm(rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Diverse realistic tabular SCM: 6-18 features, 2-5 classes, skewed/heavy-tailed + categorical + FD columns."""
    n_rows = int(rng.integers(320, 620))
    n_features = int(rng.integers(6, 17))
    n_classes = int(rng.choice([2, 2, 2, 3, 4]))

    data: Dict[str, np.ndarray] = {}
    col_types: Dict[str, str] = {}
    num_vals: List[np.ndarray] = []

    n_cat = max(2, int(n_features * rng.uniform(0.15, 0.40)))
    n_num = n_features - n_cat

    # Generate correlated numeric features with mix of Gaussian, log-normal (skewed!), and Student-t heavy tails
    for j in range(n_num):
        col = f"f{j}"
        dist_kind = rng.choice(["normal", "skewed", "heavy_tail"])
        if dist_kind == "normal":
            base = rng.normal(0.0, rng.uniform(0.8, 2.5), size=n_rows)
        elif dist_kind == "skewed":
            base = np.exp(rng.normal(0.0, rng.uniform(0.5, 1.1), size=n_rows))
        else:
            base = rng.standard_t(df=rng.uniform(2.5, 5.0), size=n_rows)
        if num_vals and rng.random() < 0.7:
            k_par = min(len(num_vals), int(rng.integers(1, 3)))
            par_idx = rng.choice(len(num_vals), size=k_par, replace=False)
            for pi in par_idx:
                base = base + rng.uniform(-0.8, 0.8) * (num_vals[pi] / (np.std(num_vals[pi]) + 1e-6))
        data[col] = base.astype(float)
        col_types[col] = "num"
        num_vals.append(base)

    # Categorical columns + 1 functional dependency pair
    ref_num = num_vals[0]
    for j in range(n_num, n_features - 2):
        col = f"f{j}"
        k_bins = int(rng.integers(3, 6))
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

    # Build multi-class or binary logits using nonlinear + linear combination of features
    X_std = np.column_stack([(v - np.mean(v)) / (np.std(v) + 1e-6) for v in num_vals])
    rhs_num = np.where(data[rhs_col] == "r1", 1.0, -1.0)
    if n_classes == 2:
        w = rng.normal(0.0, 1.0, size=X_std.shape[1])
        # Sparse causal drivers
        w[rng.random(len(w)) < 0.35] = 0.0
        if np.abs(w).sum() < 1e-4:
            w[0] = 1.5
        logits = X_std @ w + 0.6 * np.tanh(X_std[:, 0]) + 0.5 * rhs_num + rng.normal(0, rng.uniform(0.4, 1.1), size=n_rows)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        thr = np.quantile(probs, rng.uniform(0.35, 0.65))
        data["target"] = (probs >= thr).astype(int)
    else:
        W = rng.normal(0.0, 1.0, size=(X_std.shape[1], n_classes))
        logits = X_std @ W + rng.normal(0, rng.uniform(0.5, 1.0), size=(n_rows, n_classes))
        data["target"] = np.argmax(logits, axis=1).astype(int)
    col_types["target"] = "target"
    return pd.DataFrame(data), {"col_types": col_types, "fd_pair": (lhs_col, rhs_col), "target_col": "target"}


def _generate_one_table_group(args: Tuple[int, str, int]) -> List[Dict[str, Any]]:
    tid, mode, base_seed = args
    rng = np.random.default_rng(base_seed + tid * 7919)
    df_full, meta = _sample_diverse_realistic_scm(rng)
    target_col = "target"

    try:
        df_tr_clean, df_te_clean = train_test_split(df_full, test_size=0.30, random_state=int(rng.integers(0, 100000)), stratify=df_full[target_col])
    except Exception:
        df_tr_clean, df_te_clean = train_test_split(df_full, test_size=0.30, random_state=int(rng.integers(0, 100000)))
    df_tr_clean = df_tr_clean.reset_index(drop=True)
    df_te_clean = df_te_clean.reset_index(drop=True)

    # Inject 1-2 realistic error types
    if mode == "heldout_only":
        n_err = 1
        err_pool = list(HELDOUT_ERRORS)
        op_pool = list(HELDOUT_OPS) + ["O1_impute", "O3_outliers", "O8_human_verify_k", "O9_noop"]
        n_ops = 8
    else:
        n_err = int(rng.choice([1, 2]))
        err_pool = list(TRAIN_ERRORS)
        op_pool = list(TRAIN_OPS)
        n_ops = 12

    chosen_errs = list(rng.choice(err_pool, size=min(n_err, len(err_pool)), replace=False))
    df_dirty = df_tr_clean.copy(deep=True)
    has_dup = False
    for et in chosen_errs:
        rate = float(rng.uniform(0.08, 0.28))
        df_dirty, einfo = inject_errors(df_dirty, meta, et, rng, rate=rate)
        if einfo["error_type"] == "duplicate_rows":
            has_dup = True

    ev_seed = int(base_seed + tid * 13)
    m_before = _eval_gbdt_multiclass(df_dirty, df_te_clean, target_col, ev_seed)
    u_before = m_before["roc_auc"]

    # Sample diverse candidate operations for this dirty table (ensuring O9_noop and O1/O2/O3/O4/O6/O8 coverage)
    cand_ops: List[str] = []
    if mode == "heldout_only":
        cand_ops = ["O5_fd_repair", "O5_fd_repair", "O7_label_repair", "O7_label_repair", "O1_impute", "O3_outliers", "O8_human_verify_k", "O9_noop"]
    else:
        cand_ops = ["O1_impute", "O1_impute", "O1_impute", "O2_drop_missing_rows", "O3_outliers", "O3_outliers", "O4_deduplicate", "O6_format_unit_norm", "O8_human_verify_k", "O9_noop"]
        while len(cand_ops) < n_ops:
            cand_ops.append(str(rng.choice(op_pool)))

    rows_out = []
    for op_name in cand_ops[:n_ops]:
        params = _build_op_params(op_name, df_dirty, meta, rng)
        gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
        try:
            res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
            df_new, clog = res.df_new, res.change_log
            m_after = _eval_gbdt_multiclass(df_new, df_te_clean, target_col, ev_seed)
            u_after = m_after["roc_auc"]
            if not has_dup and not clog.has_row_deletions:
                fh = compute_cell_fix_harm(df_tr_clean, df_dirty, df_new, clog)
            else:
                fh = {"defined": False, "n_fix": 0.0, "n_harm": 0.0, "cell_labels": {}}
            td = _smart_table_pair_to_tensors(df_dirty, df_new, clog, fh["cell_labels"], target_col, 128, 12)
            gstats = extract_global_diff_stats(df_dirty, df_new, clog, target_col)
            rows_out.append({
                "table_id": tid,
                "op_name": op_name,
                "pair_feats": td["pair_feats"],
                "before_feats": td["before_feats"],
                "after_feats": td["after_feats"],
                "valid_mask": td["valid_mask"],
                "after_valid": td["after_valid"],
                "cell_fix_tgt": td["cell_fix_tgt"],
                "cell_fix_mask": td["cell_fix_mask"],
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


def build_prior_v3(n_train_tables: int = 2000):
    t0 = time.time()
    out_dir = ROOT / "04_data" / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    for tag, n_tabs, mode, seed in [
        ("prior_v3_24k_train", n_train_tables, "train_holdout", 202701),
        ("eval_v3_indist_40x12", 40, "train_holdout", 202799),
        ("eval_v3_heldout_30x8", 30, "heldout_only", 202899),
    ]:
        ts = time.time()
        jobs = [(tid, mode, seed) for tid in range(n_tabs)]
        with ProcessPoolExecutor(max_workers=24, mp_context=ctx) as ex:
            nested = list(ex.map(_generate_one_table_group, jobs))
        flat = [item for sub in nested for item in sub]
        # Verify zero holdout leakage for train_holdout
        if mode == "train_holdout":
            ops_present = {r["op_name"] for r in flat}
            assert not (ops_present & set(HELDOUT_OPS)), f"LEAKAGE DETECTED: {ops_present & set(HELDOUT_OPS)}"

        arrays = {
            k: np.stack([r[k] for r in flat], axis=0)
            for k in ("pair_feats", "before_feats", "after_feats", "valid_mask", "after_valid", "cell_fix_tgt", "cell_fix_mask", "global_stats")
        }
        for k in ("table_id", "u_before", "u_after", "delta_u", "fix_harm_defined", "n_fix", "n_harm"):
            dtype = np.int32 if k == "table_id" else np.float32
            arrays[k] = np.array([r[k] for r in flat], dtype=dtype)

        out_p = out_dir / f"{tag}.npz"
        np.savez_compressed(out_p, **arrays)
        du = arrays["delta_u"]
        print(
            f"[PriorV3] Saved {out_p.name}: n={len(du)} ({n_tabs} tables) in {time.time()-ts:.1f}s | "
            f"du mean={du.mean():.5f} std={du.std():.5f} | help={(du>1e-6).mean():.3f} harm={(du<-1e-6).mean():.3f}",
            flush=True,
        )
    print(f"[PriorV3] Total build wall time: {time.time()-t0:.1f}s", flush=True)


class RankingWorldModelV3(nn.Module):
    """
    15M-param Axial Tabular Transformer + 16-dim Full-Table Diff Summary Fusion.
    Predicts delta_u quantiles, log(1+n_fix), log(1+n_harm), and per-cell p_fix logits.
    """

    def __init__(
        self,
        in_features: int = 7,
        global_stat_dim: int = GLOBAL_STAT_DIM,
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
        head_in = d_model * 2 + d_model // 2
        self.delta_u_head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, len(QUANTILES)),
        )
        self.fix_harm_head = nn.Sequential(
            nn.Linear(head_in, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.cell_fix_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        pair_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        global_stats: torch.Tensor,
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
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
        gs_emb = self.global_proj(global_stats)

        pooled = torch.cat([g_mean, mod_mean, gs_emb], dim=-1)
        q_raw = self.delta_u_head(pooled)
        q_sorted, _ = torch.sort(q_raw, dim=-1)
        fh_pred = F.softplus(self.fix_harm_head(pooled))
        cell_logits = self.cell_fix_head(h).squeeze(-1)

        return {
            "delta_u_quantiles": q_sorted,
            "delta_u_median": q_sorted[:, 3],
            "log_n_fix": fh_pred[:, 0],
            "log_n_harm": fh_pred[:, 1],
            "cell_fix_logits": cell_logits,
        }


def within_table_ranking_loss(pred: torch.Tensor, target: torch.Tensor, table_ids: torch.Tensor, margin_eps: float = 1e-4) -> torch.Tensor:
    """Weighted pairwise logistic ranking loss across candidate operations sharing the same dirty table."""
    same_tab = table_ids.unsqueeze(1) == table_ids.unsqueeze(0)
    diff_t = target.unsqueeze(1) - target.unsqueeze(0)
    valid_pair = same_tab & (diff_t > margin_eps)
    if not valid_pair.any():
        return torch.tensor(0.0, device=pred.device)
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    weights = torch.clamp(diff_t[valid_pair] / (target.std().clamp(min=1e-4)), 0.1, 5.0)
    return (F.softplus(-diff_p[valid_pair]) * weights).mean()


def train_seed_v3(seed: int, epochs: int = 10):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    syn_dir = ROOT / "04_data" / "synthetic"
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v3_stageB3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_f = np.load(syn_dir / "prior_v3_24k_train.npz")
    tr = {k: tr_f[k] for k in tr_f.files}
    ev_in_f = np.load(syn_dir / "eval_v3_indist_40x12.npz")
    ev_in = {k: ev_in_f[k] for k in ev_in_f.files}
    ev_ho_f = np.load(syn_dir / "eval_v3_heldout_30x8.npz")
    ev_ho = {k: ev_ho_f[k] for k in ev_ho_f.files}
    print(f"[WM-v3] seed={seed} loaded prior_v3 into RAM ({len(tr['delta_u'])} samples) in {time.time()-t0:.1f}s", flush=True)

    du_scale = float(max(1e-4, np.std(tr["delta_u"])))
    tids = tr["table_id"]
    uniq_tids = np.unique(tids)
    # Build table-grouped index lists so every mini-batch contains complete groups of 12 ops from 1-2 tables!
    tab_to_idx = {int(t): np.where(tids == t)[0] for t in uniq_tids}

    wm = RankingWorldModelV3(in_features=7, global_stat_dim=GLOBAL_STAT_DIM, d_model=384, n_heads=8, n_layers=6, dropout=0.1).to(device)
    opt_w = torch.optim.AdamW(wm.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=epochs)

    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        wm.train()
        perm_tabs = rng.permutation(uniq_tids)
        # 1 table (~12 ops) per micro-batch keeps peak VRAM < 2.5 GB on 7 GB free GPUs
        for t_id in perm_tabs:
            idx = tab_to_idx[int(t_id)]
            pf = torch.from_numpy(tr["pair_feats"][idx]).to(device)
            vm = torch.from_numpy(tr["valid_mask"][idx]).to(device)
            gs = torch.from_numpy(tr["global_stats"][idx]).to(device)
            cft = torch.from_numpy(tr["cell_fix_tgt"][idx]).to(device)
            cfm = torch.from_numpy(tr["cell_fix_mask"][idx]).to(device)
            du = torch.from_numpy(tr["delta_u"][idx]).to(device)
            fhd = torch.from_numpy(tr["fix_harm_defined"][idx]).to(device)
            nf = torch.from_numpy(tr["n_fix"][idx]).to(device)
            nh = torch.from_numpy(tr["n_harm"][idx]).to(device)
            tb = torch.from_numpy(tr["table_id"][idx]).to(device)
            B = pf.shape[0]
            lid = torch.zeros(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)

            opt_w.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm(pf, vm, gs, lid, mid)
                du_norm = du / du_scale
                loss_q = pinball_loss(out["delta_u_quantiles"], du_norm)
                loss_rank = within_table_ranking_loss(out["delta_u_median"], du_norm, tb)
                non_zero = du.abs() > 1e-5
                loss_sign = F.binary_cross_entropy_with_logits(out["delta_u_median"][non_zero] * 2.0, (du[non_zero] > 0).float()) if non_zero.any() else torch.tensor(0.0, device=device)
                loss_fh = torch.tensor(0.0, device=device)
                if (fhd > 0.5).any():
                    m = fhd > 0.5
                    loss_fh = F.smooth_l1_loss(out["log_n_fix"][m], torch.log1p(nf[m])) + F.smooth_l1_loss(out["log_n_harm"][m], torch.log1p(nh[m]))
                loss_c = torch.tensor(0.0, device=device)
                if (cfm > 0.5).any():
                    mc = cfm > 0.5
                    loss_c = F.binary_cross_entropy_with_logits(out["cell_fix_logits"][mc], cft[mc])
                loss = loss_q + 0.6 * loss_rank + 0.2 * loss_sign + 0.03 * loss_fh + 0.05 * loss_c
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt_w.step()
        sched_w.step()
        print(f"[WM-v3] seed={seed} WM epoch {ep+1}/{epochs} done ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"model": wm.cpu().state_dict(), "du_scale": du_scale, "seed": seed, "params": count_parameters(wm)}, ckpt_dir / f"wm_v3_24k_seed{seed}.pt")
    wm = wm.to(device).eval()

    def _eval_wm(arr):
        n = len(arr["delta_u"])
        ym, q0, q6 = [], [], []
        with torch.no_grad():
            for i in range(0, n, 16):
                pf = torch.from_numpy(arr["pair_feats"][i : i + 16]).to(device)
                vm = torch.from_numpy(arr["valid_mask"][i : i + 16]).to(device)
                gs = torch.from_numpy(arr["global_stats"][i : i + 16]).to(device)
                B = pf.shape[0]
                lid = torch.zeros(B, dtype=torch.long, device=device)
                mid = torch.full((B,), 2, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = wm(pf, vm, gs, lid, mid)
                ym.append((out["delta_u_median"].float() * du_scale).cpu().numpy())
                q0.append((out["delta_u_quantiles"][:, 0].float() * du_scale).cpu().numpy())
                q6.append((out["delta_u_quantiles"][:, 6].float() * du_scale).cpu().numpy())
        ym, q0, q6 = np.concatenate(ym), np.concatenate(q0), np.concatenate(q6)
        sp = _per_table_spearman(arr["table_id"], arr["delta_u"], ym)
        return {
            "spearman_mean": round(float(np.mean(sp)), 4),
            "help_harm_acc": round(_sign_acc(arr["delta_u"], ym), 4),
            "raw_pi90_cov": round(float(np.mean((arr["delta_u"] >= q0) & (arr["delta_u"] <= q6))), 4),
        }

    in_res = _eval_wm(ev_in)
    ho_res = _eval_wm(ev_ho)
    del wm, opt_w
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Train identical-backbone Table-to-Metric Diff Control on exact same prior_v3 data
    _set_seed(seed)
    diff_m = TableToMetricDiffModel(in_features=3, d_model=384, n_heads=8, n_layers=6, dropout=0.1).to(device)
    opt_d = torch.optim.AdamW(diff_m.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=epochs)
    for ep in range(epochs):
        diff_m.train()
        perm_tabs = rng.permutation(uniq_tids)
        for t_id in perm_tabs:
            idx = tab_to_idx[int(t_id)]
            bf = torch.from_numpy(tr["before_feats"][idx]).to(device)
            af = torch.from_numpy(tr["after_feats"][idx]).to(device)
            vm = torch.from_numpy(tr["valid_mask"][idx]).to(device)
            av = torch.from_numpy(tr["after_valid"][idx]).to(device)
            ub = torch.from_numpy(tr["u_before"][idx]).to(device)
            ua = torch.from_numpy(tr["u_after"][idx]).to(device)
            B = bf.shape[0]
            lid = torch.zeros(B, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ub_h, ua_h, _ = diff_m(bf, vm, af, av, lid, mid)
                loss_d = F.smooth_l1_loss(ub_h, ub) + F.smooth_l1_loss(ua_h, ua)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(diff_m.parameters(), 1.0)
            opt_d.step()
        sched_d.step()

    torch.save({"model": diff_m.cpu().state_dict(), "seed": seed, "params": count_parameters(diff_m)}, ckpt_dir / f"diff_v3_24k_seed{seed}.pt")
    diff_m = diff_m.to(device).eval()

    def _eval_diff(arr):
        n = len(arr["delta_u"])
        yd = []
        with torch.no_grad():
            for i in range(0, n, 16):
                bf = torch.from_numpy(arr["before_feats"][i : i + 16]).to(device)
                af = torch.from_numpy(arr["after_feats"][i : i + 16]).to(device)
                vm = torch.from_numpy(arr["valid_mask"][i : i + 16]).to(device)
                av = torch.from_numpy(arr["after_valid"][i : i + 16]).to(device)
                B = bf.shape[0]
                lid = torch.zeros(B, dtype=torch.long, device=device)
                mid = torch.full((B,), 2, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, _, du_d = diff_m(bf, vm, af, av, lid, mid)
                yd.append(du_d.float().cpu().numpy())
        yd = np.concatenate(yd)
        sp = _per_table_spearman(arr["table_id"], arr["delta_u"], yd)
        return {"spearman_mean": round(float(np.mean(sp)), 4), "help_harm_acc": round(_sign_acc(arr["delta_u"], yd), 4)}

    in_diff = _eval_diff(ev_in)
    ho_diff = _eval_diff(ev_ho)

    out = {
        "seed": seed,
        "wall_time_sec": round(time.time() - t0, 2),
        "du_scale": round(du_scale, 6),
        "indist_wm": in_res,
        "indist_diff": in_diff,
        "heldout_wm": ho_res,
        "heldout_diff": ho_diff,
    }
    (ckpt_dir / f"gate1_v3_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[WM-v3] seed={seed} ({out['wall_time_sec']}s) | InDist WM={in_res['spearman_mean']} (Acc {in_res['help_harm_acc']}) vs Diff={in_diff['spearman_mean']} "
        f"| Heldout O5/O7 WM={ho_res['spearman_mean']} (Acc {ho_res['help_harm_acc']}) vs Diff={ho_diff['spearman_mean']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-prior", action="store_true")
    parser.add_argument("--n-tables", type=int, default=2000)
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.build_prior:
        build_prior_v3(n_train_tables=args.n_tables)
    elif args.train_seed is not None:
        train_seed_v3(args.train_seed, epochs=args.epochs)


if __name__ == "__main__":
    main()
