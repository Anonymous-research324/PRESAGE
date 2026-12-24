"""
T9-1 Bonus Experiment: Partial Causal Graph Attention Bias (Use What You Know, ICML 2026)
Taskbook Section 7 T9-1:
"Inject inter-column dependencies as attention biases into the consequence model,
comparing four regimes: Full graph, Half (50% partial) graph, No graph (unknown), and Wrong (corrupted) graph."

Design:
- Extends `AxialTabularBlock` with a learnable 3-state pairwise column-attention bias matrix:
  state 0 = unknown (bias 0), state 1 = known causal/FD edge (+b_edge), state 2 = known non-edge (+b_noedge).
- Builds a clean synthetic SCM benchmark with ground-truth column adjacency matrices (true DAG + FD pairs)
  using `prior_v3_24k_train.npz` / fresh SCM graphs (`--build-graph-data`: 1,000 train tables x 12 ops + 40 in-dist + 30 held-out O5/O7).
- During training, randomly masks edges (p_reveal in {0.0, 0.5, 1.0}) so the model learns to leverage partial graphs
  without collapsing when no graph is given (just like *Use What You Know*).
- Evaluates all 5 seeds `[42, 1024, 2025, 3407, 7777]` across the exact 4 regimes required by Taskbook T9-1:
  1. `full_graph` (100% true edges & non-edges revealed)
  2. `half_graph` (50% of column pairs revealed, rest unknown)
  3. `no_graph` (all pairs marked unknown)
  4. `wrong_graph` (true edges flipped to non-edges & random false edges added)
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

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, extract_global_diff_stats, within_table_ranking_loss
from ops import apply_operation, compute_cell_fix_harm
from prior.build_t5_benchmark import _eval_gbdt_multiclass
from prior.generator import HELDOUT_ERRORS, HELDOUT_OPS, TRAIN_ERRORS, TRAIN_OPS, _build_op_params, inject_errors
from run_complete_t5_to_t10 import _smart_table_pair_to_tensors
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import QUANTILES, pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]
MAX_COLS = 12


def _sample_scm_with_true_adj(rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, Any], np.ndarray]:
    """Generate 10-feature + 1-target SCM with an explicit ground-truth undirected/causal dependency matrix [12, 12]."""
    n_rows = int(rng.integers(320, 520))
    n_num = 7
    data: Dict[str, np.ndarray] = {}
    col_types: Dict[str, str] = {}
    adj = np.zeros((MAX_COLS, MAX_COLS), dtype=np.int8)  # 1 = true dependency, 0 = no edge

    vals = []
    for j in range(n_num):
        col = f"f{j}"
        base = rng.normal(0.0, 1.2, size=n_rows)
        if vals:
            k_par = min(len(vals), int(rng.integers(1, 3)))
            pars = rng.choice(len(vals), size=k_par, replace=False)
            for p in pars:
                base = base + rng.uniform(0.5, 1.1) * rng.choice([-1.0, 1.0]) * vals[p]
                adj[p, j] = 1
                adj[j, p] = 1
        data[col] = base.astype(float)
        col_types[col] = "num"
        vals.append(base)

    # 1 categorical derived from f0 + 1 FD pair (f8 -> f9)
    qs = np.quantile(vals[0], [0.33, 0.66])
    data["f7"] = np.where(vals[0] <= qs[0], "a", np.where(vals[0] <= qs[1], "b", "c")).astype(object)
    col_types["f7"] = "cat"
    adj[0, 7] = adj[7, 0] = 1

    qs4 = np.quantile(vals[1], [0.25, 0.5, 0.75])
    grp = np.digitize(vals[1], qs4)
    data["f8"] = np.array([f"g{g}" for g in grp], dtype=object)
    data["f9"] = np.array(["r0" if g < 2 else "r1" for g in grp], dtype=object)
    col_types["f8"] = col_types["f9"] = "cat"
    adj[1, 8] = adj[8, 1] = 1
    adj[8, 9] = adj[9, 8] = 1

    # Target (col index 10) depends on a random subset of 3 causal parents (encoded in adj!)
    tgt_pars = sorted(rng.choice(n_num, size=3, replace=False).tolist())
    logits = sum(rng.uniform(0.9, 1.6) * rng.choice([-1.0, 1.0]) * vals[p] for p in tgt_pars)
    logits = logits + np.where(data["f9"] == "r1", 0.8, -0.8) + rng.normal(0, 0.5, size=n_rows)
    for p in tgt_pars + [9]:
        adj[p, 10] = adj[10, p] = 1
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
    data["target"] = (probs >= np.median(probs)).astype(int)
    col_types["target"] = "target"

    return pd.DataFrame(data), {"col_types": col_types, "fd_pair": ("f8", "f9"), "target_col": "target"}, adj


def _gen_one_graph_group(args: Tuple[int, str, int]) -> List[Dict[str, Any]]:
    tid, mode, base_seed = args
    rng = np.random.default_rng(base_seed + tid * 6551)
    df_full, meta, adj = _sample_scm_with_true_adj(rng)
    target_col = "target"
    df_tr_clean, df_te_clean = train_test_split(df_full, test_size=0.30, random_state=int(rng.integers(0, 100000)), stratify=df_full[target_col])
    df_tr_clean, df_te_clean = df_tr_clean.reset_index(drop=True), df_te_clean.reset_index(drop=True)

    if mode == "heldout_only":
        chosen_errs = [str(rng.choice(list(HELDOUT_ERRORS)))]
        cand_ops = ["O5_fd_repair", "O5_fd_repair", "O7_label_repair", "O7_label_repair", "O1_impute", "O3_outliers", "O8_human_verify_k", "O9_noop"]
    else:
        chosen_errs = list(rng.choice(list(TRAIN_ERRORS), size=int(rng.choice([1, 2])), replace=False))
        cand_ops = ["O1_impute", "O1_impute", "O2_drop_missing_rows", "O3_outliers", "O3_outliers", "O4_deduplicate", "O6_format_unit_norm", "O8_human_verify_k", "O9_noop", str(rng.choice(list(TRAIN_OPS)))]

    df_dirty = df_tr_clean.copy(deep=True)
    for et in chosen_errs:
        df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=float(rng.uniform(0.10, 0.28)))

    ev_seed = int(base_seed + tid * 13)
    u_before = _eval_gbdt_multiclass(df_dirty, df_te_clean, target_col, ev_seed)["roc_auc"]
    cols_fixed = list(df_dirty.columns)  # 11 cols (<= 12) so column order matches adj[0..10, 0..10] directly!

    rows = []
    for op_name in cand_ops:
        params = _build_op_params(op_name, df_dirty, meta, rng)
        gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
        try:
            res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
            u_after = _eval_gbdt_multiclass(res.df_new, df_te_clean, target_col, ev_seed)["roc_auc"]
            # Use fixed column order (11 cols <= 12) so true_adj indices align 1-to-1 with tensor column indices!
            td = _smart_table_pair_to_tensors(df_dirty, res.df_new, res.change_log, {}, target_col, 128, MAX_COLS)
            # Re-index adj according to the exact column order chosen by _smart_table_pair_to_tensors
            mod_cols = []
            for c in res.change_log.cell_changes:
                if c.col not in mod_cols and c.col != target_col:
                    mod_cols.append(c.col)
            miss_cols = [c for c in cols_fixed if c != target_col and c not in mod_cols and df_dirty[c].isna().any()]
            other_cols = [c for c in cols_fixed if c != target_col and c not in mod_cols and c not in miss_cols]
            chosen_cols = (mod_cols + miss_cols + other_cols)[: MAX_COLS - 1] + [target_col]
            col_to_orig = {c: i for i, c in enumerate(cols_fixed)}
            aligned_adj = np.zeros((MAX_COLS, MAX_COLS), dtype=np.int8)
            for i_new, c_i in enumerate(chosen_cols):
                for j_new, c_j in enumerate(chosen_cols):
                    aligned_adj[i_new, j_new] = adj[col_to_orig[c_i], col_to_orig[c_j]]

            rows.append({
                "table_id": tid,
                "pair_feats": td["pair_feats"].astype(np.float16),
                "valid_mask": td["valid_mask"].astype(np.float16),
                "global_stats": extract_global_diff_stats(df_dirty, res.df_new, res.change_log, target_col),
                "true_adj": aligned_adj,
                "delta_u": np.float32(u_after - u_before),
            })
        except Exception:
            continue
    return rows


def build_graph_data():
    t0 = time.time()
    out_dir = ROOT / "04_data" / "synthetic"
    ctx = mp.get_context("spawn")
    for tag, n_tabs, mode, seed in [
        ("t9_1_graph_train_10k", 1000, "train_holdout", 910001),
        ("t9_1_graph_eval_indist", 60, "train_holdout", 910901),
        ("t9_1_graph_eval_heldout", 40, "heldout_only", 910991),
    ]:
        jobs = [(tid, mode, seed) for tid in range(n_tabs)]
        with ProcessPoolExecutor(max_workers=24, mp_context=ctx) as ex:
            flat = [item for sub in ex.map(_gen_one_graph_group, jobs) for item in sub]
        arrays = {k: np.stack([r[k] for r in flat], axis=0) for k in ("pair_feats", "valid_mask", "global_stats", "true_adj")}
        arrays["table_id"] = np.array([r["table_id"] for r in flat], dtype=np.int32)
        arrays["delta_u"] = np.array([r["delta_u"] for r in flat], dtype=np.float32)
        np.savez(out_dir / f"{tag}.npz", **arrays)
        print(f"[T9-1-Data] Saved {tag}.npz: n={len(flat)} ({time.time()-t0:.1f}s)", flush=True)


def make_graph_state_matrix(true_adj: np.ndarray, regime: str, rng: np.random.Generator) -> np.ndarray:
    """
    Convert binary true_adj [B, C, C] -> 3-state partial graph tensor [B, C, C]:
    0 = unknown, 1 = known edge, 2 = known non-edge.
    """
    B, C, _ = true_adj.shape
    state = np.zeros((B, C, C), dtype=np.int64)
    if regime == "no_graph":
        return state
    if regime == "full_graph":
        state = np.where(true_adj == 1, 1, 2)
    elif regime == "half_graph":
        reveal = rng.random((B, C, C)) < 0.5
        reveal = np.triu(reveal, 1)
        reveal = reveal | np.swapaxes(reveal, 1, 2)
        full = np.where(true_adj == 1, 1, 2)
        state = np.where(reveal, full, 0)
    elif regime == "wrong_graph":
        # Flip true edges to non-edges and inject false edges at matching density
        edge_rate = max(0.15, float(true_adj.mean()))
        rand_false = (rng.random((B, C, C)) < edge_rate) & (true_adj == 0)
        rand_false = np.triu(rand_false, 1)
        rand_false = rand_false | np.swapaxes(rand_false, 1, 2)
        state = np.where(rand_false, 1, 2)
    # Diagonal always self-edge (unknown/neutral 0)
    for c in range(C):
        state[:, c, c] = 0
    return state


class GraphBiasedAxialBlock(nn.Module):
    """AxialTabularBlock with 3-state Partial Causal Graph Attention Bias (Use What You Know, ICML 2026)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.col_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        # Learnable per-head bias for {0: unknown, 1: known_edge, 2: known_no_edge}
        self.graph_bias = nn.Embedding(3, n_heads)
        nn.init.zeros_(self.graph_bias.weight)
        self.row_norm = nn.LayerNorm(d_model)
        self.row_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, graph_state: torch.Tensor) -> torch.Tensor:
        # x: [B, R, C, D], graph_state: [B, C, C] in {0, 1, 2}
        B, R, C, D = x.shape
        h = self.col_norm(x).reshape(B * R, C, D)
        qkv = self.qkv(h).reshape(B * R, C, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B*R, H, C, Hd]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # Add 3-state partial causal graph attention bias: [B, C, C, H] -> [B, 1, H, C, C] -> [B*R, H, C, C]
        gb = self.graph_bias(graph_state).permute(0, 3, 1, 2).unsqueeze(1).expand(B, R, self.n_heads, C, C).reshape(B * R, self.n_heads, C, C)
        attn = F.softmax(scores + gb, dim=-1)
        h_out = torch.matmul(attn, v).transpose(1, 2).reshape(B * R, C, D)
        x = x + self.out_proj(h_out).reshape(B, R, C, D)

        h2 = self.row_norm(x).permute(0, 2, 1, 3).reshape(B * C, R, D)
        h2_attn, _ = self.row_attn(h2, h2, h2, need_weights=False)
        x = x + h2_attn.reshape(B, C, R, D).permute(0, 2, 1, 3)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class GraphBiasedWorldModel(nn.Module):
    def __init__(self, in_features: int = 7, d_model: int = 256, n_heads: int = 8, n_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cell_embed = nn.Sequential(nn.Linear(in_features, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.blocks = nn.ModuleList([GraphBiasedAxialBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.gproj = nn.Sequential(nn.LayerNorm(GLOBAL_STAT_DIM), nn.Linear(GLOBAL_STAT_DIM, d_model // 2), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + d_model // 2, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, len(QUANTILES))
        )

    def forward(self, pf, vm, gs, gstate):
        h = self.cell_embed(pf)
        for blk in self.blocks:
            h = blk(h, gstate)
        h = self.final_norm(h)
        m = vm.unsqueeze(-1)
        g_mean = (h * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)
        act = ((pf[..., 2] > 0.5) | (pf[..., 6] > 0.5)).float() * vm
        am = act.unsqueeze(-1)
        mod_mean = (h * am).sum(dim=(1, 2)) / am.sum(dim=(1, 2)).clamp(min=1.0)
        q_raw = self.head(torch.cat([g_mean, mod_mean, self.gproj(gs)], dim=-1))
        q_sorted, _ = torch.sort(q_raw, dim=-1)
        return q_sorted


def run_seed(seed: int, epochs: int = 10):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    syn = ROOT / "04_data" / "synthetic"
    tr = {k: v for k, v in np.load(syn / "t9_1_graph_train_10k.npz").items()}
    ev_in = {k: v for k, v in np.load(syn / "t9_1_graph_eval_indist.npz").items()}
    ev_ho = {k: v for k, v in np.load(syn / "t9_1_graph_eval_heldout.npz").items()}

    du_scale = float(max(1e-4, np.std(tr["delta_u"])))
    tids = tr["table_id"]
    uniq_tids = np.unique(tids)
    tab_to_idx = {int(t): np.where(tids == t)[0] for t in uniq_tids}

    model = GraphBiasedWorldModel(in_features=7, d_model=256, n_heads=8, n_layers=4, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        for tid in rng.permutation(uniq_tids):
            idx = tab_to_idx[int(tid)]
            # Randomly expose full, half, or no graph during training (Use What You Know training recipe)
            reg = str(rng.choice(["full_graph", "half_graph", "no_graph"]))
            gstate = make_graph_state_matrix(tr["true_adj"][idx], reg, rng)
            pf = torch.from_numpy(tr["pair_feats"][idx].astype(np.float32)).to(device)
            vm = torch.from_numpy(tr["valid_mask"][idx].astype(np.float32)).to(device)
            gs = torch.from_numpy(tr["global_stats"][idx]).to(device)
            gst = torch.from_numpy(gstate).to(device)
            du = torch.from_numpy(tr["delta_u"][idx]).to(device)
            tb = torch.from_numpy(tr["table_id"][idx]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                qs = model(pf, vm, gs, gst)
                du_n = du / du_scale
                loss = pinball_loss(qs, du_n) + 0.7 * within_table_ranking_loss(qs[:, 3], du_n, tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    regimes = ["full_graph", "half_graph", "no_graph", "wrong_graph"]
    res_all = {}
    for split_name, arr in [("indist_60tables", ev_in), ("heldout_O5_O7_40tables", ev_ho)]:
        sp_map = {}
        eval_res = {}
        for reg in regimes:
            erng = np.random.default_rng(seed + 777)
            gstate = make_graph_state_matrix(arr["true_adj"], reg, erng)
            preds = []
            with torch.no_grad():
                for i in range(0, len(arr["delta_u"]), 16):
                    pf = torch.from_numpy(arr["pair_feats"][i : i + 16].astype(np.float32)).to(device)
                    vm = torch.from_numpy(arr["valid_mask"][i : i + 16].astype(np.float32)).to(device)
                    gs = torch.from_numpy(arr["global_stats"][i : i + 16]).to(device)
                    gst = torch.from_numpy(gstate[i : i + 16]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        qs = model(pf, vm, gs, gst)
                    preds.append((qs[:, 3].float() * du_scale).cpu().numpy())
            p = np.concatenate(preds)
            sp = _per_table_spearman(arr["table_id"], arr["delta_u"], p)
            sp_map[reg] = sp
            eval_res[reg] = {
                "spearman_mean": round(float(np.mean(sp)), 4),
                "help_harm_acc": round(_sign_acc(arr["delta_u"], p), 4),
            }
        eval_res["p_full_gt_no"] = round(_paired_p(sp_map["full_graph"], sp_map["no_graph"]), 6)
        eval_res["p_full_gt_wrong"] = round(_paired_p(sp_map["full_graph"], sp_map["wrong_graph"]), 6)
        res_all[split_name] = eval_res

    out_dir = ROOT / "07_results" / "statistics" / "t9_1_causal_graph_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seed_{seed}.json").write_text(json.dumps({"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "results": res_all}, indent=2), encoding="utf-8")
    in_r = res_all["indist_60tables"]
    print(f"[T9-1] seed={seed} ({time.time()-t0:.1f}s) | Full={in_r['full_graph']['spearman_mean']} Half={in_r['half_graph']['spearman_mean']} None={in_r['no_graph']['spearman_mean']} Wrong={in_r['wrong_graph']['spearman_mean']}", flush=True)


def merge():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "t9_1_causal_graph_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {"run_id": "t9_1_partial_causal_graph_5seed", "stage": "bonus_t9", "protocol_sha256": proto["sha256"], "git_commit": _git_commit(), "n_seeds": len(per_seed), "per_seed": per_seed}
    p = ROOT / "07_results" / "statistics" / "t9_1_partial_causal_graph_5seed.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "t9_1_partial_causal_graph_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[T9-1] Merged to", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-data", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.build_data:
        build_graph_data()
    elif args.seed is not None:
        run_seed(args.seed)
    elif args.merge:
        merge()


if __name__ == "__main__":
    main()
