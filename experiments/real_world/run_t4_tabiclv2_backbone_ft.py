"""
T4 Scale-Point Model (Taskbook Section 5.4):
Fine-Tuning from an Open Tabular Foundation Model Backbone (TabICLv2 `tabicl-classifier-v2-20260212.ckpt`)
vs. Training from Scratch (`wm_v4`, 15.5M params).

Architecture:
- Loads pretrained `col_embedder` (0.88M) and `row_interactor` (0.40M) from official TabICLv2 weights.
- Extracts pretrained contextual row embeddings for both `D` (before) and `D'` (after) via `col_embedder` + `row_interactor`
  (unfreezing `row_interactor` for end-to-end fine-tuning alongside a Cross-Candidate Ranking Head!).
- Combines `[mean(h_before), mean(h_after), mean(h_after - h_before), gstats_32]` (NO op names!).
- Pretrains on `prior_v3_24k_train.npz` (or fine-tunes on 10 Val tables) and evaluates across all 5 frozen seeds
  `[42, 1024, 2025, 3407, 7777]` on the 20 Locked Test tables (GBDT + TabICLv2 downstream).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, within_table_ranking_loss
from build_and_train_wm_v4 import add_within_table_relative_stats, listnet_loss
from eval_wm_v3_real_world import _load_real_bundle
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import QUANTILES, count_parameters, pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]


def _load_pretrained_tabicl_encoders(device: torch.device):
    from tabicl import TabICLClassifier
    clf = TabICLClassifier(device=str(device), n_estimators=1, random_state=42)
    # Trigger checkpoint download/load via tiny dummy fit
    X_d = np.random.randn(32, 6).astype(np.float32)
    y_d = (X_d[:, 0] > 0).astype(int)
    clf.fit(X_d, y_d)
    col_emb = copy.deepcopy(clf.model_.col_embedder).to(device)
    row_int = copy.deepcopy(clf.model_.row_interactor).to(device)
    return col_emb, row_int


class TabICLv2BackboneWorldModel(nn.Module):
    """Fine-tuned scale point built directly on official pretrained TabICLv2 col_embedder + row_interactor."""

    def __init__(self, col_embedder: nn.Module, row_interactor: nn.Module, d_head: int = 384, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.col_embedder = col_embedder
        self.row_interactor = row_interactor
        # Freeze col_embedder (quantile/column tokenizer) and fine-tune row_interactor + ranking head
        for p in self.col_embedder.parameters():
            p.requires_grad = False
        for p in self.row_interactor.parameters():
            p.requires_grad = True

        # RowInteraction outputs [B, R, row_num_cls * embed_dim] = [B, R, 4 * 128 = 512]
        self.rep_dim = 512
        self.gproj = nn.Sequential(
            nn.LayerNorm(GLOBAL_STAT_DIM * 2),
            nn.Linear(GLOBAL_STAT_DIM * 2, d_head // 2),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(self.rep_dim * 3 + d_head // 2, d_head),
            nn.LayerNorm(d_head),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_head, nhead=n_heads, dim_feedforward=d_head * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.cross_cand = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(d_head * 2, d_head),
            nn.LayerNorm(d_head),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_head, len(QUANTILES)),
        )

    def _encode_single_table(self, x_vals: torch.Tensor, is_tgt: torch.Tensor) -> torch.Tensor:
        # x_vals: [B, R, C], is_tgt: [B, R, C] -> returns [B, 512] mean pooled row interaction vector
        B, R, C = x_vals.shape
        # Extract target column values as y_train [B, R] (binary/discrete proxy) and feature columns [B, R, C-1]
        tgt_idx = is_tgt[:, 0, :].argmax(dim=-1)  # [B]
        y_list, X_list = [], []
        for b in range(B):
            ti = int(tgt_idx[b].item())
            yb = (x_vals[b, :, ti] > 0).float()
            cols_keep = [c for c in range(C) if c != ti]
            Xb = x_vals[b, :, cols_keep]
            y_list.append(yb)
            X_list.append(Xb)
        X_feat = torch.stack(X_list, dim=0)  # [B, R, C-1]
        y_tr = torch.stack(y_list, dim=0)    # [B, R]
        with torch.no_grad():
            col_e = self.col_embedder(X_feat, y_tr)  # [B, C-1, R, 128] or [B, R, C-1, 128]
        row_e = self.row_interactor(col_e)           # [B, R, 512]
        return row_e.mean(dim=1)                     # [B, 512]

    def encode_candidates(self, pair_feats: torch.Tensor, global_stats_32: torch.Tensor) -> torch.Tensor:
        # pair_feats: [B, R, C, 7] -> ch0=x_old, ch3=x_new, ch5=is_tgt
        h_before = self._encode_single_table(pair_feats[..., 0], pair_feats[..., 5])
        h_after = self._encode_single_table(pair_feats[..., 3], pair_feats[..., 5])
        h_diff = h_after - h_before
        gs = self.gproj(global_stats_32)
        return self.fuse(torch.cat([h_before, h_after, h_diff, gs], dim=-1))

    def predict_set(self, cand_vecs: torch.Tensor) -> Dict[str, torch.Tensor]:
        ctx = self.cross_cand(cand_vecs.unsqueeze(0)).squeeze(0)
        q_raw = self.head(torch.cat([cand_vecs, ctx], dim=-1))
        q_sorted, _ = torch.sort(q_raw, dim=-1)
        return {"delta_u_quantiles": q_sorted, "delta_u_median": q_sorted[:, 3]}


def run_seed(seed: int):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    col_emb, row_int = _load_pretrained_tabicl_encoders(device)
    model_init = TabICLv2BackboneWorldModel(col_emb, row_int, d_head=384, n_heads=8, dropout=0.1).cpu()
    n_total = count_parameters(model_init)
    n_train = sum(p.numel() for p in model_init.parameters() if p.requires_grad)

    # Pre-adapt on 1,000 grouped synthetic tables from prior_v3_24k_train.npz (fast ~90s on GPU)
    syn = np.load(ROOT / "04_data" / "synthetic" / "prior_v3_24k_train.npz")
    tr_syn = {k: syn[k] for k in ("pair_feats", "global_stats", "table_id", "delta_u")}
    tr_syn["global_stats_32"] = add_within_table_relative_stats(tr_syn["global_stats"], tr_syn["table_id"])
    du_scale = float(max(1e-4, np.std(tr_syn["delta_u"])))

    uniq_tids = np.unique(tr_syn["table_id"])[:800]
    tab_to_idx = {int(t): np.where(tr_syn["table_id"] == t)[0] for t in uniq_tids}

    model_pre = copy.deepcopy(model_init).to(device)
    opt = torch.optim.AdamW([p for p in model_pre.parameters() if p.requires_grad], lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for ep in range(4):
        model_pre.train()
        for tid in rng.permutation(uniq_tids):
            idx = tab_to_idx[int(tid)]
            pf = torch.from_numpy(tr_syn["pair_feats"][idx]).to(device)
            gs = torch.from_numpy(tr_syn["global_stats_32"][idx]).to(device)
            du = torch.from_numpy(tr_syn["delta_u"][idx]).to(device)
            tb = torch.from_numpy(tr_syn["table_id"][idx]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cv = model_pre.encode_candidates(pf, gs)
                out = model_pre.predict_set(cv)
                du_n = du / du_scale
                loss = pinball_loss(out["delta_u_quantiles"], du_n) + 0.8 * within_table_ranking_loss(out["delta_u_median"], du_n, tb) + 0.15 * listnet_loss(out["delta_u_median"], du_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_pre.parameters(), 1.0)
            opt.step()
    model_pre = model_pre.cpu()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Evaluate Zero-Shot and 10-Val-Table Fine-Tuned on GBDT & TabICLv2 (20 Locked Test Tables)
    learner_res = {}
    for learner_name in ["gbdt", "tabiclv2"]:
        val_arr, _ = _load_real_bundle("val", learner_name)
        test_arr, test_recs = _load_real_bundle("test", learner_name)
        val_arr["global_stats_32"] = add_within_table_relative_stats(val_arr["global_stats"], val_arr["table_id"])
        test_arr["global_stats_32"] = add_within_table_relative_stats(test_arr["global_stats"], test_arr["table_id"])
        oulad_mask = np.array([r["table_name"] == "oulad_student" for r in test_recs])

        def _eval_model(m, arr):
            m = m.to(device).eval()
            n = len(arr["delta_u"])
            ym = np.zeros(n, dtype=np.float32)
            with torch.no_grad():
                for tid in np.unique(arr["table_id"]):
                    loc = np.where(arr["table_id"] == tid)[0]
                    cvs = []
                    for s0 in range(0, len(loc), 11):
                        sl = loc[s0 : s0 + 11]
                        pf = torch.from_numpy(arr["pair_feats"][sl]).to(device)
                        gs = torch.from_numpy(arr["global_stats_32"][sl]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            cvs.append(m.encode_candidates(pf, gs))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = m.predict_set(torch.cat(cvs, dim=0))
                    ym[loc] = (out["delta_u_median"].float() * du_scale).cpu().numpy()
            m = m.cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return ym

        # Zero-shot
        zs_p = _eval_model(model_pre, test_arr)
        sp_zs = _per_table_spearman(test_arr["table_id"], test_arr["delta_u"], zs_p)

        # Fine-tune 5 epochs on 10 Val tables
        m_ft = copy.deepcopy(model_pre).to(device)
        opt_ft = torch.optim.AdamW([p for p in m_ft.parameters() if p.requires_grad], lr=8e-5, weight_decay=1e-4)
        v_tids = np.unique(val_arr["table_id"])
        for ep in range(5):
            m_ft.train()
            for tid in rng.permutation(v_tids):
                sub = np.where(val_arr["table_id"] == tid)[0]
                perm_sub = rng.permutation(sub)
                for s0 in range(0, len(perm_sub), 16):
                    sl = perm_sub[s0 : s0 + 16]
                    if len(sl) < 3:
                        continue
                    pf = torch.from_numpy(val_arr["pair_feats"][sl]).to(device)
                    gs = torch.from_numpy(val_arr["global_stats_32"][sl]).to(device)
                    du = torch.from_numpy(val_arr["delta_u"][sl]).to(device)
                    tb = torch.from_numpy(val_arr["table_id"][sl]).to(device)
                    opt_ft.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        cv = m_ft.encode_candidates(pf, gs)
                        out = m_ft.predict_set(cv)
                        du_n = du / du_scale
                        loss = pinball_loss(out["delta_u_quantiles"], du_n) + 0.9 * within_table_ranking_loss(out["delta_u_median"], du_n, tb) + 0.2 * listnet_loss(out["delta_u_median"], du_n)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m_ft.parameters(), 1.0)
                    opt_ft.step()
        m_ft = m_ft.cpu()
        del opt_ft
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ft_p = _eval_model(m_ft, test_arr)
        sp_ft = _per_table_spearman(test_arr["table_id"], test_arr["delta_u"], ft_p)
        sp_oul = _per_table_spearman(test_arr["table_id"][oulad_mask], test_arr["delta_u"][oulad_mask], ft_p[oulad_mask])

        learner_res[learner_name] = {
            "zero_shot_spearman": round(float(np.mean(sp_zs)), 4),
            "val_10table_ft_spearman": round(float(np.mean(sp_ft)), 4),
            "val_10table_ft_help_harm_acc": round(_sign_acc(test_arr["delta_u"], ft_p), 4),
            "oulad_spearman": round(float(np.mean(sp_oul)), 4),
        }
        print(f"[T4-TabICLv2-FT] seed={seed} {learner_name} | ZS={learner_res[learner_name]['zero_shot_spearman']} | FT={learner_res[learner_name]['val_10table_ft_spearman']} (Acc {learner_res[learner_name]['val_10table_ft_help_harm_acc']})", flush=True)

    out_dir = ROOT / "07_results" / "statistics" / "t4_tabiclv2_backbone_ft_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seed_{seed}.json").write_text(json.dumps({
        "seed": seed,
        "total_params": n_total,
        "trainable_params": n_train,
        "wall_time_sec": round(time.time() - t0, 2),
        "learners": learner_res,
    }, indent=2), encoding="utf-8")


def merge():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "t4_tabiclv2_backbone_ft_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "t4_tabiclv2_pretrained_backbone_ft_5seed",
        "stage": "final",
        "backbone": "TabICLv2 (tabicl-classifier-v2-20260212.ckpt: col_embedder + row_interactor)",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    p = ROOT / "07_results" / "statistics" / "t4_tabiclv2_pretrained_backbone_ft_5seed.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "t4_tabiclv2_pretrained_backbone_ft_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[T4-TabICLv2-FT] Merged to", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        run_seed(args.seed)
    elif args.merge:
        merge()


if __name__ == "__main__":
    main()
