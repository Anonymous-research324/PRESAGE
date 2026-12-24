"""
T4 Consequence Prediction World Model & Table-to-Metric Diff Control.

Faithful Stage-A implementation of Taskbook Section 5.4:
- Alternating Column-wise and Row-wise Attention Tabular Transformer.
- Paired World Model outputs: delta_u quantiles, log(1+n_fix), log(1+n_harm), per-cell p_fix logits.
- Table-to-Metric Diff control: identical backbone, predicts u(D) and u(D') separately, takes difference.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


class AxialTabularBlock(nn.Module):
    """Alternating Column-wise (across features per row) and Row-wise (across rows per feature) attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.col_norm = nn.LayerNorm(d_model)
        self.col_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.row_norm = nn.LayerNorm(d_model)
        self.row_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, R, C, D]
        B, R, C, D = x.shape

        # 1. Column-wise attention (within each row, across C columns)
        h = self.col_norm(x).reshape(B * R, C, D)
        h_attn, _ = self.col_attn(h, h, h, need_weights=False)
        x = x + h_attn.reshape(B, R, C, D)

        # 2. Row-wise attention (within each column, across R rows)
        h = self.row_norm(x).permute(0, 2, 1, 3).reshape(B * C, R, D)
        h_attn, _ = self.row_attn(h, h, h, need_weights=False)
        x = x + h_attn.reshape(B, C, R, D).permute(0, 2, 1, 3)

        # 3. Feed-forward
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TabularConsequenceWorldModel(nn.Module):
    """Paired World Model: reads (D, D', change_log) cell representation -> consequence distribution."""

    def __init__(
        self,
        in_features: int = 7,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        n_learners: int = 2,
        n_metrics: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.cell_embed = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.learner_embed = nn.Embedding(n_learners, d_model)
        self.metric_embed = nn.Embedding(n_metrics, d_model)
        self.blocks = nn.ModuleList([AxialTabularBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

        # Global pooling combines valid mean + modified-cell mean + task condition
        self.delta_u_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(QUANTILES)),
        )
        self.fix_harm_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),  # log(1 + n_fix), log(1 + n_harm)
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
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # pair_feats: [B, R, C, 7], valid_mask: [B, R, C]
        cond = self.learner_embed(learner_id) + self.metric_embed(metric_id)  # [B, D]
        h = self.cell_embed(pair_feats) + cond[:, None, None, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)

        # Global mean over valid cells
        vm = valid_mask.unsqueeze(-1)
        g_mean = (h * vm).sum(dim=(1, 2)) / vm.sum(dim=(1, 2)).clamp(min=1.0)

        # Modified + deleted cell mean (channels 2=is_modified, 6=row_deleted)
        act_mask = ((pair_feats[..., 2] > 0.5) | (pair_feats[..., 6] > 0.5)).float() * valid_mask
        am = act_mask.unsqueeze(-1)
        mod_mean = (h * am).sum(dim=(1, 2)) / am.sum(dim=(1, 2)).clamp(min=1.0)

        pooled = torch.cat([g_mean, mod_mean], dim=-1)
        q_raw = self.delta_u_head(pooled)
        # Enforce non-crossing quantiles via cumulative softplus increments around median
        q_sorted, _ = torch.sort(q_raw, dim=-1)

        fh_pred = F.softplus(self.fix_harm_head(pooled))
        cell_logits = self.cell_fix_head(h).squeeze(-1)

        return {
            "delta_u_quantiles": q_sorted,
            "delta_u_median": q_sorted[:, 3],
            "delta_u_pi90_width": q_sorted[:, 6] - q_sorted[:, 0],
            "log_n_fix": fh_pred[:, 0],
            "log_n_harm": fh_pred[:, 1],
            "cell_fix_logits": cell_logits,
        }


class TableToMetricDiffModel(nn.Module):
    """Mandatory Control (Taskbook 5.4): identical backbone predicting u(D) separately, then u(D') - u(D)."""

    def __init__(
        self,
        in_features: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        n_learners: int = 2,
        n_metrics: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cell_embed = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.learner_embed = nn.Embedding(n_learners, d_model)
        self.metric_embed = nn.Embedding(n_metrics, d_model)
        self.blocks = nn.ModuleList([AxialTabularBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.metric_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward_single(
        self,
        table_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.learner_embed(learner_id) + self.metric_embed(metric_id)
        h = self.cell_embed(table_feats) + cond[:, None, None, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        vm = valid_mask.unsqueeze(-1)
        g_mean = (h * vm).sum(dim=(1, 2)) / vm.sum(dim=(1, 2)).clamp(min=1.0)
        return self.metric_head(g_mean).squeeze(-1)

    def forward(
        self,
        before_feats: torch.Tensor,
        before_mask: torch.Tensor,
        after_feats: torch.Tensor,
        after_mask: torch.Tensor,
        learner_id: torch.Tensor,
        metric_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_before_hat = self.forward_single(before_feats, before_mask, learner_id, metric_id)
        u_after_hat = self.forward_single(after_feats, after_mask, learner_id, metric_id)
        return u_before_hat, u_after_hat, u_after_hat - u_before_hat


def pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles=QUANTILES) -> torch.Tensor:
    q = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).unsqueeze(0)
    err = target.unsqueeze(-1) - preds
    return torch.maximum(q * err, (q - 1.0) * err).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
