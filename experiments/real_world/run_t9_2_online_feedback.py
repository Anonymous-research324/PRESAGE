"""
T9-2 Bonus Experiment: In-Context Online Feedback (`run_t9_2_online_feedback.py`)
Taskbook Section 7 T9-2:
"After executing a few real operations, append the observed outcomes to the model's context
and test whether subsequent consequence rollout predictions become more accurate."

Design (strictly zero test-label leakage):
- Starts from the trained 5-seed `CrossCandidateWorldModelV4` (`wm_v4_96k_seed<seed>.pt`).
- Adds a lightweight `feedback_embed` MLP that encodes `(cand_vec, is_observed, observed_delta_u_norm)`
  into the Cross-Candidate Self-Attention sequence.
- Trains on the 10 Validation tables by randomly revealing `k in {0, 1, 2, 3, 5}` executed operations per dirty table
  (masked so loss is computed ONLY on the remaining unexecuted candidates!).
- Evaluates on the 20 Locked Test tables across `k = 0, 1, 2, 3, 5` observed steps:
  1. `true_feedback`: revealing real observed Delta_u of the k executed ops (e.g. post-execution feedback / online validation).
  2. `dirty_val_feedback`: revealing only dirty-val observed Delta_u of the k executed ops (realistic no-clean-test setting!).
  Evaluates BOTH GBDT and TabICLv2 across all 5 seeds `[42, 1024, 2025, 3407, 7777]`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, within_table_ranking_loss
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats, listnet_loss
from eval_wm_v3_real_world import _load_real_bundle
from eval_wm_v4_real_world import _encode_table_in_chunks
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]
K_VALUES = [0, 1, 2, 3, 5]


class OnlineFeedbackWorldModel(nn.Module):
    """Wraps CrossCandidateWorldModelV4 with an in-context feedback token adapter."""

    def __init__(self, base_wm: CrossCandidateWorldModelV4):
        super().__init__()
        self.base_wm = base_wm
        d = base_wm.d_model
        # Maps [is_observed (1), obs_du_norm (1), obs_sign (1)] -> additive context shift in d_model space
        self.feedback_adapter = nn.Sequential(
            nn.Linear(3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        # Zero-init last layer so k=0 starts identically to base_wm!
        nn.init.zeros_(self.feedback_adapter[-1].weight)
        nn.init.zeros_(self.feedback_adapter[-1].bias)

    def forward_set_with_feedback(
        self,
        cand_vecs: torch.Tensor,
        obs_mask: torch.Tensor,
        obs_du_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # obs_mask: [M] float {0, 1}; obs_du_norm: [M] float (0 where unobserved)
        obs_sign = torch.tanh(obs_du_norm * 2.0) * obs_mask
        fb_in = torch.stack([obs_mask, obs_du_norm * obs_mask, obs_sign], dim=-1)  # [M, 3]
        enriched = cand_vecs + self.feedback_adapter(fb_in)
        return self.base_wm.predict_from_candidate_set(enriched)


def _precompute_table_cand_vecs(wm_base, arr, device, learner_id: int) -> Dict[int, Dict[str, np.ndarray]]:
    """Freeze cell backbone and precompute [M, D] candidate vectors for each dirty table (fast & exact)."""
    wm_base = wm_base.to(device).eval()
    tids = arr["table_id"]
    out = {}
    with torch.no_grad():
        for tid in np.unique(tids):
            sub = np.where(tids == tid)[0]
            cv, _ = _encode_table_in_chunks(wm_base, arr, sub, device, learner_id, chunk=11, grad=False)
            out[int(tid)] = {
                "cand_vecs": cv.float().cpu().numpy(),
                "delta_u": arr["delta_u"][sub].astype(np.float32),
                "delta_u_dirty_val": arr["delta_u_dirty_val"][sub].astype(np.float32),
            }
    wm_base = wm_base.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def eval_seed(seed: int):
    t0 = time.time()
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(ckpt["du_scale"])

    wm_base = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(ckpt["model"])

    learner_out = {}
    for learner_name, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        val_arr, _ = _load_real_bundle("val", learner_name)
        test_arr, _ = _load_real_bundle("test", learner_name)
        val_arr["global_stats_32"] = add_within_table_relative_stats(val_arr["global_stats"], val_arr["table_id"])
        test_arr["global_stats_32"] = add_within_table_relative_stats(test_arr["global_stats"], test_arr["table_id"])

        val_tabs = _precompute_table_cand_vecs(wm_base, val_arr, device, lid)
        test_tabs = _precompute_table_cand_vecs(wm_base, test_arr, device, lid)

        model = OnlineFeedbackWorldModel(copy.deepcopy(wm_base)).to(device)
        # Train only the cross-candidate attention, delta_u_head, and feedback_adapter on 10 val tables
        train_params = list(model.feedback_adapter.parameters()) + list(model.base_wm.cross_cand_attn.parameters()) + list(model.base_wm.delta_u_head.parameters())
        opt = torch.optim.AdamW(train_params, lr=2e-4, weight_decay=1e-4)

        rng = np.random.default_rng(seed)
        val_tids = sorted(val_tabs.keys())
        for ep in range(25):
            model.train()
            for tid in rng.permutation(val_tids):
                td = val_tabs[int(tid)]
                cv = torch.from_numpy(td["cand_vecs"]).to(device)
                du = torch.from_numpy(td["delta_u"]).to(device)
                du_dv = torch.from_numpy(td["delta_u_dirty_val"]).to(device)
                M = len(du)
                k = int(rng.choice(K_VALUES))
                obs_idx = rng.choice(M, size=min(k, M - 3), replace=False) if k > 0 else np.array([], dtype=int)
                obs_mask = torch.zeros(M, device=device)
                if len(obs_idx) > 0:
                    obs_mask[obs_idx] = 1.0
                # Mix true & dirty-val feedback during training so adapter generalizes to both
                obs_source = du if rng.random() < 0.7 else du_dv
                obs_du_norm = (obs_source / du_scale) * obs_mask

                opt.zero_grad(set_to_none=True)
                out = model.forward_set_with_feedback(cv, obs_mask, obs_du_norm)
                unobs = obs_mask < 0.5
                du_norm = du / du_scale
                loss_q = pinball_loss(out["delta_u_quantiles"][unobs], du_norm[unobs])
                t_dummy = torch.zeros(int(unobs.sum()), dtype=torch.long, device=device)
                loss_r = within_table_ranking_loss(out["delta_u_median"][unobs], du_norm[unobs], t_dummy)
                loss_l = listnet_loss(out["delta_u_median"][unobs], du_norm[unobs], temp=1.0)
                loss = loss_q + 0.9 * loss_r + 0.2 * loss_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()

        # Evaluate on 20 locked test tables for k = 0, 1, 2, 3, 5 under BOTH true_feedback and dirty_val_feedback
        model.eval()
        test_tids = sorted(test_tabs.keys())
        mode_res = {}
        for fb_mode in ["true_feedback", "dirty_val_feedback"]:
            k_res = {}
            sp_k0 = None
            for k in K_VALUES:
                all_tid, all_y, all_pred = [], [], []
                eval_rng = np.random.default_rng(seed * 100 + k)
                with torch.no_grad():
                    for tid in test_tids:
                        td = test_tabs[int(tid)]
                        cv = torch.from_numpy(td["cand_vecs"]).to(device)
                        du = torch.from_numpy(td["delta_u"]).to(device)
                        du_obs = du if fb_mode == "true_feedback" else torch.from_numpy(td["delta_u_dirty_val"]).to(device)
                        M = len(du)
                        # Always evaluate on the same held-out subset or remaining M-k candidates
                        # Use deterministic permutation per table so k=0..5 reveal progressively more executed steps!
                        perm = np.random.default_rng(tid * 31 + seed).permutation(M)
                        obs_idx = perm[:k]
                        eval_idx = perm[max(K_VALUES):]  # fixed evaluation set of M-5 candidates across ALL k for 100% fair comparison!

                        obs_mask = torch.zeros(M, device=device)
                        if k > 0:
                            obs_mask[obs_idx] = 1.0
                        obs_du_norm = (du_obs / du_scale) * obs_mask
                        out = model.forward_set_with_feedback(cv, obs_mask, obs_du_norm)
                        pred = (out["delta_u_median"].float() * du_scale).cpu().numpy()

                        all_tid.append(np.full(len(eval_idx), tid, dtype=np.int32))
                        all_y.append(td["delta_u"][eval_idx])
                        all_pred.append(pred[eval_idx])

                t_arr = np.concatenate(all_tid)
                y_arr = np.concatenate(all_y)
                p_arr = np.concatenate(all_pred)
                sp_list = _per_table_spearman(t_arr, y_arr, p_arr)
                if k == 0:
                    sp_k0 = sp_list
                k_res[f"k={k}"] = {
                    "spearman_mean": round(float(np.mean(sp_list)), 4),
                    "help_harm_acc": round(_sign_acc(y_arr, p_arr), 4),
                    "mae": round(float(np.mean(np.abs(y_arr - p_arr))), 6),
                    "p_gt_k0": None if k == 0 else round(_paired_p(sp_list, sp_k0), 6),
                }
            mode_res[fb_mode] = k_res
        learner_out[learner_name] = mode_res
        print(
            f"[T9-2] seed={seed} {learner_name} | true_fb: k0={mode_res['true_feedback']['k=0']['spearman_mean']} -> "
            f"k3={mode_res['true_feedback']['k=3']['spearman_mean']} -> k5={mode_res['true_feedback']['k=5']['spearman_mean']} "
            f"| dirty_fb: k5={mode_res['dirty_val_feedback']['k=5']['spearman_mean']}",
            flush=True,
        )

    out_dir = ROOT / "07_results" / "statistics" / "t9_2_online_feedback_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"seed_{seed}.json").write_text(json.dumps({"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "learners": learner_out}, indent=2), encoding="utf-8")


def merge():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "t9_2_online_feedback_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "t9_2_online_feedback_5seed",
        "stage": "bonus_t9",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    p = ROOT / "07_results" / "statistics" / "t9_2_online_feedback_5seed.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "t9_2_online_feedback_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[T9-2] Merged to", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.seed is not None:
        eval_seed(args.seed)
    elif args.merge:
        merge()


if __name__ == "__main__":
    main()
