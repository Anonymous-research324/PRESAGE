"""
Stage B4 (`wm_v4`) 5-Seed Real-World Evaluation (GBDT + TabICLv2 + 10-Table OOF Split CQR):
Uses `CrossCandidateWorldModelV4` where all 33 candidates of a dirty table are encoded in chunks (keeping VRAM < 2.2 GB)
and then passed TOGETHER through the 2-layer Cross-Candidate Self-Attention head for comparative within-table ranking!
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import GLOBAL_STAT_DIM, within_table_ranking_loss
from build_and_train_wm_v4 import CrossCandidateWorldModelV4, add_within_table_relative_stats, listnet_loss
from decide import (
    ConformalCalibrator,
    compare_greedy_vs_trial_and_error,
    evaluate_abstention_policy,
    select_abstention_threshold,
)
from eval_wm_v3_real_world import _load_real_bundle
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]


def _encode_table_in_chunks(wm, arr, sub_idx, device, learner_id: int, chunk: int = 11, grad: bool = True):
    """Encode all M (~33) candidates of one dirty table in VRAM-safe chunks, returning [M, D] cand_vecs and [M, R, C] cell_logits."""
    vecs, clogs = [], []
    for s0 in range(0, len(sub_idx), chunk):
        sl = sub_idx[s0 : s0 + chunk]
        pf = torch.from_numpy(arr["pair_feats"][sl]).to(device)
        vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
        gs = torch.from_numpy(arr["global_stats_32"][sl]).to(device)
        B = pf.shape[0]
        lid = torch.full((B,), learner_id, dtype=torch.long, device=device)
        mid = torch.full((B,), 2, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cv, cl = wm.encode_candidates(pf, vm, gs, lid, mid)
        vecs.append(cv)
        clogs.append(cl)
    return torch.cat(vecs, dim=0), torch.cat(clogs, dim=0)


def _ft_wm_v4(wm_init, arr, idx, du_scale, device, seed, learner_id: int, epochs: int = 5, lr: float = 6e-5):
    _set_seed(seed)
    wm = copy.deepcopy(wm_init).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=1e-4)
    tids = arr["table_id"][idx]
    uniq_tids = np.unique(tids)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        wm.train()
        for tid in rng.permutation(uniq_tids):
            sub = idx[tids == tid]
            # Train cross-candidate attention on 16-op sub-sets of the same dirty table (keeps peak VRAM < 2.5 GB!)
            perm_sub = rng.permutation(sub)
            for s0 in range(0, len(perm_sub), 16):
                sl = perm_sub[s0 : s0 + 16]
                if len(sl) < 3:
                    continue
                pf = torch.from_numpy(arr["pair_feats"][sl]).to(device)
                vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
                gs = torch.from_numpy(arr["global_stats_32"][sl]).to(device)
                cft = torch.from_numpy(arr["cell_fix_tgt"][sl]).to(device)
                cfm = torch.from_numpy(arr["cell_fix_mask"][sl]).to(device)
                du = torch.from_numpy(arr["delta_u"][sl]).to(device)
                fhd = torch.from_numpy(arr["fix_harm_defined"][sl]).to(device)
                nf = torch.from_numpy(arr["n_fix"][sl]).to(device)
                nh = torch.from_numpy(arr["n_harm"][sl]).to(device)
                tb = torch.from_numpy(arr["table_id"][sl]).to(device)
                B = pf.shape[0]
                lid = torch.full((B,), learner_id, dtype=torch.long, device=device)
                mid = torch.full((B,), 2, dtype=torch.long, device=device)

                opt.zero_grad(set_to_none=True)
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
                    loss = loss_q + 0.9 * loss_rank + 0.2 * loss_list + 0.25 * loss_sign + 0.03 * loss_fh + 0.05 * loss_c
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                opt.step()
    wm = wm.cpu()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wm


def _pred_wm_v4_full_table(wm, du_scale, arr, idx, device, learner_id: int):
    """Inference over all ~33 candidates of each dirty table simultaneously in the Cross-Candidate Attention head!"""
    wm = wm.to(device).eval()
    n = len(idx)
    ym = np.zeros(n, dtype=np.float32)
    q0 = np.zeros(n, dtype=np.float32)
    q6 = np.zeros(n, dtype=np.float32)
    cy, cp = [], []
    tids = arr["table_id"][idx]
    with torch.no_grad():
        for tid in np.unique(tids):
            loc = np.where(tids == tid)[0]
            sub = idx[loc]
            cand_vecs, cell_logits = _encode_table_in_chunks(wm, arr, sub, device, learner_id, chunk=11, grad=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm.predict_from_candidate_set(cand_vecs)
            ym[loc] = (out["delta_u_median"].float() * du_scale).cpu().numpy()
            q0[loc] = (out["delta_u_quantiles"][:, 0].float() * du_scale).cpu().numpy()
            q6[loc] = (out["delta_u_quantiles"][:, 6].float() * du_scale).cpu().numpy()
            cft = arr["cell_fix_tgt"][sub]
            cfm = arr["cell_fix_mask"][sub]
            mc = cfm > 0.5
            if mc.any():
                cy.append(cft[mc])
                cp.append(torch.sigmoid(cell_logits.float()).cpu().numpy()[mc])
    wm = wm.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    auroc = None
    if cy:
        yc, pc = np.concatenate(cy), np.concatenate(cp)
        if len(np.unique(yc)) == 2:
            auroc = float(roc_auc_score(yc, pc))
    return ym, q0, q6, auroc


def eval_seed(seed: int):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v4_stageB4"
    w_state = torch.load(ckpt_dir / f"wm_v4_96k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(w_state["du_scale"])

    wm_base = CrossCandidateWorldModelV4(in_features=7, global_stat_dim=GLOBAL_STAT_DIM * 2, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(w_state["model"])

    learner_results = {}
    for learner_name, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        val_arr, _ = _load_real_bundle("val", learner_name)
        test_arr, test_recs = _load_real_bundle("test", learner_name)
        val_arr["global_stats_32"] = add_within_table_relative_stats(val_arr["global_stats"], val_arr["table_id"])
        test_arr["global_stats_32"] = add_within_table_relative_stats(test_arr["global_stats"], test_arr["table_id"])

        oulad_mask = np.array([r["table_name"] == "oulad_student" for r in test_recs])
        all_te = np.arange(len(test_arr["delta_u"]))
        all_va = np.arange(len(val_arr["delta_u"]))
        tids_te = test_arr["table_id"]
        y_te = test_arr["delta_u"]

        # 1. Zero-shot
        zs_wm, _, _, zs_auroc = _pred_wm_v4_full_table(wm_base, du_scale, test_arr, all_te, device, lid)
        sp_zs_wm = _per_table_spearman(tids_te, y_te, zs_wm)

        # 2. Honest 10-table 5-fold OOF Split CQR calibration (zero test leakage!)
        oof_y, oof_m, oof_lo, oof_hi = [], [], [], []
        for fold in range(5):
            va_tabs = [fold * 2, fold * 2 + 1]
            tr_idx = np.where(~np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            va_idx = np.where(np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            wm_f = _ft_wm_v4(wm_base, val_arr, tr_idx, du_scale, device, seed=seed + fold, learner_id=lid, epochs=5, lr=6e-5)
            ym, ql, qh, _ = _pred_wm_v4_full_table(wm_f, du_scale, val_arr, va_idx, device, lid)
            oof_y.append(val_arr["delta_u"][va_idx])
            oof_m.append(ym)
            oof_lo.append(ql)
            oof_hi.append(qh)
            del wm_f

        oof_y_all = np.concatenate(oof_y)
        oof_m_all = np.concatenate(oof_m)
        oof_lo_all = np.concatenate(oof_lo)
        oof_hi_all = np.concatenate(oof_hi)
        cal = ConformalCalibrator(alpha=0.10)
        q_hat = cal.fit(oof_y_all, oof_lo_all, oof_hi_all)
        oof_lo_cal, _ = cal.predict_interval(oof_lo_all, oof_hi_all)
        tau_harm = select_abstention_threshold(oof_y_all, oof_lo_cal, oof_m_all, min_coverage=0.70)

        # 3. Final 10-val-table FT & evaluation on 20 locked test tables
        wm_ft = _ft_wm_v4(wm_base, val_arr, all_va, du_scale, device, seed=seed, learner_id=lid, epochs=5, lr=6e-5)
        yt_wm, qt_lo, qt_hi, ft_auroc = _pred_wm_v4_full_table(wm_ft, du_scale, test_arr, all_te, device, lid)
        qt_lo_cal, _ = cal.predict_interval(qt_lo, qt_hi)

        sp_wm = _per_table_spearman(tids_te, y_te, yt_wm)
        sp_dval = _per_table_spearman(tids_te, y_te, test_arr["delta_u_dirty_val"])
        sp_sim = _per_table_spearman(tids_te, y_te, test_arr["profile_sim_scores"])
        sp_oulad = _per_table_spearman(tids_te[oulad_mask], y_te[oulad_mask], yt_wm[oulad_mask])

        pi90_raw = float(np.mean((y_te >= qt_lo) & (y_te <= qt_hi)))
        pi90_cal = cal.empirical_coverage(y_te, qt_lo, qt_hi)
        abst_res = evaluate_abstention_policy(y_te, qt_lo_cal, tau_harm)
        dec_curves = compare_greedy_vs_trial_and_error(
            tids_te, y_te, yt_wm, qt_lo_cal, test_arr["delta_u_dirty_val"], tau_harm, budgets=[1, 2, 3, 5, 10, 15, 33]
        )

        learner_results[learner_name] = {
            "zero_shot": {
                "wm_spearman_mean": round(float(np.mean(sp_zs_wm)), 4),
                "wm_help_harm_acc": round(_sign_acc(y_te, zs_wm), 4),
                "wm_cell_pfix_auroc": None if zs_auroc is None else round(zs_auroc, 4),
            },
            "val_10table_ft": {
                "wm_spearman_mean": round(float(np.mean(sp_wm)), 4),
                "wm_help_harm_acc": round(_sign_acc(y_te, yt_wm), 4),
                "wm_cell_pfix_auroc": None if ft_auroc is None else round(ft_auroc, 4),
                "dirty_val_spearman_mean": round(float(np.mean(sp_dval)), 4),
                "profile_sim_spearman_mean": round(float(np.mean(sp_sim)), 4),
                "p_wm_gt_dirty_val": round(_paired_p(sp_wm, sp_dval), 6),
                "p_wm_gt_profile_sim": round(_paired_p(sp_wm, sp_sim), 6),
                "oulad_wm_spearman": round(float(np.mean(sp_oulad)), 4),
                "oulad_wm_help_harm_acc": round(_sign_acc(y_te[oulad_mask], yt_wm[oulad_mask]), 4),
            },
            "calibration_and_decision": {
                "q_hat": round(float(q_hat), 6),
                "tau_harm": round(float(tau_harm), 6),
                "raw_pi90_coverage": round(pi90_raw, 4),
                "calibrated_pi90_coverage": round(pi90_cal, 4),
                "pi90_in_target_85_95": bool(0.85 <= pi90_cal <= 0.95),
                "abstention": abst_res,
                "decision_curves": dec_curves,
            },
        }
        print(
            f"[WM-v4-Real] seed={seed} learner={learner_name} | ZS={learner_results[learner_name]['zero_shot']['wm_spearman_mean']} "
            f"| FT={learner_results[learner_name]['val_10table_ft']['wm_spearman_mean']} (Acc {learner_results[learner_name]['val_10table_ft']['wm_help_harm_acc']}) "
            f"| PI90_cal={pi90_cal:.4f} | harm_red={abst_res['harm_rate_reduction']:.4f} "
            f"| B10_gain={dec_curves['budgets']['10']['wm_mean_gain']:+.5f}",
            flush=True,
        )

    out_dir = ROOT / "07_results" / "statistics" / "wm_v4_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "learners": learner_results}
    (out_dir / f"seed_{seed}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_all():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "wm_v4_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "wm_v4_stageB4_96k_complete_5seed",
        "stage": "final",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    out_p = ROOT / "07_results" / "statistics" / "wm_v4_stageB4_96k_complete_5seed.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "wm_v4_stageB4_96k_complete_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[WM-v4] Merged 5-seed results to", out_p, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.eval_seed is not None:
        eval_seed(args.eval_seed)
    elif args.merge:
        merge_all()


if __name__ == "__main__":
    main()
