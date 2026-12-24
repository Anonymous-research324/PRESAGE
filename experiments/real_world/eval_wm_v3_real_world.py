"""
Stage B Performance Attack (`wm_v3`) Real-World Evaluation & 10-Table OOF Conformal Calibration:
1. `--prep-gstats`: Extracts the 16-dim full-table diff summary (`extract_global_diff_stats`, NO op names)
   for all 10 Val tables (990 ops) and 20 Locked Test tables (1,976 ops) in 16-CPU parallel and caches them.
2. `--eval-seed <seed>`:
   - Loads `wm_v3_24k_seed<seed>.pt` and `diff_v3_24k_seed<seed>.pt`.
   - Zero-shot evaluation on 20 locked test tables.
   - Validation-only 5-fold CV (10 val tables) with grouped within-table pairwise ranking fine-tuning (4 epochs, lr=5e-5)
     to obtain honest Out-of-Fold Split CQR quantile `q_hat` and abstention threshold `tau_harm` (zero test leakage!).
   - Fine-tunes final model on all 10 val tables using the exact val-CV hyperparams (4 epochs, lr=5e-5, grouped ranking + pinball).
   - Evaluates on 20 locked test tables (incl. separate OULAD row), PI90 coverage (target 85%-95%), harm rate reduction,
     and greedy+abstention vs trial-and-error vs oracle budget curves — for BOTH GBDT and TabICLv2!
3. `--merge`: Merges all 5 seeds into `07_results/statistics/wm_v3_protocol_v2_5seed.json`.
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_code"))
sys.path.insert(0, str(ROOT / "05_experiments" / "synthetic"))
sys.path.insert(0, str(ROOT / "05_experiments" / "real_world"))

from build_and_train_wm_v3 import (
    GLOBAL_STAT_DIM,
    RankingWorldModelV3,
    extract_global_diff_stats,
    within_table_ranking_loss,
)
from decide import (
    ConformalCalibrator,
    compare_greedy_vs_trial_and_error,
    evaluate_abstention_policy,
    select_abstention_threshold,
)
from ops import apply_operation
from prior.build_t5_benchmark import T5_ERROR_CONFIGS, _enumerate_30plus_candidates, deterministic_table_seed
from prior.generator import inject_errors
from run_tabiclv2_downstream import _load_tabicl_arrays
from train_and_eval_gate1 import _git_commit, _paired_p, _per_table_spearman, _set_seed, _sign_acc
from wm.model import TableToMetricDiffModel, pinball_loss

SEEDS = [42, 1024, 2025, 3407, 7777]


def _extract_gstats_one_table(args: Tuple[Dict[str, Any], str, int]) -> np.ndarray:
    t_entry, csv_dir_str, base_seed = args
    csv_dir = Path(csv_dir_str)
    tname = t_entry["table_name"]
    target_col = t_entry["target_col"]
    csv_path = (ROOT / "04_data" / "oulad" / "oulad_student_table.csv") if tname == "oulad_student" else (csv_dir / f"{tname}.csv")
    df = pd.read_csv(csv_path).dropna(subset=[target_col]).reset_index(drop=True)
    if len(df) > 5000:
        df, _ = train_test_split(df, train_size=5000, random_state=base_seed, stratify=df[target_col])
        df = df.reset_index(drop=True)
    df_tr_clean, _ = train_test_split(df, test_size=0.2, random_state=base_seed, stratify=df[target_col])
    df_tr_clean = df_tr_clean.reset_index(drop=True)

    col_types = {
        c: ("target" if c == target_col else ("num" if pd.api.types.is_numeric_dtype(df[c]) else "cat"))
        for c in df.columns
    }
    meta = {"col_types": col_types, "fd_pair": None, "target_col": target_col}
    rec_ok = {(r["error_config"], r["candidate_id"]) for r in t_entry["records"] if r.get("status") == "ok"}

    glist = []
    for c_idx, cfg in enumerate(T5_ERROR_CONFIGS):
        rng = np.random.default_rng(base_seed + c_idx * 97 + deterministic_table_seed(tname))
        df_dirty = df_tr_clean.copy(deep=True)
        for et, rate in cfg["errors"]:
            df_dirty, _ = inject_errors(df_dirty, meta, et, rng, rate=rate)
        ev_seed = base_seed + c_idx * 13
        cands = _enumerate_30plus_candidates(df_dirty, target_col, ev_seed)
        for op_idx, (op_name, params) in enumerate(cands):
            if (cfg["name"], op_idx) not in rec_ok:
                continue
            gt_o8 = df_tr_clean if op_name == "O8_human_verify_k" else None
            res = apply_operation(df_dirty, op_name, params=params, ground_truth=gt_o8)
            glist.append(extract_global_diff_stats(df_dirty, res.df_new, res.change_log, target_col))
    return np.stack(glist, axis=0)


def prep_gstats():
    t0 = time.time()
    proc = ROOT / "04_data" / "processed"
    cc18 = ROOT / "04_data" / "openml_cc18"
    ctx = mp.get_context("spawn")
    for split, jname in [("val", "t5_val_benchmark.json"), ("test", "t5_test_benchmark_LOCKED.json")]:
        data = json.loads((proc / jname).read_text(encoding="utf-8"))
        jobs = [(e, str(cc18), 42) for e in data]
        with ProcessPoolExecutor(max_workers=min(16, len(jobs)), mp_context=ctx) as ex:
            outs = list(ex.map(_extract_gstats_one_table, jobs))
        gstats = np.concatenate(outs, axis=0)
        out_p = proc / f"t5_gstats_{split}.npy"
        np.save(out_p, gstats)
        print(f"[WM-v3-Prep] Saved {out_p.name}: shape={gstats.shape}", flush=True)
    print(f"[WM-v3-Prep] Done in {time.time()-t0:.1f}s.", flush=True)


def _load_real_bundle(split: str, learner: str):
    proc = ROOT / "04_data" / "processed"
    if learner == "gbdt":
        z = np.load(proc / f"t5_smart_{split}_cache.npz")
        arr = {k: z[k].copy() for k in z.files}
        recs = json.loads((proc / f"t5_smart_{split}_cache.recs.json").read_text(encoding="utf-8"))
    else:
        arr, recs = _load_tabicl_arrays(split)
    arr["global_stats"] = np.load(proc / f"t5_gstats_{split}.npy")
    assert len(arr["global_stats"]) == len(arr["delta_u"])
    return arr, recs


def _ft_wm_v3_grouped(wm_init, arr, idx, du_scale, device, seed, learner_id: int, epochs: int = 4, lr: float = 5e-5):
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
            # Split 33 ops of one dirty table into 2 chunks of ~16 ops to keep VRAM < 2.2 GB while preserving ranking pairs
            perm_sub = rng.permutation(sub)
            for s0 in range(0, len(perm_sub), 16):
                sl = perm_sub[s0 : s0 + 16]
                if len(sl) < 2:
                    continue
                pf = torch.from_numpy(arr["pair_feats"][sl]).to(device)
                vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
                gs = torch.from_numpy(arr["global_stats"][sl]).to(device)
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
                    loss = loss_q + 0.8 * loss_rank + 0.25 * loss_sign + 0.03 * loss_fh + 0.05 * loss_c
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                opt.step()
    wm = wm.cpu()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wm


def _ft_diff_v3(diff_init, arr, idx, device, seed, learner_id: int, epochs: int = 4, lr: float = 5e-5):
    _set_seed(seed)
    diff_m = copy.deepcopy(diff_init).to(device)
    opt = torch.optim.AdamW(diff_m.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        diff_m.train()
        perm = rng.permutation(idx)
        for s0 in range(0, len(perm), 8):
            sl = perm[s0 : s0 + 8]
            bf = torch.from_numpy(arr["before_feats"][sl]).to(device)
            af = torch.from_numpy(arr["after_feats"][sl]).to(device)
            vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
            av = torch.from_numpy(arr["after_valid"][sl]).to(device)
            ub = torch.from_numpy(arr["u_before"][sl]).to(device)
            ua = torch.from_numpy(arr["u_after"][sl]).to(device)
            B = bf.shape[0]
            lid = torch.full((B,), learner_id, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ub_h, ua_h, _ = diff_m(bf, vm, af, av, lid, mid)
                loss = F.smooth_l1_loss(ub_h, ub) + F.smooth_l1_loss(ua_h, ua)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(diff_m.parameters(), 1.0)
            opt.step()
    diff_m = diff_m.cpu()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return diff_m


def _pred_wm_v3(wm, du_scale, arr, idx, device, learner_id: int):
    wm = wm.to(device).eval()
    ym, q0, q6, cy, cp = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(idx), 16):
            sl = idx[i : i + 16]
            pf = torch.from_numpy(arr["pair_feats"][sl]).to(device)
            vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
            gs = torch.from_numpy(arr["global_stats"][sl]).to(device)
            cft = torch.from_numpy(arr["cell_fix_tgt"][sl]).to(device)
            cfm = torch.from_numpy(arr["cell_fix_mask"][sl]).to(device)
            B = pf.shape[0]
            lid = torch.full((B,), learner_id, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wm(pf, vm, gs, lid, mid)
            ym.append((out["delta_u_median"].float() * du_scale).cpu().numpy())
            q0.append((out["delta_u_quantiles"][:, 0].float() * du_scale).cpu().numpy())
            q6.append((out["delta_u_quantiles"][:, 6].float() * du_scale).cpu().numpy())
            mc = cfm > 0.5
            if mc.any():
                cy.append(cft[mc].float().cpu().numpy())
                cp.append(torch.sigmoid(out["cell_fix_logits"][mc]).float().cpu().numpy())
    wm = wm.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    auroc = None
    if cy:
        y_c, p_c = np.concatenate(cy), np.concatenate(cp)
        if len(np.unique(y_c)) == 2:
            auroc = float(roc_auc_score(y_c, p_c))
    return np.concatenate(ym), np.concatenate(q0), np.concatenate(q6), auroc


def _pred_diff_v3(diff_m, arr, idx, device, learner_id: int):
    diff_m = diff_m.to(device).eval()
    yd = []
    with torch.no_grad():
        for i in range(0, len(idx), 16):
            sl = idx[i : i + 16]
            bf = torch.from_numpy(arr["before_feats"][sl]).to(device)
            af = torch.from_numpy(arr["after_feats"][sl]).to(device)
            vm = torch.from_numpy(arr["valid_mask"][sl]).to(device)
            av = torch.from_numpy(arr["after_valid"][sl]).to(device)
            B = bf.shape[0]
            lid = torch.full((B,), learner_id, dtype=torch.long, device=device)
            mid = torch.full((B,), 2, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, du_d = diff_m(bf, vm, af, av, lid, mid)
            yd.append(du_d.float().cpu().numpy())
    diff_m = diff_m.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(yd)


def eval_seed(seed: int):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "06_checkpoints" / "wm_v3_stageB3"
    w_state = torch.load(ckpt_dir / f"wm_v3_24k_seed{seed}.pt", map_location="cpu", weights_only=False)
    d_state = torch.load(ckpt_dir / f"diff_v3_24k_seed{seed}.pt", map_location="cpu", weights_only=False)
    du_scale = float(w_state["du_scale"])

    wm_base = RankingWorldModelV3(in_features=7, global_stat_dim=GLOBAL_STAT_DIM, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    wm_base.load_state_dict(w_state["model"])
    diff_base = TableToMetricDiffModel(in_features=3, d_model=384, n_heads=8, n_layers=6, dropout=0.1)
    diff_base.load_state_dict(d_state["model"])

    learner_results = {}
    for learner_name, lid in [("gbdt", 0), ("tabiclv2", 1)]:
        val_arr, _ = _load_real_bundle("val", learner_name)
        test_arr, test_recs = _load_real_bundle("test", learner_name)
        oulad_mask = np.array([r["table_name"] == "oulad_student" for r in test_recs])
        all_te = np.arange(len(test_arr["delta_u"]))
        all_va = np.arange(len(val_arr["delta_u"]))
        tids_te = test_arr["table_id"]
        y_te = test_arr["delta_u"]

        # 1. Zero-shot on 20 locked test tables
        zs_wm, _, _, zs_auroc = _pred_wm_v3(wm_base, du_scale, test_arr, all_te, device, lid)
        zs_diff = _pred_diff_v3(diff_base, test_arr, all_te, device, lid)
        sp_zs_wm = _per_table_spearman(tids_te, y_te, zs_wm)
        sp_zs_diff = _per_table_spearman(tids_te, y_te, zs_diff)

        # 2. Honest 10-table 5-fold Out-of-Fold Split CQR calibration (zero test leakage!)
        oof_y, oof_m, oof_lo, oof_hi = [], [], [], []
        for fold in range(5):
            va_tabs = [fold * 2, fold * 2 + 1]
            tr_idx = np.where(~np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            va_idx = np.where(np.isin(val_arr["raw_table_idx"], va_tabs))[0]
            wm_f = _ft_wm_v3_grouped(wm_base, val_arr, tr_idx, du_scale, device, seed=seed + fold, learner_id=lid, epochs=4, lr=5e-5)
            ym, ql, qh, _ = _pred_wm_v3(wm_f, du_scale, val_arr, va_idx, device, lid)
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

        # 3. Final 10-val-table fine-tuning (4 epochs, lr=5e-5) & single evaluation on 20 locked test tables
        wm_ft = _ft_wm_v3_grouped(wm_base, val_arr, all_va, du_scale, device, seed=seed, learner_id=lid, epochs=4, lr=5e-5)
        diff_ft = _ft_diff_v3(diff_base, val_arr, all_va, device, seed=seed, learner_id=lid, epochs=4, lr=5e-5)

        yt_wm, qt_lo, qt_hi, ft_auroc = _pred_wm_v3(wm_ft, du_scale, test_arr, all_te, device, lid)
        yt_diff = _pred_diff_v3(diff_ft, test_arr, all_te, device, lid)
        qt_lo_cal, _ = cal.predict_interval(qt_lo, qt_hi)

        sp_wm = _per_table_spearman(tids_te, y_te, yt_wm)
        sp_diff = _per_table_spearman(tids_te, y_te, yt_diff)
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
                "diff_spearman_mean": round(float(np.mean(sp_zs_diff)), 4),
                "p_wm_gt_diff": round(_paired_p(sp_zs_wm, sp_zs_diff), 6),
            },
            "val_10table_ft": {
                "wm_spearman_mean": round(float(np.mean(sp_wm)), 4),
                "wm_help_harm_acc": round(_sign_acc(y_te, yt_wm), 4),
                "wm_cell_pfix_auroc": None if ft_auroc is None else round(ft_auroc, 4),
                "diff_spearman_mean": round(float(np.mean(sp_diff)), 4),
                "diff_help_harm_acc": round(_sign_acc(y_te, yt_diff), 4),
                "dirty_val_spearman_mean": round(float(np.mean(sp_dval)), 4),
                "dirty_val_help_harm_acc": round(_sign_acc(y_te, test_arr["delta_u_dirty_val"]), 4),
                "profile_sim_spearman_mean": round(float(np.mean(sp_sim)), 4),
                "p_wm_gt_diff": round(_paired_p(sp_wm, sp_diff), 6),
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
            f"[WM-v3-Real] seed={seed} learner={learner_name} | ZS={learner_results[learner_name]['zero_shot']['wm_spearman_mean']} "
            f"| FT={learner_results[learner_name]['val_10table_ft']['wm_spearman_mean']} (Acc {learner_results[learner_name]['val_10table_ft']['wm_help_harm_acc']}) "
            f"vs Diff={learner_results[learner_name]['val_10table_ft']['diff_spearman_mean']} (p={learner_results[learner_name]['val_10table_ft']['p_wm_gt_diff']}) "
            f"| PI90_cal={pi90_cal:.4f} | harm_red={abst_res['harm_rate_reduction']:.4f}",
            flush=True,
        )

    out_dir = ROOT / "07_results" / "statistics" / "wm_v3_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"seed": seed, "wall_time_sec": round(time.time() - t0, 2), "learners": learner_results}
    (out_dir / f"seed_{seed}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_all():
    proto = json.loads((ROOT / "confirmed_experiment_protocol.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "07_results" / "statistics" / "wm_v3_seeds"
    per_seed = [json.loads((out_dir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    out = {
        "run_id": "wm_v3_stageB3_complete_5seed",
        "stage": "final",
        "protocol_sha256": proto["sha256"],
        "git_commit": _git_commit(),
        "n_seeds": len(per_seed),
        "per_seed": per_seed,
    }
    out_p = ROOT / "07_results" / "statistics" / "wm_v3_stageB3_complete_5seed.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "10_logs" / "wm_v3_stageB3_complete_5seed.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[WM-v3] Merged 5-seed results to", out_p, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prep-gstats", action="store_true")
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.prep_gstats:
        prep_gstats()
    elif args.eval_seed is not None:
        eval_seed(args.eval_seed)
    elif args.merge:
        merge_all()


if __name__ == "__main__":
    main()
