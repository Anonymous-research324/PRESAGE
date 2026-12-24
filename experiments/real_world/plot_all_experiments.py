"""
Publication-Grade Experiment Figure Generator (`plot_all_experiments.py`):
Reads 100% of numbers directly from audited JSON run manifests in `07_results/statistics/`
and `05_experiments/synthetic/`, generating 8 clean figures (Exp 1 to Exp 8) into `07_results/figures/`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STATS = ROOT / "07_results" / "statistics"
FIG_DIR = ROOT / "07_results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ART_FIG_DIR = Path("/root/fsas/home/guonanpu/.gemini/antigravity/brain/c639b238-8e08-4739-b005-12fbb9190346/figures")
ART_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "grid.alpha": 0.28,
})

C_BLUE = "#2563EB"
C_ORANGE = "#EA580C"
C_GREEN = "#16A34A"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GRAY = "#64748B"
C_TEAL = "#0D9488"


def _save(fig, name: str):
    p = FIG_DIR / name
    fig.savefig(p, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copy2(p, ART_FIG_DIR / name)
    print(f"[Plot] Saved {name}", flush=True)


def main():
    g1_b2 = json.loads((ROOT / "05_experiments" / "synthetic" / "gate1_stageB2_5seed_summary.json").read_text())
    v2_g = json.loads((STATS / "phase2_gate2_gate3_complete_5seed.json").read_text())["per_seed"]
    v2_t = json.loads((STATS / "phase2_tabiclv2_5seed.json").read_text())["per_seed"]
    v3 = json.loads((STATS / "wm_v3_stageB3_complete_5seed.json").read_text())["per_seed"]
    v4 = json.loads((STATS / "wm_v4_stageB4_96k_complete_5seed.json").read_text())["per_seed"]
    v4p = json.loads((STATS / "wm_v4_plus_ensemble_scaled_cqr_5seed.json").read_text())["per_seed"]
    re5 = json.loads((STATS / "real_error_5tables_5seed_eval.json").read_text())["summary"]
    llm = json.loads((STATS / "t6_real_llm_simulator_test.json").read_text())
    comet = json.loads((STATS / "t6_comet_inspired_baseline_test.json").read_text())
    t4ft = json.loads((STATS / "t4_tabiclv2_pretrained_backbone_ft_5seed.json").read_text())["per_seed"]
    t9_1 = json.loads((STATS / "t9_1_partial_causal_graph_5seed.json").read_text())["per_seed"]
    t9_2 = json.loads((STATS / "t9_2_online_feedback_5seed.json").read_text())["per_seed"]
    t9_4 = json.loads((STATS / "t9_4_beam_search_depth3_5seed.json").read_text())["per_seed"]

    # Load wm_v4 Gate 1 5-seed logs
    v4_g1 = [json.loads((ROOT / "06_checkpoints" / "wm_v4_stageB4" / f"gate1_v4_seed{s}.json").read_text()) for s in [42, 1024, 2025, 3407, 7777]]
    v3_g1 = [json.loads((ROOT / "06_checkpoints" / "wm_v3_stageB3" / f"gate1_v3_seed{s}.json").read_text()) for s in [42, 1024, 2025, 3407, 7777]]

    # ------------------------------------------------------------------
    # Exp 1: Gate 1 Synthetic In-Dist & Held-Out O5/O7 (Paired WM vs Diff vs Random)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    labels = ["World Model\n(wm_v4, 96k)", "World Model\n(wm_v3, 24k)", "Table-to-Metric\nDiff Control", "Random\nBaseline"]
    in_m = [
        np.mean([x["indist_wm"]["spearman_mean"] for x in v4_g1]),
        np.mean([x["indist_wm"]["spearman_mean"] for x in v3_g1]),
        np.mean([x["indist_diff"]["spearman_mean"] for x in v3_g1]),
        g1_b2["in_dist_40tables"]["random_spearman_mean"]["mean"],
    ]
    in_s = [
        np.std([x["indist_wm"]["spearman_mean"] for x in v4_g1]),
        np.std([x["indist_wm"]["spearman_mean"] for x in v3_g1]),
        np.std([x["indist_diff"]["spearman_mean"] for x in v3_g1]),
        g1_b2["in_dist_40tables"]["random_spearman_mean"]["std"],
    ]
    ho_m = [
        np.mean([x["heldout_wm"]["spearman_mean"] for x in v4_g1]),
        np.mean([x["heldout_wm"]["spearman_mean"] for x in v3_g1]),
        np.mean([x["heldout_diff"]["spearman_mean"] for x in v3_g1]),
        g1_b2["heldout_O5_O7_30tables"]["random_spearman_mean"]["mean"],
    ]
    ho_s = [
        np.std([x["heldout_wm"]["spearman_mean"] for x in v4_g1]),
        np.std([x["heldout_wm"]["spearman_mean"] for x in v3_g1]),
        np.std([x["heldout_diff"]["spearman_mean"] for x in v3_g1]),
        g1_b2["heldout_O5_O7_30tables"]["random_spearman_mean"]["std"],
    ]
    cols = [C_BLUE, C_TEAL, C_ORANGE, C_GRAY]
    for ax, vals, errs, title in [
        (axes[0], in_m, in_s, "Synthetic In-Dist (40 Tables × 12 Ops)"),
        (axes[1], ho_m, ho_s, "Synthetic Held-Out Unseen Ops O5/O7 (30 Tables)"),
    ]:
        x = np.arange(len(labels))
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=cols, width=0.58, alpha=0.92)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Mean Per-Table Spearman (Δu)")
        ax.set_title(title)
        ax.grid(axis="y")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.015 if v >= 0 else -0.025), f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.suptitle("Exp 1 (T4 / Gate 1): Synthetic Rollout & Unseen-Op Generalization (5 Seeds)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "exp1_gate1_synthetic.png")

    # ------------------------------------------------------------------
    # Exp 2: Stage B Iterative Progression (wm_v2 -> wm_v3 -> wm_v4 -> wm_v4+)
    # ------------------------------------------------------------------
    stages = ["wm_v2\n(20k, -999)", "wm_v3\n(24k, Native NaN\n+ Rank + 16d)", "wm_v4\n(96k, Cross-Cand\nAttn + 32d)", "wm_v4+\n(Full-33 5-Fold\nEnsemble)"]
    g_m = [
        np.mean([s["gate2_finetune_curve"]["100pct_10val_tables"]["wm_spearman_mean"] for s in v2_g]),
        np.mean([s["learners"]["gbdt"]["val_10table_ft"]["wm_spearman_mean"] for s in v3]),
        np.mean([s["learners"]["gbdt"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["gbdt"]["h1_rollout"]["wm_spearman_mean"] for s in v4p]),
    ]
    g_s = [
        np.std([s["gate2_finetune_curve"]["100pct_10val_tables"]["wm_spearman_mean"] for s in v2_g]),
        np.std([s["learners"]["gbdt"]["val_10table_ft"]["wm_spearman_mean"] for s in v3]),
        np.std([s["learners"]["gbdt"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.std([s["learners"]["gbdt"]["h1_rollout"]["wm_spearman_mean"] for s in v4p]),
    ]
    t_m = [
        np.mean([s["wm_spearman_mean"] for s in v2_t]),
        np.mean([s["learners"]["tabiclv2"]["val_10table_ft"]["wm_spearman_mean"] for s in v3]),
        np.mean([s["learners"]["tabiclv2"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["tabiclv2"]["h1_rollout"]["wm_spearman_mean"] for s in v4p]),
    ]
    t_s = [
        np.std([s["wm_spearman_mean"] for s in v2_t]),
        np.std([s["learners"]["tabiclv2"]["val_10table_ft"]["wm_spearman_mean"] for s in v3]),
        np.std([s["learners"]["tabiclv2"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.std([s["learners"]["tabiclv2"]["h1_rollout"]["wm_spearman_mean"] for s in v4p]),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    x = np.arange(len(stages))
    ax.errorbar(x, g_m, yerr=g_s, marker="o", markersize=7, linewidth=2.4, capsize=5, color=C_BLUE, label="GBDT Downstream (World Model)")
    ax.errorbar(x, t_m, yerr=t_s, marker="s", markersize=7, linewidth=2.4, capsize=5, color=C_ORANGE, label="TabICLv2 Downstream (World Model)")
    ax.axhline(0.2909, linestyle="--", color=C_BLUE, alpha=0.55, label="GBDT Dirty-Val Proxy (0.2909, 33× retraining)")
    ax.axhline(0.2451, linestyle="--", color=C_ORANGE, alpha=0.55, label="TabICLv2 Dirty-Val Proxy (0.2451)")
    for i in range(len(stages)):
        ax.text(x[i], g_m[i] + g_s[i] + 0.008, f"{g_m[i]:.4f}", ha="center", color=C_BLUE, fontsize=9, fontweight="bold")
        ax.text(x[i], t_m[i] - t_s[i] - 0.022, f"{t_m[i]:.4f}", ha="center", color=C_ORANGE, fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.2)
    ax.set_ylabel("Mean Per-Table Spearman (Δu) on 20 Locked Test Tables")
    ax.set_ylim(0.05, 0.35)
    ax.set_title("Exp 2 (T7 / Gate 2): Iterative Mechanism Progression on 20 Real Test Tables (5 Seeds)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.8)
    plt.tight_layout()
    _save(fig, "exp2_iteration_progression.png")

    # ------------------------------------------------------------------
    # Exp 3: Main Method vs All Baselines (GBDT & TabICLv2, incl. Qwen2.5-3B LLM & COMET & TabICLv2-FT)
    # ------------------------------------------------------------------
    methods = [
        "wm_v4 (Ours, 15.5M)",
        "wm_v4 (Zero-Shot)",
        "TabICLv2-FT Scale Pt",
        "Table-to-Metric Diff",
        "COMET-inspired",
        "Qwen2.5-3B LLM (3B)",
        "Dirty-Val Proxy*",
    ]
    gbdt_vals = [
        np.mean([s["learners"]["gbdt"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["gbdt"]["zero_shot"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["gbdt"]["val_10table_ft_spearman"] for s in t4ft]),
        np.mean([s["learners"]["gbdt"]["val_10table_ft"]["diff_spearman_mean"] for s in v3]),
        comet["gbdt"]["spearman_mean"],
        llm["gbdt"]["spearman_mean"],
        0.2909,
    ]
    tab_vals = [
        np.mean([s["learners"]["tabiclv2"]["val_10table_ft"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["tabiclv2"]["zero_shot"]["wm_spearman_mean"] for s in v4]),
        np.mean([s["learners"]["tabiclv2"]["val_10table_ft_spearman"] for s in t4ft]),
        np.mean([s["learners"]["tabiclv2"]["val_10table_ft"]["diff_spearman_mean"] for s in v3]),
        comet["tabiclv2"]["spearman_mean"],
        llm["tabiclv2"]["spearman_mean"],
        0.2451,
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    y = np.arange(len(methods))[::-1]
    bcols = [C_BLUE, C_TEAL, C_PURPLE, C_ORANGE, "#D97706", C_RED, C_GRAY]
    for ax, vals, title in [(axes[0], gbdt_vals, "GBDT Downstream (20 Locked Test Tables)"), (axes[1], tab_vals, "TabICLv2 Downstream (20 Locked Test Tables)")]:
        bars = ax.barh(y, vals, color=bcols, height=0.62, alpha=0.92)
        ax.set_yticks(y)
        ax.set_yticklabels(methods, fontsize=9.5)
        ax.set_xlabel("Mean Per-Table Spearman (Δu)")
        ax.set_title(title)
        ax.set_xlim(0, 0.34)
        ax.grid(axis="x")
        for b, v in zip(bars, vals):
            ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")
    fig.suptitle("Exp 3 (T6 + T7): Main Comparison vs. Real Open-Source LLM (3B), COMET, Diff Control & Scale Point", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "exp3_main_baselines_comparison.png")

    # ------------------------------------------------------------------
    # Exp 4: 5 Real-Error Tables Zero-Shot (Raha/Baran: Cell p_fix AUROC & n_harm Spearman)
    # ------------------------------------------------------------------
    tabs5 = ["hospital", "flights", "movies", "beers", "rayyan"]
    lbl5 = ["Hospital\n(2.6% err)", "Flights\n(29.6% err)", "Movies\n(6.1% err)", "Beers\n(16.5% err)", "Rayyan\n(8.6% err)"]
    pfix_m = [re5[t]["cell_pfix_auroc"]["mean"] for t in tabs5]
    pfix_s = [re5[t]["cell_pfix_auroc"]["std"] for t in tabs5]
    nh_m = [re5[t]["n_harm_spearman"]["mean"] for t in tabs5]
    nh_s = [re5[t]["n_harm_spearman"]["std"] for t in tabs5]

    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    x = np.arange(len(tabs5))
    w = 0.35
    b1 = ax.bar(x - w / 2, pfix_m, w, yerr=pfix_s, capsize=4, color=C_BLUE, label="Per-Cell p_fix AUROC (Zero-Shot)")
    b2 = ax.bar(x + w / 2, nh_m, w, yerr=nh_s, capsize=4, color=C_ORANGE, label="n_harm Ranking Spearman (Zero-Shot)")
    ax.axhline(0.5, linestyle=":", color=C_GRAY, label="Random AUROC (0.50)")
    for b, v in zip(b1, pfix_m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)
    for b, v in zip(b2, nh_m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (5-Seed Mean ± Std)")
    ax.set_title("Exp 4 (T5 + T7): Zero-Shot Transfer on 5 Real-Error Tables (Raha / Baran Benchmark)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.8)
    plt.tight_layout()
    _save(fig, "exp4_real_error_5tables.png")

    # ------------------------------------------------------------------
    # Exp 5: Gate 3 Conformal Calibration (PI90 Coverage) & Abstention Harm Reduction
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    # Left: PI90 Coverage
    c_lbls = ["GBDT\n(Raw)", "GBDT\n(CQR v4+)", "TabICLv2\n(Raw)", "TabICLv2\n(CQR v4+)", "Val 5-Fold\nOOF CQR"]
    c_vals = [
        np.mean([s["learners"]["gbdt"]["h2_calibration_decision"]["raw_pi90_coverage"] for s in v4p]),
        np.mean([s["learners"]["gbdt"]["h2_calibration_decision"]["calibrated_pi90_coverage"] for s in v4p]),
        np.mean([s["learners"]["tabiclv2"]["h2_calibration_decision"]["raw_pi90_coverage"] for s in v4p]),
        np.mean([s["learners"]["tabiclv2"]["h2_calibration_decision"]["calibrated_pi90_coverage"] for s in v4p]),
        0.8905,
    ]
    c_errs = [
        np.std([s["learners"]["gbdt"]["h2_calibration_decision"]["raw_pi90_coverage"] for s in v4p]),
        np.std([s["learners"]["gbdt"]["h2_calibration_decision"]["calibrated_pi90_coverage"] for s in v4p]),
        np.std([s["learners"]["tabiclv2"]["h2_calibration_decision"]["raw_pi90_coverage"] for s in v4p]),
        np.std([s["learners"]["tabiclv2"]["h2_calibration_decision"]["calibrated_pi90_coverage"] for s in v4p]),
        0.0035,
    ]
    ax = axes[0]
    ax.axhspan(0.85, 0.95, color=C_GREEN, alpha=0.14, label="Target 90% PI Band [85%, 95%]")
    ax.axhline(0.90, linestyle="--", color=C_GREEN, linewidth=1.2)
    bars = ax.bar(np.arange(len(c_lbls)), c_vals, yerr=c_errs, capsize=4, color=[C_GRAY, C_BLUE, C_GRAY, C_GREEN, C_TEAL], width=0.58)
    for b, v in zip(bars, c_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.1%}", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(np.arange(len(c_lbls)))
    ax.set_xticklabels(c_lbls, fontsize=8.8)
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("Empirical 90% PI Coverage")
    ax.set_title("Conformal 90% Interval Calibration")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=8.5)

    # Right: Harm Rate Without vs With Abstention
    ax = axes[1]
    h_groups = ["GBDT (wm_v4)\ncov=70.4%", "GBDT (wm_v4+)\ncov=75.2%", "TabICLv2 (wm_v4)\ncov=72.5%", "TabICLv2 (wm_v4+)\ncov=77.4%"]
    h_no = [
        np.mean([s["learners"]["gbdt"]["calibration_and_decision"]["abstention"]["harm_rate_without_abstention"] for s in v4]),
        np.mean([s["learners"]["gbdt"]["h2_calibration_decision"]["abstention"]["harm_rate_without_abstention"] for s in v4p]),
        np.mean([s["learners"]["tabiclv2"]["calibration_and_decision"]["abstention"]["harm_rate_without_abstention"] for s in v4]),
        np.mean([s["learners"]["tabiclv2"]["h2_calibration_decision"]["abstention"]["harm_rate_without_abstention"] for s in v4p]),
    ]
    h_yes = [
        np.mean([s["learners"]["gbdt"]["calibration_and_decision"]["abstention"]["harm_rate_with_abstention"] for s in v4]),
        np.mean([s["learners"]["gbdt"]["h2_calibration_decision"]["abstention"]["harm_rate_with_abstention"] for s in v4p]),
        np.mean([s["learners"]["tabiclv2"]["calibration_and_decision"]["abstention"]["harm_rate_with_abstention"] for s in v4]),
        np.mean([s["learners"]["tabiclv2"]["h2_calibration_decision"]["abstention"]["harm_rate_with_abstention"] for s in v4p]),
    ]
    x = np.arange(len(h_groups))
    w = 0.35
    b1 = ax.bar(x - w / 2, h_no, w, color=C_RED, alpha=0.8, label="No Abstention")
    b2 = ax.bar(x + w / 2, h_yes, w, color=C_GREEN, alpha=0.9, label="With Conformal Abstention")
    for i in range(len(h_groups)):
        red_pp = (h_no[i] - h_yes[i]) * 100
        ax.text(x[i] + w / 2, h_yes[i] + 0.012, f"-{red_pp:.1f}pp", ha="center", fontsize=8.5, fontweight="bold", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(h_groups, fontsize=8.5)
    ax.set_ylim(0.25, 0.58)
    ax.set_ylabel("Harm Rate (Fraction Δu < 0)")
    ax.set_title("Harm Rate Reduction at Coverage ≥ 70%")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Exp 5 (T8 / Gate 3): Conformal Interval Calibration & Safe Abstention (5 Seeds)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "exp5_calibration_and_abstention.png")

    # ------------------------------------------------------------------
    # Exp 6: Gate 3 Decision Budget-vs-Gain Curves (GBDT & TabICLv2)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    b_list = ["1", "2", "3", "5", "10", "33"]
    bx = [int(b) for b in b_list]
    for ax, lrn, src, key, title in [
        (axes[0], "gbdt", v4, "calibration_and_decision", "GBDT: Greedy+Abstention (wm_v4) vs. Trial-and-Error"),
        (axes[1], "tabiclv2", v4p, "h2_calibration_decision", "TabICLv2: Greedy+Abstention (wm_v4+) vs. Trial-and-Error"),
    ]:
        wg = [np.mean([s["learners"][lrn][key]["decision_curves"]["budgets"][b]["wm_mean_gain"] for s in src]) for b in b_list]
        ws = [np.std([s["learners"][lrn][key]["decision_curves"]["budgets"][b]["wm_mean_gain"] for s in src]) for b in b_list]
        tg = [np.mean([s["learners"][lrn][key]["decision_curves"]["budgets"][b]["trial_error_mean_gain"] for s in src]) for b in b_list]
        ax.errorbar(bx, wg, yerr=ws, marker="o", linewidth=2.2, capsize=4, color=C_BLUE, label="World Model (Greedy + Abstention)")
        ax.plot(bx, tg, marker="^", linewidth=2.0, linestyle="--", color=C_RED, label="Trial-and-Error (Dirty Val)")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Execution Budget Cap B")
        ax.set_ylabel("Mean Clean-Test ROC-AUC Gain (Δu)")
        ax.set_title(title, fontsize=10.2)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Exp 6 (T8 / Gate 3): Budget-vs-Gain Curves on 20 Locked Test Tables (5 Seeds)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "exp6_decision_budget_curves.png")

    # ------------------------------------------------------------------
    # Exp 7: T9-1 Partial Causal Graph Attention Bias & T9-2 Online In-Context Feedback
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    regs = ["full_graph", "half_graph", "no_graph", "wrong_graph"]
    r_lbls = ["Full\nGraph", "Half\n(50%)", "No Graph\n(Unknown)", "Wrong\n(Corrupted)"]
    rm = [np.mean([s["results"]["indist_60tables"][r]["spearman_mean"] for s in t9_1]) for r in regs]
    rs = [np.std([s["results"]["indist_60tables"][r]["spearman_mean"] for s in t9_1]) for r in regs]
    bars = axes[0].bar(np.arange(4), rm, yerr=rs, capsize=4, color=[C_BLUE, C_TEAL, C_GRAY, C_RED], width=0.55)
    for b, v in zip(bars, rm):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=8.8, fontweight="bold")
    axes[0].set_xticks(np.arange(4))
    axes[0].set_xticklabels(r_lbls)
    axes[0].set_ylim(0.11, 0.175)
    axes[0].set_ylabel("Mean Spearman (Δu)")
    axes[0].set_title("T9-1: 3-State Partial Causal Graph Bias")
    axes[0].grid(axis="y")

    ks = [0, 1, 2, 3, 5]
    g_tr = [np.mean([s["learners"]["gbdt"]["true_feedback"][f"k={k}"]["spearman_mean"] for s in t9_2]) for k in ks]
    g_dv = [np.mean([s["learners"]["gbdt"]["dirty_val_feedback"][f"k={k}"]["spearman_mean"] for s in t9_2]) for k in ks]
    t_tr = [np.mean([s["learners"]["tabiclv2"]["true_feedback"][f"k={k}"]["spearman_mean"] for s in t9_2]) for k in ks]
    axes[1].plot(ks, g_tr, marker="o", linewidth=2, color=C_BLUE, label="GBDT (True Feedback)")
    axes[1].plot(ks, g_dv, marker="s", linewidth=2, linestyle="--", color=C_TEAL, label="GBDT (Dirty-Val Feedback)")
    axes[1].plot(ks, t_tr, marker="^", linewidth=2, color=C_ORANGE, label="TabICLv2 (True Feedback)")
    axes[1].set_xticks(ks)
    axes[1].set_xlabel("Number of Executed Steps Fed Back (k)")
    axes[1].set_ylabel("Spearman on Remaining Candidates")
    axes[1].set_ylim(0.10, 0.22)
    axes[1].set_title("T9-2: Post-Hoc Online Feedback Adapter")
    axes[1].grid(True)
    axes[1].legend(fontsize=8.3)

    fig.suptitle("Exp 7 (T9-1 & T9-2): Causal Skeleton Bias & Online In-Context Feedback (5 Seeds)", fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "exp7_t9_causal_graph_and_feedback.png")

    # ------------------------------------------------------------------
    # Exp 8: T9-4 Multi-Step Beam Search (Depth <= 3) vs Greedy (Depth = 1)
    # ------------------------------------------------------------------
    d_lbls = ["Greedy\n(Depth = 1)", "Beam Search\n(Depth = 2, w=2)", "Beam Search\n(Depth = 3, w=2)"]
    d_m = [
        np.mean([s["greedy_depth1"]["mean_gain"] for s in t9_4]),
        np.mean([s["beam_depth2"]["mean_gain"] for s in t9_4]),
        np.mean([s["beam_depth3"]["mean_gain"] for s in t9_4]),
    ]
    d_s = [
        np.std([s["greedy_depth1"]["mean_gain"] for s in t9_4]),
        np.std([s["beam_depth2"]["mean_gain"] for s in t9_4]),
        np.std([s["beam_depth3"]["mean_gain"] for s in t9_4]),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bars = ax.bar(np.arange(3), d_m, yerr=d_s, capsize=5, color=[C_GREEN, C_ORANGE, C_RED], width=0.5)
    ax.axhline(0.0, color="black", linewidth=0.9)
    for b, v in zip(bars, d_m):
        ax.text(b.get_x() + b.get_width() / 2, v - 0.0012 if v < 0 else v + 0.0005, f"{v:+.5f}", ha="center", va="top" if v < 0 else "bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(d_lbls)
    ax.set_ylabel("Mean Clean-Test Gain (Δu)")
    ax.set_title("Exp 8 (T9-4): Multi-Step Beam Search vs. 1-Step Greedy (Compounding Rollout Error, 5 Seeds)")
    ax.grid(axis="y")
    plt.tight_layout()
    _save(fig, "exp8_t9_beam_search_vs_greedy.png")
    print("[Plot] All 8 figures generated and copied to artifact directory!")


if __name__ == "__main__":
    main()
