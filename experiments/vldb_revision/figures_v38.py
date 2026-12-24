"""
Unified RIPPLE-style publication figure suite for PRESAGE (v26_final):
  - fig2_synth_ablation_v26.pdf       : 1x3 full-width (Cleveland dumbbell synthetic ranking,
                                        dot-whisker controlled ablation, loss-weight sensitivity)
  - fig3_verifier_calibration_v26.pdf : 2x2 full-width (diverging family lollipop, dirty-val
                                        disagreement dumbbell, PI90/harm calibration slope,
                                        Direct Top-1 vs Proxy vs Hindsight gap chart)
  - fig4_budget_replay_v26.pdf        : 2x2 full-width budget replay (Full & Oracle-Free pools)
  - fig5_scaling_diagnostics_v26.pdf  : 2x2 full-width (Pareto latency-utility scatter,
                                        N/M scalability curves, Raha/Baran 96k forest plot,
                                        negative-result boundary diagnostics dot-whisker)
All figures share one cohesive palette, typography, and crisp PVLDB vector aesthetic.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
SCRATCH = Path(__file__).resolve().parents[2] / "results" / "scratch"

# Cohesive RIPPLE-inspired PVLDB palette
NAVY    = "#184673"
CRIMSON = "#b8292f"
TEAL    = "#0f7069"
AMBER   = "#c9831a"
SLATE   = "#5c6b78"
INK     = "#1f2d3d"
GRID    = "#e3e8ee"
LIGHT_B = "#d7e6f5"
LIGHT_T = "#d6efeb"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "mathtext.fontset": "stix",
    "font.size": 7.4,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.6,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def build_fig2_synth_ablation():
    """1x3 full-width: (a) Synthetic Cleveland dumbbell, (b) Controlled ablation forest, (c) Loss sensitivity."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.25, 2.25), gridspec_kw={"width_ratios": [1.10, 1.25, 0.90]}, dpi=300
    )
    plt.subplots_adjust(left=0.12, right=0.985, top=0.84, bottom=0.22, wspace=0.50)

    # --- (a) Synthetic Ranking: Cleveland Dumbbell Plot ---
    methods = ["PRESAGE\n(96k ops)", "PRESAGE\n(24k ops)", "Absolute-AUC\nDifferencing", "Random"]
    in_m = [0.2996, 0.3028, 0.0781, -0.0050]
    in_s = [0.0042, 0.0260, 0.0, 0.0]
    ho_m = [0.1412, 0.0797, 0.0198, 0.0160]
    ho_s = [0.0275, 0.0292, 0.0, 0.0]
    ys = np.arange(len(methods))[::-1]

    ax1.axvline(0.0, color=SLATE, ls=":", lw=0.8, zorder=1)
    for y, v1, v2 in zip(ys, in_m, ho_m):
        ax1.plot([v2, v1], [y, y], color="#b5bec7", lw=1.6, zorder=2)
    ax1.errorbar(in_m, ys, xerr=in_s, fmt="o", color=NAVY, ecolor=NAVY, ms=5.0, elinewidth=0.9, capsize=2.0, label="In-Dist. (40)", zorder=4)
    ax1.errorbar(ho_m, ys, xerr=ho_s, fmt="D", color=CRIMSON, ecolor=CRIMSON, ms=4.5, elinewidth=0.9, capsize=2.0, label="Held-Out O5/O7 (30)", zorder=5)
    for y, v1, v2 in zip(ys, in_m, ho_m):
        ax1.text(v1, y + 0.24, f"{v1:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)
        if abs(v1 - v2) > 0.03:
            ax1.text(v2, y - 0.27, f"{v2:.3f}", ha="center", va="top", fontsize=5.8, fontweight="bold", color=CRIMSON)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(methods, fontsize=6.6)
    ax1.set_xlim(-0.06, 0.37)
    ax1.set_ylim(-0.6, 3.65)
    ax1.set_xlabel("Mean Per-Table Spearman ($\\rho$)")
    ax1.set_title("(a) Synthetic Paired Ranking", fontweight="bold", pad=5)
    ax1.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.8, handletextpad=0.3)

    # --- (b) Controlled Component Ablation: Dot-Whisker Forest Plot ---
    abl_lbls = ["Full PRESAGE", "w/o Sign Loss", "w/o Cross-Attn", "w/o Rank/Sign", "w/o Rel. Stats", "w/o All Stats"]
    xgb_m = [0.2733, 0.2706, 0.2464, 0.2329, 0.2154, 0.2057]
    xgb_s = [0.0071, 0.0101, 0.0210, 0.0134, 0.0167, 0.0273]
    tab_m = [0.1581, 0.1634, 0.1709, 0.1051, 0.1596, 0.1127]
    tab_s = [0.0225, 0.0238, 0.0477, 0.0192, 0.0272, 0.0409]
    ya = np.arange(len(abl_lbls))[::-1]

    ax2.axvline(xgb_m[0], color=NAVY, ls=":", lw=0.8, alpha=0.7, zorder=1)
    ax2.axvline(tab_m[0], color=TEAL, ls=":", lw=0.8, alpha=0.7, zorder=1)
    ax2.errorbar(xgb_m, ya + 0.14, xerr=xgb_s, fmt="o", color=NAVY, ecolor=NAVY, ms=4.3, elinewidth=0.9, capsize=1.8, label="XGBoost", zorder=4)
    ax2.errorbar(tab_m, ya - 0.14, xerr=tab_s, fmt="D", color=TEAL, ecolor=TEAL, ms=3.9, elinewidth=0.9, capsize=1.8, label="TabICLv2", zorder=4)
    for y, m1, s1, m2, s2 in zip(ya, xgb_m, xgb_s, tab_m, tab_s):
        ax2.text(m1 + s1 + 0.006, y + 0.14, f"{m1:.3f}", va="center", ha="left", fontsize=5.6, color=NAVY, fontweight="bold")
        ax2.text(m2 - s2 - 0.006, y - 0.14, f"{m2:.3f}", va="center", ha="right", fontsize=5.6, color=TEAL, fontweight="bold")
    ax2.set_yticks(ya)
    ax2.set_yticklabels(abl_lbls, fontsize=6.4)
    ax2.set_xlim(0.02, 0.345)
    ax2.set_ylim(-1.35, 5.65)
    ax2.set_xlabel("Held-Out Test Spearman ($\\pm$1 SD)")
    ax2.set_title("(b) Controlled Component Ablation", fontweight="bold", pad=5)
    ax2.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.6, handletextpad=0.3, columnspacing=0.8)

    # --- (c) Loss-Weight Sensitivity (5-Fold Dev OOF) ---
    xs = [0, 1, 2]
    xlbl = ["0.5$\\times$", "1.0$\\times$", "2.0$\\times$"]
    g_oof = [0.2059, 0.2111, 0.2178]
    g_sd  = [0.0121, 0.0091, 0.0071]
    t_oof = [0.0514, 0.0546, 0.0545]
    t_sd  = [0.0228, 0.0190, 0.0162]

    ax3.errorbar(xs, g_oof, yerr=g_sd, fmt="-o", color=NAVY, lw=1.4, ms=4.5, capsize=2.2, label="XGBoost OOF")
    ax3.errorbar(xs, t_oof, yerr=t_sd, fmt="--D", color=TEAL, lw=1.4, ms=4.0, capsize=2.2, label="TabICLv2 OOF")
    for x, gv, tv in zip(xs, g_oof, t_oof):
        ax3.text(x, gv + 0.017, f"{gv:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=NAVY)
        ax3.text(x, tv + 0.026, f"{tv:.3f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=TEAL)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(xlbl)
    ax3.set_xlim(-0.4, 2.4)
    ax3.set_ylim(0.0, 0.275)
    ax3.set_xlabel("Ranking/Sign Weight Scale")
    ax3.set_ylabel("Dev OOF Spearman")
    ax3.set_title("(c) Loss-Weight Stability", fontweight="bold", pad=5)
    ax3.grid(axis="y", color=GRID, ls=":", lw=0.6)
    ax3.set_axisbelow(True)
    ax3.legend(loc="center right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.8, handletextpad=0.3)

    out = OUT_DIR / "fig2_synth_ablation_v26.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig3_verifier_calibration():
    """2x2 full-width replacing 5 tiny tables (family utility, proxy disagreement, calibration, bottleneck)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 4.10), dpi=300)
    plt.subplots_adjust(left=0.145, right=0.98, top=0.92, bottom=0.10, wspace=0.34, hspace=0.40)
    (ax1, ax2), (ax3, ax4) = axes

    # --- (a) Operation Family Utility: Diverging Lollipop Chart ---
    fams = ["O1 Impute", "O8 Oracle", "O7 Label", "O3 Outlier", "O6 Format", "O2 RowDel", "O5 FD Rep.", "O4 Dedup."]
    xgb_m = [-16.4, -33.5, -45.8, -56.1, -70.4, -112.2, -126.1, -239.6]
    tab_m = [-1.6, -38.5, -30.6, -43.7, -73.7, -88.9, -138.1, -246.0]
    xgb_pct = [37.6, 47.6, 39.0, 33.7, 12.5, 34.2, 23.5, 33.8]
    tab_pct = [46.7, 54.1, 41.0, 33.7, 33.3, 50.3, 24.4, 34.8]
    yf = np.arange(len(fams))[::-1]

    ax1.axvline(0, color=INK, lw=0.75)
    for y, v1, v2 in zip(yf, xgb_m, tab_m):
        ax1.hlines(y + 0.14, 0, v1, color=NAVY, lw=1.4, alpha=0.85)
        ax1.hlines(y - 0.14, 0, v2, color=TEAL, lw=1.4, alpha=0.85)
    ax1.scatter(xgb_m, yf + 0.14, s=22, color=NAVY, marker="o", label="XGBoost", zorder=4)
    ax1.scatter(tab_m, yf - 0.14, s=20, color=TEAL, marker="D", label="TabICLv2", zorder=4)
    for y, p1, p2 in zip(yf, xgb_pct, tab_pct):
        ax1.text(7, y, f"{p1:.0f}% / {p2:.0f}%", va="center", ha="left", fontsize=5.6, color=SLATE)
    ax1.text(7, 7.65, "Helpful % (X/T)", va="bottom", ha="left", fontsize=5.6, fontweight="bold", color=SLATE)
    ax1.set_yticks(yf)
    ax1.set_yticklabels(fams, fontsize=6.5)
    ax1.set_xlim(-270, 92)
    ax1.set_ylim(-0.6, 7.9)
    ax1.set_xlabel("Mean Clean-Test $\\Delta$AUC ($\\times 10^{-4}$)")
    ax1.set_title("(a) Utility by Operation Family", fontweight="bold", pad=5)
    ax1.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.8)

    # --- (b) Dirty-Validation Disagreement: Paired Dumbbell (replaces Table 6) ---
    cfgs = ["XGB Cfg I", "XGB Cfg II", "XGB Cfg III", "TabICL Cfg I", "TabICL Cfg II", "TabICL Cfg III"]
    sign_flip = [183/514*100, 196/520*100, 221/492*100, 208/515*100, 222/523*100, 224/486*100]
    harm_win  = [10/20*100,   9/19*100,    8/20*100,    9/20*100,    10/16*100,   10/20*100]
    yc = np.arange(len(cfgs))[::-1]

    ax2.axvline(50, color=SLATE, ls=":", lw=0.8)
    for y, s, h in zip(yc, sign_flip, harm_win):
        ax2.plot([s, h], [y, y], color="#b9c2cb", lw=1.6, zorder=2)
    ax2.scatter(sign_flip, yc, s=30, color=NAVY, marker="o", label="Candidate Sign-Flip (%)", zorder=4)
    ax2.scatter(harm_win, yc, s=30, color=CRIMSON, marker="D", label="Harmful Proxy Winner (%)", zorder=5)
    for y, s, h in zip(yc, sign_flip, harm_win):
        left_v, right_v = (s, h) if s <= h else (h, s)
        lc, rc = (NAVY, CRIMSON) if s <= h else (CRIMSON, NAVY)
        ax2.text(left_v - 1.5, y, f"{left_v:.1f}%", va="center", ha="right", fontsize=5.6, color=lc, fontweight="bold")
        ax2.text(right_v + 1.5, y, f"{right_v:.1f}%", va="center", ha="left", fontsize=5.6, color=rc, fontweight="bold")
    ax2.set_yticks(yc)
    ax2.set_yticklabels(cfgs, fontsize=6.4)
    ax2.set_xlim(22, 76)
    ax2.set_ylim(-1.55, 5.65)
    ax2.set_xlabel("Disagreement / Harm Rate (%)")
    ax2.set_title("(b) Dirty-Validation vs. Clean-Test Mismatch", fontweight="bold", pad=5)
    ax2.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.3, columnspacing=0.6, handletextpad=0.2)

    # --- (c) 90% PI Calibration & Harm Reduction: Paired Arrow/Dumbbell (replaces Tables 8 & 9) ---
    cal_lbls = ["XGB Full", "XGB O8-free", "TabICL Full", "TabICL O8-free"]
    raw_pi = [76.0, 76.9, 85.8, 84.8]
    cal_pi = [80.4, 81.1, 87.9, 86.5]
    fold_pi = [80.0, 80.7, 87.3, 86.0]
    dharm  = ["-6.2 pp", "-7.2 pp", "-4.9 pp", "-5.3 pp"]
    yp = np.arange(len(cal_lbls))[::-1]

    ax3.axvline(90.0, color=CRIMSON, ls="--", lw=0.9, zorder=1)
    ax3.text(90.2, 3.42, "90% target", ha="left", va="bottom", fontsize=5.7, fontweight="bold", color=CRIMSON)
    for y, r, c, fp, dh in zip(yp, raw_pi, cal_pi, fold_pi, dharm):
        ax3.annotate("", xy=(c, y), xytext=(r, y),
                     arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, mutation_scale=7.5, shrinkA=3, shrinkB=3), zorder=3)
        ax3.scatter(r, y, s=24, facecolors="white", edgecolors=SLATE, lw=0.95, zorder=4)
        ax3.scatter(c, y, s=26, color=NAVY, zorder=5)
        ax3.scatter(fp, y - 0.22, s=16, color=AMBER, marker="^", zorder=5)
        ax3.text(r - 0.7, y, f"{r:.1f}", ha="right", va="center", fontsize=5.7, color=SLATE)
        ax3.text(c + 0.7, y, f"{c:.1f}", ha="left", va="center", fontsize=5.7, fontweight="bold", color=NAVY)
    ax3.scatter([], [], s=24, facecolors="white", edgecolors=SLATE, lw=0.95, label="Raw PI90")
    ax3.scatter([], [], s=26, color=NAVY, label="CQR ensemble")
    ax3.scatter([], [], s=18, color=AMBER, marker="^", label="Single-Fold PI90")
    ax3.set_yticks(yp)
    ax3.set_yticklabels(cal_lbls, fontsize=6.5)
    ax3.set_xlim(70, 97)
    ax3.set_ylim(-1.35, 3.75)
    ax3.set_xlabel("Empirical 90% Interval Coverage (%)")
    ax3.set_title("(c) Interval Calibration", fontweight="bold", pad=5)
    ax3.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax3.set_axisbelow(True)
    ax3.legend(loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.2, columnspacing=0.5, handletextpad=0.2)

    # --- (d) Selection Bottleneck: Direct Top-1 vs Proxy vs Hindsight Gap Chart (replaces Table 11) ---
    b_lbls = ["XGB Full", "XGB O8-free", "TabICL Full", "TabICL O8-free"]
    dir_v = [-16.68, -10.05, -1.77, -3.95]
    prx_v = [23.17,   5.92, -16.44, -19.29]
    hnd_v = [114.20, 108.00, 93.40, 90.50]
    yb = np.arange(len(b_lbls))[::-1]

    ax4.axvline(0.0, color=INK, ls=":", lw=0.85, zorder=1)
    for y, p, h in zip(yb, prx_v, hnd_v):
        ax4.plot([p, h], [y, y], color="#cfd7df", lw=2.2, zorder=2)
        ax4.text((p + h) / 2, y + 0.16, f"gap {h - p:.0f}", ha="center", va="bottom", fontsize=5.5, color=SLATE, style="italic")
    ax4.scatter(dir_v, yb - 0.14, s=28, color=AMBER, marker="s", label="Direct Top-1 (no verifier)", zorder=4)
    ax4.scatter(prx_v, yb, s=30, color=CRIMSON, marker="o", label="Exhaustive Dirty-Val Proxy", zorder=5)
    ax4.scatter(hnd_v, yb, s=36, color=TEAL, marker="*", label="Same-seed hindsight", zorder=5)
    for y, h in zip(yb, hnd_v):
        ax4.text(h + 2.5, y, f"+{h:.0f}", va="center", ha="left", fontsize=5.7, fontweight="bold", color=TEAL)
    ax4.set_yticks(yb)
    ax4.set_yticklabels(b_lbls, fontsize=6.5)
    ax4.set_xlim(-32, 134)
    ax4.set_ylim(-1.45, 3.65)
    ax4.set_xlabel("Clean-Test $\\Delta$AUC ($\\times 10^{-4}$)")
    ax4.set_title("(d) Direct, Verified, and Hindsight Utility", fontweight="bold", pad=5)
    ax4.grid(axis="x", color=GRID, ls=":", lw=0.6)
    ax4.set_axisbelow(True)
    ax4.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.2, columnspacing=0.6, handletextpad=0.2)

    out = OUT_DIR / "fig3_verifier_calibration_v26.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig4_budget_replay():
    """2x2 full-width budget replay with unified RIPPLE palette & typography."""
    SEEDS = [42, 1024, 2025, 3407, 7777]
    shards = [json.loads((SCRATCH / "audit_shards" / f"seed_{s}.json").read_text()) for s in SEEDS]

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 3.70), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.11, wspace=0.20, hspace=0.40)

    configs = [
        (0, 0, "gbdt", "full", [1, 2, 3, 5, 10, 33], "(a) XGBoost · Full pool"),
        (0, 1, "tabiclv2", "full", [1, 2, 3, 5, 10, 33], "(b) TabICLv2 · Full pool"),
        (1, 0, "gbdt", "oracle_free", [1, 2, 3, 5, 10, 30], "(c) XGBoost · O8-free pool"),
        (1, 1, "tabiclv2", "oracle_free", [1, 2, 3, 5, 10, 30], "(d) TabICLv2 · O8-free pool"),
    ]

    for r, c, lrn, pool, budgets, title in configs:
        ax = axes[r, c]
        xs = np.arange(len(budgets))
        xlabels = [str(b) if b < 30 else f"Full\n({b})" for b in budgets]

        def get_ms(prefix, subkey="replay_plus"):
            means, sds = [], []
            for b in budgets:
                vals = []
                for sh in shards:
                    d = sh["learners"][lrn][pool][subkey][f"{prefix}_B{b}"]
                    vals.append(float(np.mean(list(d.values()))) * 1e4)
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals)))
            return np.array(means), np.array(sds)

        cqr_m, cqr_s = get_ms("cqr", "replay_plus")
        sng_m, _     = get_ms("cqr", "replay_single")
        med_m, med_s = get_ms("med", "replay_plus")
        rnd_m, _     = get_ms("rand", "replay_plus")

        ax.axhline(0.0, color=INK, ls=":", lw=0.85, zorder=1)
        ax.fill_between(xs, cqr_m - cqr_s, cqr_m + cqr_s, color=NAVY, alpha=0.13, zorder=2)
        ax.fill_between(xs, med_m - med_s, med_m + med_s, color=TEAL, alpha=0.09, zorder=2)
        ax.plot(xs, cqr_m, "-o", color=NAVY, lw=1.6, ms=4.0, label="PRESAGE+ (CQR)", zorder=5)
        ax.plot(xs, sng_m, ":d", color=CRIMSON, lw=1.2, ms=3.5, label="PRESAGE (Single)", zorder=4)
        ax.plot(xs, med_m, "-.^", color=TEAL, lw=1.2, ms=3.5, label="Matched-Median", zorder=4)
        ax.plot(xs, rnd_m, "--s", color=SLATE, lw=1.1, ms=3.4, mfc="white", label="Random (100-perm)", zorder=3)

        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.grid(axis="y", color=GRID, ls=":", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, fontweight="bold", pad=5)
        if c == 0:
            ax.set_ylabel("Clean-Test $\\Delta$AUC ($\\times 10^{-4}$)")
        if r == 1:
            ax.set_xlabel("Verification Budget $B$ (Candidate Slots)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color=INK, ls=":", lw=0.9))
    labels.append("No-Op (O9 = 0)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.995), ncol=5, frameon=False, fontsize=6.8, columnspacing=1.0)

    out = OUT_DIR / "fig4_budget_replay_v26.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig5_scaling_diagnostics():
    """2x2 full-width: (a) Pareto latency-utility scatter (replaces Table 12), (b) N/M scaling,
    (c) Raha/Baran 96k forest plot, (d) Negative boundary diagnostics dot-whisker."""
    fig = plt.figure(figsize=(7.25, 3.30), dpi=300)
    top = fig.add_gridspec(1, 3, left=.09, right=.985, bottom=.58, top=.93,
                           wspace=.53, width_ratios=[1.3, 1, 1])
    bottom = fig.add_gridspec(1, 2, left=.16, right=.985, bottom=.12, top=.39,
                              wspace=.29, width_ratios=[1.55, 1])
    ax1, ax2, ax3 = [fig.add_subplot(top[0, i]) for i in range(3)]
    ax4, ax5 = [fig.add_subplot(bottom[0, i]) for i in range(2)]

    # --- (a) Pareto Latency-Utility Tradeoff Scatter (replaces Table 12!) ---
    # (time_sec, delta_auc_e4)
    pts_x = [(6.10, 4.02, "Supplied"), (37.75, 4.02, "On demand"), (29.41, 23.17, "Exhaustive")]
    pts_t = [(18.27, -0.10, "Supplied"), (49.92, -0.10, "On demand"), (97.29, -16.44, "Exhaustive")]

    ax1.axhline(0, color=SLATE, ls=":", lw=0.8)
    ax1.plot([p[0] for p in pts_x], [p[1] for p in pts_x], color=NAVY, ls="--", lw=0.9, alpha=0.55)
    ax1.plot([p[0] for p in pts_t], [p[1] for p in pts_t], color=TEAL, ls="--", lw=0.9, alpha=0.55)
    for (t, u, lb), m, (dx_pt, dy_pt, ha) in zip(
        pts_x, ["o", "s", "X"], [(0, 6, "center"), (-10, 5, "right"), (-6, -4, "right")]
    ):
        ax1.scatter(t, u, s=38, color=NAVY, marker=m, zorder=5)
        ax1.annotate(lb, (t, u), xytext=(dx_pt, dy_pt), textcoords="offset points",
                     ha=ha, va="bottom" if dy_pt > 0 else "top", fontsize=5.3, color=NAVY, fontweight="bold")
    for (t, u, lb), m, (dx_pt, dy_pt, ha) in zip(
        pts_t, ["o", "s", "X"], [(0, -7, "center"), (5, 5, "left"), (-1, -7, "center")]
    ):
        ax1.scatter(t, u, s=38, color=TEAL, marker=m, zorder=5)
        ax1.annotate(lb, (t, u), xytext=(dx_pt, dy_pt), textcoords="offset points",
                     ha=ha, va="top" if dy_pt < 0 else "bottom", fontsize=5.3, color=TEAL, fontweight="bold")
    ax1.scatter([], [], s=32, color=NAVY, marker="o", label="XGBoost (40×4)")
    ax1.scatter([], [], s=32, color=TEAL, marker="o", label="TabICLv2")
    ax1.set_xscale("log")
    ax1.set_xlim(4.0, 145)
    ax1.set_ylim(-26, 30)
    ax1.set_xlabel("Time per configuration (s, log)")
    ax1.set_ylabel("Clean-Test $\\Delta$AUC ($\\times 10^{-4}$)")
    ax1.set_title("(a) Latency and Utility", fontweight="bold", pad=5)
    ax1.grid(True, which="major", color=GRID, ls=":", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=5.7)

    # Separate measurements use their own numeric axes.
    rows = [500, 2000, 5000, 20000, 100000]
    cpu = [0.78, 0.98, 1.14, 1.91, 7.10]
    counts = [10, 33, 64, 100, 200]
    gpu = [19.1, 62.8, 118.5, 188.0, 366.0]
    ax2.plot(rows, cpu, "-o", color=NAVY, lw=1.45, ms=3.6)
    ax2.set_xscale("log")
    ax2.set_xticks(rows)
    ax2.set_xticklabels(["0.5k", "2k", "5k", "20k", "100k"], fontsize=5.9)
    ax2.set_xlabel("Table rows")
    ax2.set_ylabel("Time (s)")
    ax2.set_ylim(0, 8)
    ax2.set_title("(b) CPU Encoding", fontweight="bold", pad=5)
    ax2.grid(axis="y", color=GRID, ls=":", lw=.6)
    ax3.plot(counts, gpu, "--D", color=CRIMSON, lw=1.45, ms=3.4)
    ax3.set_xlabel("Candidates")
    ax3.set_ylabel("Time (ms)")
    ax3.set_ylim(0, 400)
    ax3.set_xticks([10, 64, 100, 200])
    ax3.set_title("(c) GPU Scoring", fontweight="bold", pad=5)
    ax3.grid(axis="y", color=GRID, ls=":", lw=.6)

    d_lbls = ["Graph: Full", "Graph: None", "Graph: Corrupt", "Feedback: XGBoost", "Feedback: TabICLv2"]
    ax4.axvline(0.0, color=INK, ls=":", lw=.8)
    for y, in_dist, held in zip([4, 3, 2], [.147, .148, .143], [-.067, -.067, -.064]):
        ax4.plot([held, in_dist], [y,y], color="#cfd7df", lw=1.4)
        ax4.scatter(in_dist, y, s=20, color=NAVY, marker="o", zorder=4, label="In distribution" if y == 4 else None)
        ax4.scatter(held, y, s=20, color=CRIMSON, marker="D", zorder=4, label="Held out" if y == 4 else None)
    for y, v0, v5 in zip([1,0], [.179,.142], [.178,.142]):
        ax4.scatter(v0,y,s=21,facecolors="white",edgecolors=SLATE,zorder=4)
        ax4.scatter(v5,y,s=19,color=TEAL,marker="s",zorder=5)
        ax4.text(v0+.013,y,f"{v0:.3f} to {v5:.3f}",va="center",fontsize=5.8,color=TEAL)
    ax4.scatter([],[],s=19,color=TEAL,marker="s",label="Feedback")
    ax4.set_yticks(range(4,-1,-1), d_lbls, fontsize=6.1)
    ax4.set_xlim(-.10,.30)
    ax4.set_ylim(-.45,5.2)
    ax4.set_xlabel("Spearman $\\rho$")
    ax4.set_title("(d) Graph and Feedback Diagnostics", fontweight="bold", pad=5)
    ax4.legend(loc="upper center", ncol=3, frameon=False, fontsize=5.7, columnspacing=.7, handletextpad=.2)
    ax4.grid(axis="x", color=GRID, ls=":", lw=.6)

    ax5.axhline(0, color=INK, ls=":", lw=.8)
    ax5.plot([1,3],[-.36,-7.54],color=CRIMSON,marker="D",ms=4,lw=1.2)
    ax5.set_xticks([1,3],["Depth 1","Depth 3"])
    ax5.set_xlim(.7,3.3)
    ax5.set_ylim(-8.5,1.)
    ax5.set_ylabel(r"Clean-test $\Delta$AUC in $10^{-3}$")
    ax5.set_title("(e) Beam Depth", fontweight="bold", pad=5)
    ax5.grid(axis="y", color=GRID, ls=":", lw=.6)

    out = OUT_DIR / "fig5_scaling_diagnostics_v26.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_fig2_synth_ablation()
    build_fig3_verifier_calibration()
    build_fig4_budget_replay()
    build_fig5_scaling_diagnostics()
