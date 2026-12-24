"""
Top-Venue (NeurIPS / ICML / KDD) System Framework Diagram (`plot_framework_diagram.py`)
3-column visual-first architecture with custom vector icons, Axial/Cross-Candidate
attention schematics, and real quantile/error-bar mini-plots.
Exports 300 DPI PNG, lossless vector PDF (for LaTeX), and editable SVG.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle, Polygon
from matplotlib.lines import Line2D

FIG_W, FIG_H = 14.4, 7.6
ASPECT = FIG_W / FIG_H  # height = width * ASPECT for true geometric circles

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "07_results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_FIG_DIR = Path("/root/fsas/home/guonanpu/.gemini/antigravity/brain/c639b238-8e08-4739-b005-12fbb9190346/figures")
ART_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans", "Arial"]


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#475569", lw=1.2, ls="-", r=0.014, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, color="#475569", lw=1.4, ls="-", ms=11, rad=0.0, zorder=5):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>", mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(a)


def ortho_arrow(ax, pts, color="#475569", lw=1.4, ls="-", ms=11, zorder=5):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls,
                solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


# ---------------------------------------------------------------------------
# Crisp Custom Vector Icons for Column 1
# ---------------------------------------------------------------------------
def icon_dirty_table(ax, cx, cy, s=0.044):
    """Mini 3x4 table grid with dark header and 2 highlighted red error cells."""
    w, h = s * 1.15, s * 0.92
    x0, y0 = cx - w / 2, cy - h / 2
    rbox(ax, x0, y0, w, h, fc="#FFFFFF", ec="#334155", lw=1.2, r=0.004, zorder=4)
    # Header bar
    ax.add_patch(Rectangle((x0, y0 + h * 0.72), w, h * 0.28, fc="#3B5B84", ec="none", zorder=5))
    # Grid lines
    for i in range(1, 3):
        yy = y0 + h * (0.72 * i / 3.0)
        ax.plot([x0, x0 + w], [yy, yy], color="#94A3B8", lw=0.7, zorder=6)
    for j in range(1, 4):
        xx = x0 + w * (j / 4.0)
        ax.plot([xx, xx], [y0, y0 + h], color="#94A3B8", lw=0.7, zorder=6)
    # Highlight 2 dirty cells in coral red
    cw, ch = w / 4.0, h * 0.72 / 3.0
    ax.add_patch(Rectangle((x0 + cw * 1, y0 + ch * 1), cw, ch, fc="#EF4444", alpha=0.85, ec="none", zorder=5))
    ax.add_patch(Rectangle((x0 + cw * 3, y0 + ch * 0), cw, ch, fc="#EF4444", alpha=0.85, ec="none", zorder=5))
    ax.add_patch(Rectangle((x0 + cw * 2, y0 + ch * 2), cw, ch, fc="#F59E0B", alpha=0.80, ec="none", zorder=5))


def icon_candidate_ops(ax, cx, cy, s=0.036):
    """Three stacked operation bars with selection/transform badge."""
    w, h = s * 1.10, s * 1.35
    x0, y0 = cx - w / 2, cy - h / 2
    colors = ["#3B5B84", "#64748B", "#2E6F64"]
    widths = [0.80, 0.56, 0.92]
    for i, (c, wf) in enumerate(zip(colors, widths)):
        yy = y0 + h * (0.72 - i * 0.30)
        ax.add_patch(Rectangle((x0 + w * 0.04, yy), w * 0.16, h * 0.18, fc=c, ec="none", zorder=5))
        ax.add_patch(FancyBboxPatch((x0 + w * 0.26, yy), w * 0.68 * wf, h * 0.18,
                                    boxstyle="round,pad=0.001,rounding_size=0.003",
                                    fc=c, alpha=0.85, ec="none", zorder=5))
    ax.add_patch(Ellipse((x0 + w * 0.88, y0 + h * 0.50), s * 0.34, s * 0.34 * ASPECT,
                         fc="#E2E8F0", ec="#334155", lw=1.0, zorder=6))
    ax.text(x0 + w * 0.88, y0 + h * 0.495, "Δ", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1E293B", zorder=7)


def icon_diff_layers(ax, cx, cy, s=0.036):
    """Overlapping before/after sheets with highlighted diff cells."""
    w, h = s * 0.86, s * 1.05
    rbox(ax, cx - w * 0.60, cy - h * 0.30, w, h, fc="#E2E8F0", ec="#475569", lw=1.1, r=0.004, zorder=4)
    rbox(ax, cx - w * 0.30, cy - h * 0.56, w, h, fc="#FFFFFF", ec="#2E6F64", lw=1.2, r=0.004, zorder=5)
    fx, fy = cx - w * 0.30, cy - h * 0.56
    for k in range(3):
        yy = fy + h * (0.24 + k * 0.25)
        ax.plot([fx + w * 0.14, fx + w * 0.86], [yy, yy], color="#94A3B8", lw=0.9, zorder=6)
    ax.add_patch(Rectangle((fx + w * 0.14, fy + h * 0.44), w * 0.42, h * 0.16, fc="#10B981", alpha=0.8, ec="none", zorder=7))
    ax.add_patch(Rectangle((fx + w * 0.60, fy + h * 0.18), w * 0.26, h * 0.16, fc="#3B82F6", alpha=0.8, ec="none", zorder=7))


def icon_causal_graph(ax, cx, cy, s=0.036):
    """Crisp 5-node DAG icon with true geometric circles."""
    pts = [
        (cx - s * 0.44, cy + s * 0.28),
        (cx + s * 0.02, cy + s * 0.50),
        (cx + s * 0.46, cy + s * 0.22),
        (cx - s * 0.28, cy - s * 0.40),
        (cx + s * 0.30, cy - s * 0.36),
    ]
    edges = [(0, 1), (0, 3), (1, 2), (1, 4), (3, 4), (2, 4)]
    for u, v in edges:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color="#475569", lw=1.0, zorder=4)
    node_cols = ["#93C5FD", "#FFFFFF", "#FCA5A5", "#FFFFFF", "#86EFAC"]
    r_x = s * 0.26
    for (px, py), nc in zip(pts, node_cols):
        ax.add_patch(Ellipse((px, py), r_x, r_x * ASPECT, fc=nc, ec="#334155", lw=1.0, zorder=5))


# ---------------------------------------------------------------------------
# Visual Schematics inside Column 2 (Core Novelty)
# ---------------------------------------------------------------------------
def draw_axial_schematic(ax, x, y, w, h):
    """4x4 tabular token grid with explicit Row & Column attention arrows."""
    gx, gy = x + w * 0.15, y + h * 0.24
    gw, gh = w * 0.72, h * 0.56
    rows, cols = 4, 4
    cw, ch = gw / cols, gh / rows

    for r in range(rows):
        for c in range(cols):
            fc = "#F8FAFC"
            ec = "#CBD5E1"
            if r == 2 and c == 1:
                fc, ec = "#FEE2E2", "#DC2626"
            elif r == 2:
                fc, ec = "#DBEAFE", "#3B82F6"
            elif c == 1:
                fc, ec = "#F3E8FF", "#9333EA"
            ax.add_patch(FancyBboxPatch(
                (gx + c * cw + 0.002, gy + r * ch + 0.002), cw - 0.004, ch - 0.004,
                boxstyle="round,pad=0.0005,rounding_size=0.003",
                fc=fc, ec=ec, lw=0.9, zorder=4
            ))

    # Row attention double-arrow across row 2
    ry = gy + 2.5 * ch
    ax.annotate("", xy=(gx + gw + 0.003, ry), xytext=(gx - 0.003, ry),
                arrowprops=dict(arrowstyle="<->", color="#2563EB", lw=1.5), zorder=6)
    ax.text(gx + gw * 0.50, gy - 0.022, "Row Attention", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#1D4ED8", zorder=6)

    # Column attention double-arrow down col 1
    cx = gx + 1.5 * cw
    ax.annotate("", xy=(cx, gy + gh + 0.006), xytext=(cx, gy - 0.004),
                arrowprops=dict(arrowstyle="<->", color="#9333EA", lw=1.5), zorder=6)
    ax.text(gx + gw * 0.50, gy + gh + 0.024, "Column Attention", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#7E22CE", zorder=6)


def draw_cross_candidate_schematic(ax, cx, cy, rx, ry):
    """6-node circular cross-candidate self-attention graph (a1..aM) with true geometric circles."""
    labels = ["a₁", "a₂", "a₃", "a₄", "a₅", "aₘ"]
    angles = [math.pi / 2 - i * (2 * math.pi / 6) for i in range(6)]
    pts = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]

    # Attention edges
    edge_specs = [
        (0, 1, "#9B1D36", 1.3), (1, 2, "#6366F1", 1.1), (2, 3, "#9B1D36", 1.2),
        (3, 4, "#6366F1", 1.0), (4, 5, "#9B1D36", 1.3), (5, 0, "#6366F1", 1.1),
        (0, 2, "#94A3B8", 0.8), (0, 3, "#A4243B", 1.4), (0, 4, "#94A3B8", 0.8),
        (1, 4, "#6366F1", 0.9), (1, 5, "#94A3B8", 0.8), (2, 5, "#A4243B", 1.1),
        (2, 4, "#94A3B8", 0.8), (3, 5, "#94A3B8", 0.8),
    ]
    node_d_x = 0.024
    node_d_y = node_d_x * ASPECT
    for u, v, col, lw in edge_specs:
        x1, y1 = pts[u]
        x2, y2 = pts[v]
        dx, dy = x2 - x1, y2 - y1
        # Normalize in visual (aspect-corrected) coordinates
        vdist = math.hypot(dx, dy / ASPECT)
        pad = 0.0135
        sx, sy = x1 + dx * pad / vdist, y1 + dy * pad / vdist
        ex, ey = x2 - dx * pad / vdist, y2 - dy * pad / vdist
        arrow(ax, (sx, sy), (ex, ey), color=col, lw=lw, ms=7.2, rad=0.07, zorder=4)

    node_fills = ["#DBEAFE", "#FCE7F3", "#FFFFFF", "#DCFCE7", "#FFFFFF", "#FEF3C7"]
    for (px, py), lbl, nf in zip(pts, labels, node_fills):
        ax.add_patch(Ellipse((px, py), node_d_x, node_d_y, fc=nf, ec="#334155", lw=1.2, zorder=5))
        ax.text(px, py - 0.0005, lbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=6)


def draw_quantile_head_schematics(ax, x, y, w, h):
    """Top mini-plot: density curve with 90% PI; Bottom mini-plot: Helpful vs Harmful error bars."""
    # --- Top mini-plot: Density curve ---
    px, py = x + w * 0.13, y + h * 0.56
    pw, ph = w * 0.74, h * 0.34
    # Axes
    ax.plot([px, px, px + pw], [py + ph, py, py], color="#475569", lw=1.1, zorder=4)
    xs = np.linspace(-2.6, 2.6, 120)
    ys = np.exp(-0.5 * (xs / 0.95) ** 2)
    gx = px + (xs + 2.6) / 5.2 * pw
    gy = py + ys * ph * 0.86
    # Shaded 90% PI
    mask = (xs >= -1.55) & (xs <= 1.55)
    verts = [(gx[mask][0], py)] + list(zip(gx[mask], gy[mask])) + [(gx[mask][-1], py)]
    ax.add_patch(Polygon(verts, closed=True, fc="#93C5FD", alpha=0.45, ec="none", zorder=4))
    ax.plot(gx, gy, color="#334155", lw=1.4, zorder=5)
    # Median line
    mx = px + pw * 0.50
    ax.plot([mx, mx], [py, py + ph * 0.88], color="#1D4ED8", lw=1.0, ls="--", zorder=5)
    ax.text(px + pw * 0.50, py - 0.015, "90% PI [q_lo, q_hi]", ha="center", va="center", fontsize=6.9, color="#334155", zorder=6)

    # --- Bottom mini-plot: Helpful vs Harmful error bars ---
    bx, by = x + w * 0.13, y + h * 0.10
    bw, bh = w * 0.74, h * 0.34
    ax.plot([bx, bx, bx + bw], [by + bh, by, by], color="#475569", lw=1.1, zorder=4)
    # Zero line
    zy = by + bh * 0.48
    ax.plot([bx, bx + bw], [zy, zy], color="#94A3B8", lw=0.8, ls="--", zorder=4)
    # Helpful bar (blue, above zero)
    hx, hy = bx + bw * 0.28, by + bh * 0.74
    ax.plot([hx, hx], [hy - bh * 0.18, hy + bh * 0.18], color="#2563EB", lw=1.3, zorder=5)
    ax.plot([hx - 0.006, hx + 0.006], [hy - bh * 0.18, hy - bh * 0.18], color="#2563EB", lw=1.1, zorder=5)
    ax.plot([hx - 0.006, hx + 0.006], [hy + bh * 0.18, hy + bh * 0.18], color="#2563EB", lw=1.1, zorder=5)
    ax.scatter([hx], [hy], s=26, color="#2563EB", zorder=6)
    # Harmful bar (crimson, below zero)
    rx, ry = bx + bw * 0.52, by + bh * 0.26
    ax.plot([rx, rx], [ry - bh * 0.17, ry + bh * 0.17], color="#BE123C", lw=1.3, zorder=5)
    ax.plot([rx - 0.006, rx + 0.006], [ry - bh * 0.17, ry - bh * 0.17], color="#BE123C", lw=1.1, zorder=5)
    ax.plot([rx - 0.006, rx + 0.006], [ry + bh * 0.17, ry + bh * 0.17], color="#BE123C", lw=1.1, zorder=5)
    ax.scatter([rx], [ry], s=26, color="#BE123C", zorder=6)
    # Compact legend on right inside plot
    ax.scatter([bx + bw * 0.70], [by + bh * 0.80], s=18, color="#2563EB", zorder=6)
    ax.text(bx + bw * 0.75, by + bh * 0.80, "Helpful", ha="left", va="center", fontsize=6.7, color="#1E3A8A", zorder=6)
    ax.scatter([bx + bw * 0.70], [by + bh * 0.60], s=18, color="#BE123C", zorder=6)
    ax.text(bx + bw * 0.75, by + bh * 0.60, "Harmful", ha="left", va="center", fontsize=6.7, color="#9F1239", zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(14.4, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # MAIN TITLE
    # =========================================================================
    ax.text(
        0.50, 0.945,
        "Causal World Model for Data Operations: Pre-Execution Consequence & Safe Decision Framework",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0F172A"
    )

    # =========================================================================
    # COLUMN 1 (LEFT, Soft Blue): 1. Pre-Execution Inputs
    # =========================================================================
    c1_x, c1_y, c1_w, c1_h = 0.022, 0.175, 0.252, 0.695
    rbox(ax, c1_x, c1_y, c1_w, c1_h, fc="#DCE8F7", ec="#5B7FA6", lw=1.8, ls="--", r=0.018, zorder=1)
    ax.text(c1_x + c1_w / 2, c1_y + c1_h - 0.048, "1. Pre-Execution Inputs",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0F172A", zorder=3)

    cards_c1 = [
        ("Dirty Table D & Task τ", "Target Col & Learner (GBDT/TabICL)", icon_dirty_table),
        ("Candidate Ops {a₁, …, aₘ}", "Reversible O1–O9 (No Op Names)", icon_candidate_ops),
        ("Change-Aware Diff {Δaᵢ}", "7-Ch Cell Diff + 32d Table Stats", icon_diff_layers),
        ("Optional Causal Graph G", "3-State Prior (Full / Half / None)", icon_causal_graph),
    ]
    card_h = 0.118
    gap = 0.026
    top_start = c1_y + c1_h - 0.105 - card_h

    for idx, (title, sub, icon_fn) in enumerate(cards_c1):
        cy = top_start - idx * (card_h + gap)
        cx = c1_x + 0.013
        cw = c1_w - 0.026
        rbox(ax, cx, cy, cw, card_h, fc="#FFFFFF", ec="#5B7FA6", lw=1.1, r=0.012, zorder=2)
        icon_fn(ax, cx + 0.027, cy + card_h / 2, s=0.036)
        ax.text(cx + 0.054, cy + card_h * 0.64, title, ha="left", va="center",
                fontsize=8.5, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(cx + 0.054, cy + card_h * 0.31, sub, ha="left", va="center",
                fontsize=7.1, color="#334155", zorder=4)
        # Arrow into Column 2
        arrow(ax, (cx + cw + 0.002, cy + card_h / 2), (0.292, cy + card_h / 2), color="#64748B", lw=1.3, ms=10)

    # =========================================================================
    # COLUMN 2 (CENTER, Soft Rose + Core Novelty Badge): 2. Causal Consequence World Model
    # =========================================================================
    c2_x, c2_y, c2_w, c2_h = 0.294, 0.175, 0.412, 0.695
    rbox(ax, c2_x, c2_y, c2_w, c2_h, fc="#F7D7DA", ec="#A4243B", lw=2.0, ls="-", r=0.018, zorder=1)
    ax.text(c2_x + c2_w / 2, c2_y + c2_h - 0.052, "2. Causal Consequence World Model (wm_v4)",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0F172A", zorder=3)

    # Overlapping "Core Novelty" Pill Badge on top-right border
    badge_w, badge_h = 0.115, 0.042
    rbox(ax, c2_x + c2_w - badge_w - 0.018, c2_y + c2_h - badge_h / 2, badge_w, badge_h,
         fc="#9B1D36", ec="none", lw=0, r=0.018, zorder=6)
    ax.text(c2_x + c2_w - badge_w / 2 - 0.018, c2_y + c2_h, "Core Novelty",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#FFFFFF", zorder=7)

    # 3 Tall White Inner Cards inside Column 2
    in_y = c2_y + 0.030
    in_h = c2_h - 0.125
    w_a, w_b, w_c = 0.112, 0.130, 0.118
    x_a = c2_x + 0.014
    x_b = x_a + w_a + 0.012
    x_c = x_b + w_b + 0.012

    # Inner Card A: Axial Table Encoder
    rbox(ax, x_a, in_y, w_a, in_h, fc="#FFFFFF", ec="#C47B86", lw=1.1, r=0.012, zorder=2)
    ax.text(x_a + w_a / 2, in_y + in_h - 0.042, "Axial Table\nEncoder", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4, linespacing=1.18)
    draw_axial_schematic(ax, x_a, in_y + 0.09, w_a, in_h - 0.18)
    ax.text(x_a + w_a / 2, in_y + 0.052, "6-Layer Alternating\nCol & Row Attn", ha="center", va="center",
            fontsize=7.6, color="#334155", zorder=4, linespacing=1.22)

    # Inner Card B: Cross-Candidate Self-Attention
    rbox(ax, x_b, in_y, w_b, in_h, fc="#FFFFFF", ec="#C47B86", lw=1.1, r=0.012, zorder=2)
    ax.text(x_b + w_b / 2, in_y + in_h - 0.042, "Cross-Candidate\nSelf-Attention", ha="center", va="center",
            fontsize=9.1, fontweight="bold", color="#0F172A", zorder=4, linespacing=1.18)
    draw_cross_candidate_schematic(ax, x_b + w_b / 2, in_y + in_h * 0.50, rx=0.043, ry=0.095)
    ax.text(x_b + w_b / 2, in_y + 0.052, "2-Layer Joint Within-Table\nCandidate Comparison", ha="center", va="center",
            fontsize=7.5, color="#334155", zorder=4, linespacing=1.22)

    # Inner Card C: Calibrated Quantile Head
    rbox(ax, x_c, in_y, w_c, in_h, fc="#FFFFFF", ec="#C47B86", lw=1.1, r=0.012, zorder=2)
    ax.text(x_c + w_c / 2, in_y + in_h - 0.042, "Calibrated\nQuantile Head", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4, linespacing=1.18)
    draw_quantile_head_schematics(ax, x_c, in_y + 0.095, w_c, in_h - 0.185)
    ax.text(x_c + w_c / 2, in_y + 0.052, "Output: Δû, [q_lo, q_hi]\n& Cell Fix Prob p_fix", ha="center", va="center",
            fontsize=7.5, color="#334155", zorder=4, linespacing=1.22)

    # Short horizontal arrows A -> B -> C
    arrow(ax, (x_a + w_a + 0.001, in_y + in_h * 0.50), (x_b - 0.001, in_y + in_h * 0.50), color="#64748B", lw=1.3, ms=9)
    arrow(ax, (x_b + w_b + 0.001, in_y + in_h * 0.50), (x_c - 0.001, in_y + in_h * 0.50), color="#64748B", lw=1.3, ms=9)

    # =========================================================================
    # COLUMN 3 (RIGHT, Soft Sage-Mint): 3. Safe Decision & Execution
    # =========================================================================
    c3_x, c3_y, c3_w, c3_h = 0.726, 0.175, 0.252, 0.695
    rbox(ax, c3_x, c3_y, c3_w, c3_h, fc="#D5EBE4", ec="#2E6F64", lw=2.0, ls="-", r=0.018, zorder=1)
    ax.text(c3_x + c3_w / 2, c3_y + c3_h - 0.048, "3. Safe Decision & Execution",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0F172A", zorder=3)

    # Top Card: Conformal Risk Filter
    r1_x, r1_y, r1_w, r1_h = c3_x + 0.015, c3_y + 0.435, c3_w - 0.030, 0.165
    rbox(ax, r1_x, r1_y, r1_w, r1_h, fc="#FFFFFF", ec="#4F8A80", lw=1.1, r=0.012, zorder=2)
    ax.text(r1_x + r1_w / 2, r1_y + r1_h * 0.78, "Conformal Risk Filter",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(r1_x + r1_w / 2, r1_y + r1_h * 0.54, "Val-Only 5-Fold CQR | 90% PI",
            ha="center", va="center", fontsize=7.9, color="#334155", zorder=4)
    # Dark teal pill inside top card
    rbox(ax, r1_x + 0.008, r1_y + 0.016, r1_w - 0.016, 0.044, fc="#2E6F64", ec="none", lw=0, r=0.014, zorder=4)
    ax.text(r1_x + r1_w / 2, r1_y + 0.038, "Abstain if q_lo* < τ_harm | Rank by Δû",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=5)

    # Middle Card: Execute Safe Op / Abstain
    r2_x, r2_y, r2_w, r2_h = c3_x + 0.015, c3_y + 0.215, c3_w - 0.030, 0.112
    rbox(ax, r2_x, r2_y, r2_w, r2_h, fc="#FFFFFF", ec="#4F8A80", lw=1.1, r=0.012, zorder=2)
    ax.text(r2_x + r2_w / 2, r2_y + r2_h * 0.65, "Execute Safe Op / Abstain",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(r2_x + r2_w / 2, r2_y + r2_h * 0.30, "Apply Top-k a*(D) or O9 No-op",
            ha="center", va="center", fontsize=7.9, color="#334155", zorder=4)

    # Bottom Card: Updated Table State D'
    r3_x, r3_y, r3_w, r3_h = c3_x + 0.015, c3_y + 0.032, c3_w - 0.030, 0.112
    rbox(ax, r3_x, r3_y, r3_w, r3_h, fc="#FFFFFF", ec="#4F8A80", lw=1.1, r=0.012, zorder=2)
    ax.text(r3_x + r3_w / 2, r3_y + r3_h * 0.65, "Updated Table State D'",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(r3_x + r3_w / 2, r3_y + r3_h * 0.30, "Higher Downstream AUC, Lower Harm",
            ha="center", va="center", fontsize=7.9, color="#334155", zorder=4)

    # Orthogonal connector from Center Card C -> Right Top Card
    ortho_arrow(
        ax,
        [(x_c + w_c + 0.001, in_y + in_h * 0.50), (0.715, in_y + in_h * 0.50), (0.715, r1_y + r1_h * 0.50), (r1_x - 0.002, r1_y + r1_h * 0.50)],
        color="#2E6F64", lw=1.5, ms=10
    )

    # Vertical dashed arrow from Top Card -> Middle Card + Left dashed query arrow
    mid_x = c3_x + c3_w / 2
    arrow(ax, (mid_x, r1_y - 0.002), (mid_x, r2_y + r2_h + 0.003), color="#2E6F64", lw=1.5, ls="--", ms=10)
    ax.text(mid_x + 0.010, (r1_y + r2_y + r2_h) / 2, "Optimal Safe Op a*",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=6)

    # Evaluate Candidate Ops dashed arrow back toward Center Column
    q_y = (r1_y + r2_y + r2_h) / 2
    arrow(ax, (mid_x - 0.006, q_y), (c3_x + 0.002, q_y), color="#2E6F64", lw=1.2, ls="--", ms=9)
    ax.text(c3_x + 0.062, q_y - 0.022, "Evaluate\nCandidate Ops", ha="center", va="center",
            fontsize=7.4, color="#1F2937", zorder=6, linespacing=1.15)

    # Solid vertical arrow Middle Card -> Bottom Card
    arrow(ax, (mid_x, r2_y - 0.002), (mid_x, r3_y + r3_h + 0.003), color="#2E6F64", lw=1.5, ms=10)

    # =========================================================================
    # BOTTOM BAR: Offline Grouped SCM Prior + Clean Dashed Feedback
    # =========================================================================
    b_w, b_h = 0.495, 0.062
    b_x, b_y = 0.252, 0.042
    rbox(ax, b_x, b_y, b_w, b_h, fc="#E8ECEF", ec="#7F8C8D", lw=1.4, r=0.024, zorder=2)
    ax.text(b_x + b_w / 2, b_y + b_h / 2,
            "Offline Grouped SCM Prior {(D, Δa, Δu, n_fix, n_harm)}  (96k Samples)",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1F2937", zorder=4)

    # Upward dashed pretraining arrow from Bottom Pill -> Center Column
    up_x = c2_x + c2_w / 2
    arrow(ax, (up_x, b_y + b_h + 0.002), (up_x, c2_y - 0.003), color="#475569", lw=1.5, ls="--", ms=11)
    ax.text(up_x + 0.012, (b_y + b_h + c2_y) / 2, "Pretrain: Pinball + Pairwise + ListNet",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color="#1F2937", zorder=5)

    # Clean dashed rollout feedback from Updated Table State D' -> Right edge of Bottom Pill
    ortho_arrow(
        ax,
        [(mid_x, r3_y - 0.002), (mid_x, b_y + b_h / 2), (b_x + b_w + 0.003, b_y + b_h / 2)],
        color="#64748B", lw=1.3, ls="--", ms=10
    )
    ax.text((b_x + b_w + mid_x) / 2, b_y + b_h / 2 + 0.022, "Multi-Step Rollout",
            ha="center", va="center", fontsize=7.6, color="#475569", zorder=5)

    # Export PNG (300 DPI), PDF (Vector), SVG (Vector)
    for ext in ["png", "pdf", "svg"]:
        out_p = FIG_DIR / f"fig_framework_overview.{ext}"
        fig.savefig(out_p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.12, facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(FIG_DIR / "fig_framework_overview.png", ART_FIG_DIR / "fig_framework_overview.png")
    print("[Framework v2] Saved top-venue fig_framework_overview.{png,pdf,svg}", flush=True)


if __name__ == "__main__":
    main()
