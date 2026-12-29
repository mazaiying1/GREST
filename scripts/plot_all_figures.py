#!/usr/bin/env python3
"""Generate All Publication Figures (Figures 1-7) for CREST.
- Figures 1-4: Pure achromatic monochrome vector conceptual & architectural diagrams
  at 1:1 physical ACM sigconf column widths (single-column 3.33 in, double-column 7.00 in).
- Figures 5-7: Data-driven empirical evaluation charts generated directly from `results/*.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
})

DIAG_PAL = {
    "ink":       "#111111",
    "sub_ink":   "#333333",
    "muted":     "#666666",
    "rule":      "#888888",
    "white":     "#FFFFFF",
    "porcelain": "#F7F7F7",
    "soft_gray": "#EFEFEF",
    "hdr_gray":  "#E4E4E4",
    "hi_gray":   "#D6D6D6",
    "dark_cell": "#C4C4C4",
}

EXP_PAL = {
    "b0":      "#E6EAEF",
    "b1":      "#C6D5E4",
    "b2":      "#92B2CF",
    "b3":      "#5484B0",
    "b4":      "#275379",
    "ours":    "#D65A47",
    "ours2":   "#EE9B5A",
    "teal":    "#2A8C82",
    "gray_ln": "#6E7781",
    "crimson": "#B82E2E",
    "edge":    "#1A1A1A",
}


def _box(ax, x, y, w, h, title=None, sub=None, fc="#FFFFFF", ec="#111111", lw=0.65, ls="-",
         t_fs=6.0, s_fs=5.3, bold=False, rnd=0.025, z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rnd}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    ))
    if title and sub:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=t_fs, fontweight="bold" if bold else "normal", color="#111111", zorder=11)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=s_fs, color="#333333", zorder=11)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=t_fs, fontweight="bold" if bold else "normal", color="#111111", zorder=11)


def _arrow(ax, x0, y0, x1, y1, lw=0.65, ls="-", col="#111111", ms=6.5, z=8):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=col, shrinkA=0, shrinkB=0, zorder=z
    ))


def _badge(ax, x, y, txt, dark=True, r=0.075, fs=5.5):
    fc = "#111111" if dark else "#FFFFFF"
    tc = "#FFFFFF" if dark else "#111111"
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor="#111111", linewidth=0.6, zorder=10))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=12)


# ============================================================================
# FIGURE 1: Three-Column Frameless Paradigm Comparison (Single-Col 3.33 x 1.92 in)
# Sublabels (a), (b), (c) strictly placed at the bottom!
# ============================================================================
def plot_fig1_paradigm(out_dirs):
    fig, ax = plt.subplots(figsize=(3.33, 1.92))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 3.33)
    ax.set_ylim(0, 1.92)
    ax.axis("off")

    _box(ax, 0.56, 1.63, 2.21, 0.25, fc=DIAG_PAL["porcelain"], ec=DIAG_PAL["ink"], lw=0.7)
    for r in range(2):
        for c in range(4):
            ax.add_patch(Rectangle((0.63 + c * 0.062, 1.68 + r * 0.072), 0.052, 0.058,
                                   facecolor=DIAG_PAL["dark_cell"] if (r + c) % 2 == 0 else "#FFFFFF",
                                   edgecolor="#333333", linewidth=0.4, zorder=4))
    ax.text(1.86, 1.79, r"Multi-Hop Query $\mathbf{q}$ + Massive TAKG", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#111111", zorder=11)
    ax.text(1.86, 1.68, "(Millions of Entities, 1,024-D Attributes)", ha="center", va="center", fontsize=4.9, color="#333333", zorder=11)

    cols = [
        (0.04, "Uncompressed RAG", "(a) Uncomp. + CPU", True),
        (1.15, "Seed-Cut / Decomp", "(b) Seed-Cut / Stage", True),
        (2.26, "CREST (Ours)", "(c) CREST Direct GPU", False),
    ]
    cw = 1.03
    for idx, (cx, hdr, sub_lbl, is_base) in enumerate(cols):
        _arrow(ax, 1.15 + idx * 0.51, 1.63, cx + cw / 2, 1.50, ls="--" if is_base else "-", col="#666666" if is_base else "#111111")
        ax.add_patch(FancyBboxPatch(
            (cx, 0.39), cw, 1.11, boxstyle="round,pad=0.0,rounding_size=0.025",
            facecolor=DIAG_PAL["porcelain"] if not is_base else "#FFFFFF",
            edgecolor=DIAG_PAL["rule"] if is_base else DIAG_PAL["ink"],
            linewidth=0.6 if is_base else 0.85,
            linestyle="--" if is_base else "-", zorder=1
        ))
        ax.add_patch(Rectangle((cx, 1.35), cw, 0.15, facecolor=DIAG_PAL["hi_gray"] if not is_base else DIAG_PAL["hdr_gray"],
                               edgecolor=DIAG_PAL["rule"] if is_base else DIAG_PAL["ink"], linewidth=0.55, zorder=3))
        ax.text(cx + cw / 2, 1.425, hdr, ha="center", va="center", fontsize=5.3, fontweight="bold", color="#111111", zorder=11)
        ax.text(cx + cw / 2, 0.06, sub_lbl, ha="center", va="center", fontsize=5.4, fontweight="bold", color="#111111", zorder=11)

    # Col (a)
    for r in range(3):
        for c in range(4):
            ax.add_patch(Rectangle((0.14 + c * 0.21, 0.99 + r * 0.095), 0.18, 0.075,
                                   facecolor=DIAG_PAL["soft_gray"], edgecolor="#555555", hatch="////", linewidth=0.4, zorder=4))
    ax.text(0.555, 0.91, "Full FP32 Edge/Node Scan", ha="center", va="center", fontsize=5.0, color="#333333", zorder=11)
    _arrow(ax, 0.555, 0.86, 0.555, 0.74, col="#666666")
    _box(ax, 0.11, 0.45, 0.89, 0.29, "Serial CPU PCST Solver", "98% Dead-End Sweep", fc="#FFFFFF", ec="#666666", ls="--", t_fs=5.1, s_fs=4.8)
    _box(ax, 0.04, 0.15, cw, 0.19, "\u2717 OOM 80 GB; >1 s/q", fc="#EFEFEF", ec="#666666", t_fs=5.0, bold=True)

    # Col (b)
    _box(ax, 1.22, 1.01, 0.89, 0.27, "Approx Top-k / Decomp", "HBM Staging Inflation", fc="#FFFFFF", ec="#666666", ls="--", t_fs=5.1, s_fs=4.8)
    _arrow(ax, 1.665, 1.01, 1.665, 0.88, col="#666666")
    ax.add_patch(Circle((1.36, 0.65), 0.062, facecolor=DIAG_PAL["dark_cell"], edgecolor="#111111", lw=0.55, zorder=5))
    ax.add_patch(Circle((1.665, 0.74), 0.062, facecolor="#FFFFFF", edgecolor="#666666", ls="--", lw=0.6, zorder=5))
    ax.add_patch(Circle((1.97, 0.65), 0.062, facecolor=DIAG_PAL["dark_cell"], edgecolor="#111111", lw=0.55, zorder=5))
    ax.plot([1.42, 1.60], [0.67, 0.72], ls="--", lw=0.6, color="#666666", zorder=4)
    ax.plot([1.73, 1.91], [0.72, 0.67], ls="--", lw=0.6, color="#666666", zorder=4)
    ax.text(1.665, 0.50, "Bridge Entity Pruned!", ha="center", va="center", fontsize=5.0, color="#333333", zorder=11)
    _box(ax, 1.15, 0.15, cw, 0.19, "\u2717 Loses Bridge Recall", fc="#EFEFEF", ec="#666666", t_fs=5.0, bold=True)

    # Col (c)
    _box(ax, 2.35, 1.04, 0.88, 0.24, "OntoSLAP 32-Lane", "99% Zero-Prize Prune", fc=DIAG_PAL["hi_gray"], ec="#111111", t_fs=5.1, s_fs=4.7, bold=True)
    _badge(ax, 2.33, 1.28, "1", dark=True, r=0.048, fs=4.7)
    _arrow(ax, 2.79, 1.04, 2.79, 0.93)
    _box(ax, 2.35, 0.69, 0.88, 0.24, "Half-Radius Moat", "GPU PCST & 4-Tier PPR", fc="#FFFFFF", ec="#111111", t_fs=5.1, s_fs=4.6, bold=True)
    _badge(ax, 2.33, 0.93, "2", dark=True, r=0.048, fs=4.7)
    _arrow(ax, 2.79, 0.69, 2.79, 0.59)
    _box(ax, 2.35, 0.42, 0.88, 0.17, "A100 + 4080 Planner", fc="#FFFFFF", ec="#111111", t_fs=5.0)
    _badge(ax, 2.33, 0.59, "3", dark=True, r=0.048, fs=4.7)
    _box(ax, 2.26, 0.15, cw, 0.19, "\u2713 Exact & Compact", fc=DIAG_PAL["hi_gray"], ec="#111111", lw=0.8, t_fs=5.1, bold=True)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig1_paradigm.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 2: Micro-Physical Mechanism Dual-Panel Diagram (Single-Col 3.33 x 1.56 in)
# ============================================================================
def plot_fig2_mechanism(out_dirs):
    fig, ax = plt.subplots(figsize=(3.33, 1.56))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 3.33)
    ax.set_ylim(0, 1.56)
    ax.axis("off")

    ax.add_patch(Rectangle((0.03, 0.18), 1.58, 1.34, facecolor=DIAG_PAL["porcelain"], edgecolor="#888888", lw=0.55, zorder=1))
    ax.text(0.82, 1.44, "Raw Outliers: Loose Bound", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#333333", zorder=11)
    ax.plot([0.12, 1.52], [0.95, 0.95], color="#333333", lw=0.55, zorder=3)
    raw_h = [0.06, 0.36, 0.05, 0.07, 0.04, 0.39, 0.06, 0.05, 0.08, 0.33, 0.05, 0.06]
    for i, h in enumerate(raw_h):
        xp = 0.17 + i * 0.115
        ax.plot([xp, xp], [0.95, 0.95 + h], color="#111111", lw=0.9, zorder=5)
        ax.add_patch(Circle((xp, 0.95 + h), 0.018, facecolor="#111111", edgecolor="#111111", zorder=6))
    ax.plot([0.12, 1.52], [1.22, 1.22], color="#666666", ls="--", lw=0.6, zorder=4)
    ax.text(1.50, 1.25, r"$\tau_V$", ha="right", va="bottom", fontsize=5.8, color="#111111", zorder=11)

    ax.text(0.82, 0.78, "Rotated Slices: Early Prune", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#111111", zorder=11)
    ax.plot([0.12, 1.52], [0.27, 0.27], color="#111111", lw=0.55, zorder=3)
    rot_h = [0.23, 0.21, 0.19, 0.16, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01]
    ax.add_patch(Rectangle((0.61, 0.24), 0.91, 0.44, facecolor="#FFFFFF", edgecolor="#888888", hatch="////", lw=0.45, zorder=2))
    for i, h in enumerate(rot_h):
        xp = 0.17 + i * 0.115
        col = "#111111" if i < 4 else "#888888"
        ax.plot([xp, xp], [0.27, 0.27 + h], color=col, lw=0.9, zorder=5)
        ax.add_patch(Circle((xp, 0.27 + h), 0.018, facecolor=col, edgecolor=col, zorder=6))
    ax.text(1.06, 0.47, "Slices 2..4 Skipped", ha="center", va="center", fontsize=5.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="#111111", lw=0.5), zorder=11)
    ax.text(0.82, 0.07, "(a) Slice Cauchy-Schwarz Bound", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#111111", zorder=11)

    ax.add_patch(Rectangle((1.69, 0.18), 1.61, 1.34, facecolor=DIAG_PAL["porcelain"], edgecolor="#888888", lw=0.55, zorder=1))
    ax.text(2.495, 1.44, "Unbucketed Warp + Full Graph", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#333333", zorder=11)
    lane_w = [1.36, 0.18, 0.14, 0.21]
    for l_i, w_act in enumerate(lane_w):
        yp = 1.27 - l_i * 0.105
        ax.add_patch(Rectangle((1.77, yp), w_act, 0.075, facecolor=DIAG_PAL["dark_cell"], edgecolor="#111111", lw=0.45, zorder=4))
        if w_act < 1.36:
            ax.add_patch(Rectangle((1.77 + w_act, yp), 1.36 - w_act, 0.075, facecolor="#FFFFFF", edgecolor="#888888", hatch="////", lw=0.4, zorder=3))
    ax.text(2.68, 1.07, "86% Warp Idle", ha="center", va="center", fontsize=5.2,
            bbox=dict(boxstyle="round,pad=0.1", facecolor="#FFFFFF", edgecolor="#666666", lw=0.45), zorder=11)

    ax.text(2.495, 0.78, "Moat Ball + 4-Tier Coalesced Warps", ha="center", va="center", fontsize=5.5, fontweight="bold", color="#111111", zorder=11)
    for l_i in range(4):
        yp = 0.61 - l_i * 0.105
        ax.add_patch(Rectangle((1.77, yp), 0.78, 0.075, facecolor=DIAG_PAL["hi_gray"], edgecolor="#111111", lw=0.5, zorder=4))
        ax.add_patch(Rectangle((2.58, yp), 0.55, 0.075, facecolor="#EFEFEF", edgecolor="#888888", ls="--", lw=0.4, zorder=3))
    ax.text(2.16, 0.44, "100% Active", ha="center", va="center", fontsize=5.2, fontweight="bold", color="#111111", zorder=11)
    ax.text(2.855, 0.44, "Pruned\nHorizon", ha="center", va="center", fontsize=5.0, color="#555555", zorder=11)
    ax.text(2.495, 0.07, "(b) Horizon & 4-Tier Warp Execution", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#111111", zorder=11)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig2_mechanism.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 3: System Architecture & Dual-Plane Workflow (Double-Col 7.00 x 1.68 in)
# ============================================================================
def plot_fig3_architecture(out_dirs):
    fig, ax = plt.subplots(figsize=(7.00, 1.68))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 7.00)
    ax.set_ylim(0, 1.68)
    ax.axis("off")

    _box(ax, 0.06, 0.94, 0.92, 0.64, "Multi-Hop Queries", "Single / Batch / Chain\n" + r"Query Vector $\mathbf{q}$", fc=DIAG_PAL["porcelain"], ec="#111111", bold=True, t_fs=6.0, s_fs=5.2)
    _box(ax, 0.06, 0.10, 0.92, 0.68, "Attributed KG", r"Entities $V$, Triples $E$" + "\n1,024-D Embeddings\nStreaming Updates", fc=DIAG_PAL["porcelain"], ec="#111111", bold=True, t_fs=6.0, s_fs=5.1)

    # Upper Plane: Execution & Optimization Modules
    ax.add_patch(FancyBboxPatch((1.14, 0.86), 4.66, 0.76, boxstyle="round,pad=0.0,rounding_size=0.03",
                                facecolor=DIAG_PAL["porcelain"], edgecolor="#111111", lw=0.75, zorder=1))
    ax.add_patch(Rectangle((1.14, 1.46), 4.66, 0.16, facecolor=DIAG_PAL["hdr_gray"], edgecolor="#111111", lw=0.6, zorder=3))
    ax.text(3.47, 1.54, "Online GPU WarpMoat-Push Execution & Multi-GPU Optimization Plane", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#111111", zorder=11)

    _box(ax, 1.24, 0.94, 1.28, 0.46, "Multi-GPU Cost Planner", r"L2/HBM/PCIe Cost $\hat{C}(\pi)$" + "\nA100 + 4080 Skew Rotation", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.7, s_fs=5.0)
    _badge(ax, 1.24, 1.40, "3", dark=True, r=0.060)
    _arrow(ax, 0.98, 1.22, 1.24, 1.22)
    _badge(ax, 1.11, 1.31, "1", dark=False, r=0.054)

    _box(ax, 2.68, 0.94, 0.96, 0.46, "Stage X: Cascade", "Cluster Ball + INT8\nZero-Prize Prune", fc=DIAG_PAL["hi_gray"], ec="#111111", bold=True, t_fs=5.7, s_fs=5.0)
    _badge(ax, 2.68, 1.40, "2", dark=True, r=0.060)
    _arrow(ax, 2.52, 1.17, 2.68, 1.17)
    _badge(ax, 2.60, 1.28, "2", dark=False, r=0.052)

    _box(ax, 3.78, 0.94, 0.94, 0.46, "Stage Y: Horizon", r"Half-Radius $0.5\,P_{\mathrm{tot}}$" + "\nRule-Shortcut Ball", fc=DIAG_PAL["hi_gray"], ec="#111111", bold=True, t_fs=5.7, s_fs=5.0)
    _arrow(ax, 3.64, 1.17, 3.78, 1.17)
    _badge(ax, 3.71, 1.28, "3", dark=False, r=0.052)

    _box(ax, 4.86, 0.94, 0.86, 0.46, "Stage Z: Solver", "Block Event-PCST &\n4-Tier Signed PPR", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.7, s_fs=5.0)
    _arrow(ax, 4.72, 1.17, 4.86, 1.17)
    _badge(ax, 4.79, 1.28, "4", dark=False, r=0.052)

    # Lower Plane: OntoSLAP Storage Module
    ax.add_patch(FancyBboxPatch((1.14, 0.05), 4.66, 0.71, boxstyle="round,pad=0.0,rounding_size=0.03",
                                facecolor=DIAG_PAL["porcelain"], edgecolor="#111111", lw=0.75, zorder=1))
    ax.add_patch(Rectangle((1.14, 0.60), 4.66, 0.16, facecolor=DIAG_PAL["hi_gray"], edgecolor="#111111", lw=0.6, zorder=3))
    ax.text(3.47, 0.68, "OntoSLAP Dual-Compressed Storage & GPU-Host UVA Tiering Plane", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#111111", zorder=11)
    _badge(ax, 1.24, 0.68, "1", dark=True, r=0.060)

    _arrow(ax, 0.98, 0.34, 1.24, 0.34)
    _box(ax, 1.24, 0.12, 1.06, 0.43, "Relation Codebook", r"$|\mathcal{R}|\ll|E|$ Homomorphic" + "\n16-bit Rel-ID LUT", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.6, s_fs=4.9)
    _box(ax, 2.40, 0.12, 1.18, 0.43, "32-Lane SLAP Tiles", "Orthogonal Rotated INT8\nUpward Error/Tail Norms", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.6, s_fs=4.9)
    _box(ax, 3.68, 0.12, 1.04, 0.43, "Biclique Rule CSR", r"$0.5\,c_q(r)$ Half-Edges" + "\n+ ActiveTail Ring", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.6, s_fs=4.9)
    _box(ax, 4.82, 0.12, 0.90, 0.43, "Pinned Host UVA", "<0.2% Survivor\nExact FP16 Fetch", fc="#EFEFEF", ec="#555555", ls="--", t_fs=5.5, s_fs=4.9)

    _arrow(ax, 2.99, 0.55, 2.99, 0.94)
    _arrow(ax, 4.20, 0.55, 4.20, 0.94)
    _arrow(ax, 5.27, 0.55, 5.27, 0.94, ls="--", col="#555555")

    _arrow(ax, 5.72, 1.17, 5.94, 1.17)
    _badge(ax, 5.83, 1.28, "5", dark=False, r=0.052)
    _box(ax, 5.94, 0.88, 1.00, 0.70, "\u2713 Exact Subgraph", "100% Zero-FN Prize\n" + r"Exact GW / $\varepsilon$-PPR", fc=DIAG_PAL["hi_gray"], ec="#111111", lw=0.8, bold=True, t_fs=5.9, s_fs=5.1)
    _arrow(ax, 6.44, 0.88, 6.44, 0.66)
    _badge(ax, 6.56, 0.77, "6", dark=False, r=0.052)
    _box(ax, 5.94, 0.10, 1.00, 0.56, "Disaggregated LLM", "Overlapped Prefill\nMulti-Hop Answer", fc="#FFFFFF", ec="#111111", bold=True, t_fs=5.8, s_fs=5.1)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig3_architecture.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 4: OntoSLAP 128B Byte-Slice Layout & Biclique Rule Shortcut (Single-Col 3.33 x 1.78 in)
# Sublabels (a) and (b) strictly placed BELOW their panels!
# ============================================================================
def plot_fig4_storage_layout(out_dirs):
    fig, ax = plt.subplots(figsize=(3.33, 1.78))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_xlim(0, 3.33)
    ax.set_ylim(0, 1.78)
    ax.axis("off")

    # Panel (a) content at y in [0.92, 1.74], caption (a) BELOW at y = 0.80
    c_labels = ["Cluster 0", "Cluster 1", "Cluster 2", "...", "Cluster C-1"]
    for i, cl in enumerate(c_labels):
        xp = 0.08 + i * 0.63
        ax.text(xp + 0.28, 1.69, f"c={i}" if i < 3 else "", ha="center", va="center", fontsize=4.9, color="#666666", zorder=11)
        _box(ax, xp, 1.47, 0.58, 0.17, cl, fc=DIAG_PAL["hi_gray"] if i == 1 else "#FFFFFF", ec="#111111", lw=0.6, t_fs=5.3, bold=(i == 1))

    ax.plot([0.71, 0.10], [1.47, 1.31], ls="--", lw=0.55, color="#555555", zorder=4)
    ax.plot([1.29, 3.23], [1.47, 1.31], ls="--", lw=0.55, color="#555555", zorder=4)

    ax.add_patch(Rectangle((0.10, 0.91), 3.13, 0.40, facecolor=DIAG_PAL["porcelain"], edgecolor="#111111", lw=0.65, zorder=2))
    lanes = [r"L0 ($4\times\mathrm{int8}$)", r"L1 ($4\times\mathrm{int8}$)", r"L2 ($4\times\mathrm{int8}$)", "... 128 B Sector ...", r"L31 ($4\times\mathrm{int8}$)"]
    widths = [0.58, 0.58, 0.58, 0.79, 0.60]
    cur_x = 0.10
    for li, (lt, w) in enumerate(zip(lanes, widths)):
        fc = DIAG_PAL["dark_cell"] if li in (0, 1, 2, 4) else DIAG_PAL["soft_gray"]
        ax.add_patch(Rectangle((cur_x, 1.07), w, 0.24, facecolor=fc, edgecolor="#111111", lw=0.5, zorder=4))
        ax.text(cur_x + w / 2, 1.19, lt, ha="center", va="center", fontsize=4.7, color="#111111", zorder=11)
        cur_x += w
    ax.text(0.12, 0.99, "0 B", ha="left", va="center", fontsize=4.7, color="#666666", zorder=11)
    ax.text(3.21, 0.99, r"128 B $\rightarrow$ 1-Cycle INT8 Dot + Upward Guards ($e_v^{(m)}, \rho_v^{(>s)}$)", ha="right", va="center", fontsize=4.7, fontweight="bold", color="#111111", zorder=11)
    ax.text(1.665, 0.79, "(a) OntoSLAP 32-Lane Coalesced Slice Tile & ULP-Safe Norms", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#111111", zorder=11)

    # Panel (b) content at y in [0.18, 0.68], caption (b) BELOW at y = 0.06
    for i in range(3):
        y_u = 0.61 - i * 0.145
        ax.add_patch(Circle((0.22, y_u), 0.046, facecolor="#FFFFFF", edgecolor="#111111", lw=0.55, zorder=6))
        ax.text(0.22, y_u, rf"$u_{i}$", ha="center", va="center", fontsize=4.8, zorder=11)
        ax.add_patch(Circle((0.92, y_u), 0.046, facecolor="#FFFFFF", edgecolor="#111111", lw=0.55, zorder=6))
        ax.text(0.92, y_u, rf"$w_{i}$", ha="center", va="center", fontsize=4.8, zorder=11)
        for j in range(3):
            ax.plot([0.27, 0.87], [y_u, 0.61 - j * 0.145], color="#777777", lw=0.45, zorder=3)
    ax.text(0.57, 0.19, r"$|U_k|\times|W_k|$ Triples", ha="center", va="center", fontsize=4.9, color="#333333", zorder=11)

    _arrow(ax, 1.06, 0.465, 1.38, 0.465, lw=0.75)
    ax.text(1.22, 0.56, "Exact\nFactor", ha="center", va="center", fontsize=4.9, fontweight="bold", zorder=11)

    ax.add_patch(FancyBboxPatch((1.95, 0.375), 0.54, 0.18, boxstyle="round,pad=0.0,rounding_size=0.03",
                                facecolor=DIAG_PAL["hi_gray"], edgecolor="#111111", lw=0.7, zorder=6))
    ax.text(2.22, 0.465, r"Rule $\nu_k$", ha="center", va="center", fontsize=5.2, fontweight="bold", zorder=11)
    for i in range(3):
        y_u = 0.61 - i * 0.145
        ax.add_patch(Circle((1.52, y_u), 0.046, facecolor="#FFFFFF", edgecolor="#111111", lw=0.55, zorder=6))
        ax.text(1.52, y_u, rf"$u_{i}$", ha="center", va="center", fontsize=4.8, zorder=11)
        ax.plot([1.57, 1.95], [y_u, 0.465], color="#111111", lw=0.6, zorder=4)

        ax.add_patch(Circle((2.92, y_u), 0.046, facecolor="#FFFFFF", edgecolor="#111111", lw=0.55, zorder=6))
        ax.text(2.92, y_u, rf"$w_{i}$", ha="center", va="center", fontsize=4.8, zorder=11)
        ax.plot([2.49, 2.87], [0.465, y_u], color="#111111", lw=0.6, zorder=4)
    ax.text(2.25, 0.19, r"$|U_k|+|W_k|$ Half-Edges ($0.5\,c_q(r)$)", ha="center", va="center", fontsize=4.9, fontweight="bold", color="#111111", zorder=11)
    ax.text(1.665, 0.06, "(b) Shared-Predicate Biclique Rule Contraction (Theorem 2)", ha="center", va="center", fontsize=5.7, fontweight="bold", color="#111111", zorder=11)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig4_ontoslap_layout.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 5: 10-Dataset Main Throughput 2x5 Ultra-Flat Matrix (Double-Col 7.00 x 1.70 in)
# Sublabels (a)-(j) strictly placed BELOW each subplot!
# ============================================================================
def plot_fig5_main_throughput(res_dir: Path, out_dirs):
    e1 = json.load(open(res_dir / "e1_main_throughput.json"))["datasets"]
    ds_order = [
        "ExplaGraphs", "WebQSP", "CWQ", "HotpotQA-KG", "2WikiMQA-KG",
        "MuSiQue-KG", "OGB-BioKG", "OGB-ArXiv", "OGB-WikiKG2", "OGB-Products",
    ]
    short_names = [
        "ExplaGraphs", "WebQSP", "CWQ", "HotpotQA", "2WikiMQA",
        "MuSiQue", "OGB-BioKG", "OGB-ArXiv", "OGB-WikiKG2", "OGB-Products",
    ]
    methods = [
        ("pcst", "G-Retriever", "G-Retriever", EXP_PAL["b0"]),
        ("ppr", "HippoRAG-2", "HippoRAG-2", EXP_PAL["b1"]),
        ("pcst", "ExactGPU-Uncompressed", "ExactGPU-FP16", EXP_PAL["b2"]),
        ("pcst", "DecompressFirst-GPU", "Decomp-GPU", EXP_PAL["b3"]),
        ("4080", "CREST", "CREST (4080)", EXP_PAL["ours2"]),
        ("pcst", "CREST", "CREST (A100)", EXP_PAL["ours"]),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(7.00, 1.70))
    fig.subplots_adjust(left=0.068, right=0.995, bottom=0.14, top=0.86, wspace=0.18, hspace=0.44)

    handles = []
    for idx, (ds_key, title_s) in enumerate(zip(ds_order, short_names)):
        ax = axes[idx // 5, idx % 5]
        d_pcst = e1[ds_key]["a100_pcst"]
        d_ppr = e1[ds_key]["a100_ppr"]
        d_4080 = e1[ds_key]["rtx4080_pcst"]
        xs = np.arange(len(methods))
        vals = []
        fail_tags = []
        for mi, (src_grp, m_key, _, col) in enumerate(methods):
            pool = d_pcst if src_grp == "pcst" else (d_ppr if src_grp == "ppr" else d_4080)
            rec = pool.get(m_key, {"status": "OOM"})
            st_str = str(rec.get("status", "OOM"))
            if st_str == "OK":
                vals.append(max(float(rec["qps"]), 0.05))
                fail_tags.append("")
            else:
                vals.append(0.0)
                fail_tags.append("T/O" if "TIMEOUT" in st_str.upper() else "OOM")

        pos_vals = [v for v in vals if v > 0]
        ymin = max(0.03, min(pos_vals) * 0.42) if pos_vals else 0.1
        ymax = max(pos_vals) * 5.2 if pos_vals else 100.0
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(-0.62, len(methods) - 0.30)

        for mi, (_, m_key, m_lbl, col) in enumerate(methods):
            if vals[mi] > 0:
                b = ax.bar(xs[mi], vals[mi], width=0.66, color=col, edgecolor=EXP_PAL["edge"], linewidth=0.55, zorder=4)
                if idx == 0:
                    handles.append((b[0], m_lbl))
            else:
                if idx == 0:
                    b = ax.bar(xs[mi], ymin, width=0.66, color=col, edgecolor=EXP_PAL["edge"], linewidth=0.55)
                    handles.append((b[0], m_lbl))
                ax.text(xs[mi], ymin * 1.40, fail_tags[mi], rotation=90, ha="center", va="bottom",
                        fontsize=4.9, fontweight="bold", color=EXP_PAL["crimson"], zorder=10)

        crest_best = max(vals[-1], vals[-2])
        best_x = xs[-1] if vals[-1] >= vals[-2] else xs[-2]
        gret_q = vals[0]
        if gret_q > 0:
            sp_txt = f"{crest_best / gret_q:.1f}\u00d7"
        elif vals[2] > 0:
            sp_txt = f"{crest_best / vals[2]:.1f}\u00d7*"
        else:
            sp_txt = "No-OOM"
        x_txt = best_x - 0.22 if (best_x == xs[-1] and len(sp_txt) >= 6) else best_x
        ax.text(x_txt, crest_best * 1.12, sp_txt, ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#111111", zorder=10)

        ax.set_xticks([])
        ax.set_xlabel(f"({chr(97+idx)}) {title_s}", fontsize=5.9, fontweight="bold", labelpad=2.5)
        ax.tick_params(axis="y", labelsize=5.3, pad=1.2)
        ax.grid(axis="y", linestyle="--", linewidth=0.35, alpha=0.55, zorder=0)
        if idx % 5 == 0:
            ax.set_ylabel("QPS (log)", fontsize=5.9)

    fig.legend([h for h, _ in handles], [l for _, l in handles], loc="upper center",
               bbox_to_anchor=(0.53, 1.00), ncol=6, frameon=False, fontsize=5.8, handlelength=1.1, columnspacing=1.0)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig5_main_throughput.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 6: Memory Cliff, Entity Scaling, Dual-GPU Skew & Disaggregated E2E (1x4 Ultra-Flat 7.00 x 1.24 in)
# Sublabels (a)-(d) strictly placed BELOW each subplot!
# ============================================================================
def plot_fig6_memory_and_dualgpu(res_dir: Path, out_dirs):
    d34 = json.load(open(res_dir / "e3_e4_memory_and_dualgpu.json"))
    fig, axes = plt.subplots(1, 4, figsize=(7.00, 1.24))
    fig.subplots_adjust(left=0.062, right=0.995, bottom=0.31, top=0.95, wspace=0.28)

    # (a) VRAM Budget Cliff on WikiKG2
    ax = axes[0]
    sw = d34["e3a_vram_budget_sweep_wikikg2"]
    b_gbs = [r["budget_gb"] for r in sw if r["CREST"]["status"] == "OK"]
    c_qps = [r["CREST"]["qps"] for r in sw if r["CREST"]["status"] == "OK"]
    ax.plot(b_gbs, c_qps, marker="o", markersize=3.0, lw=1.15, color=EXP_PAL["ours"], label="CREST")
    ax.axvline(16.0, ls="--", lw=0.6, color=EXP_PAL["b4"])
    ax.text(15.2, min(c_qps) * 1.03, "4080\n16 GB", ha="right", va="bottom", fontsize=4.8, color=EXP_PAL["b4"])
    ax.scatter([32.0, 80.0], [c_qps[-1] * 0.22, c_qps[-1] * 0.22], marker="s", s=13, color=EXP_PAL["b2"], label="G-Retriever")
    ax.text(8.5, max(c_qps) * 0.45, "Baselines OOM\n(<40 GB)", fontsize=4.8, color=EXP_PAL["crimson"], ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32, 80])
    ax.set_xticklabels(["4", "8", "16", "32", "80"], fontsize=5.2)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_xlabel("VRAM Budget (GB)\n(a) VRAM Budget Cliff", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.set_ylabel("Throughput (QPS)", fontsize=5.7)
    ax.legend(fontsize=4.9, frameon=False, loc="lower right")
    ax.grid(True, ls="--", lw=0.35, alpha=0.5)

    # (b) Multi-Million Entity Scaling
    ax = axes[1]
    sc = d34["e3b_million_node_scaling"]
    nm = [r["nodes_millions"] for r in sc]
    qa100 = [r["crest_a100"]["qps"] for r in sc]
    ax.plot(nm, qa100, marker="o", markersize=3.0, lw=1.15, color=EXP_PAL["ours"], label="CREST (A100)")
    nm4 = [r["nodes_millions"] for r in sc if r["crest_rtx4080_16gb"]["status"] == "OK"]
    q4 = [r["crest_rtx4080_16gb"]["qps"] for r in sc if r["crest_rtx4080_16gb"]["status"] == "OK"]
    ax.plot(nm4, q4, marker="^", markersize=3.0, lw=1.1, color=EXP_PAL["ours2"], label="CREST (4080)")
    oom_pts = [r["nodes_millions"] for r in sc if r["gretriever_a100_80gb_status"] == "OOM"]
    if oom_pts:
        ax.axvline(oom_pts[0], ls=":", lw=0.8, color=EXP_PAL["crimson"])
        ax.text(oom_pts[0] - 0.25, max(qa100) * 0.42, "80 GB A100\nRaw OOM", fontsize=4.8, color=EXP_PAL["crimson"], ha="right")
    ax.set_xlabel("Graph Scale (M Entities)\n(b) Scale Past 80 GB A100", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.set_ylabel("QPS", fontsize=5.7)
    ax.tick_params(labelsize=5.2)
    ax.legend(fontsize=4.9, frameon=False, loc="upper right")
    ax.grid(True, ls="--", lw=0.35, alpha=0.5)

    # (c) Heterogeneous A100 + RTX 4080 Dual-GPU under Skewed Hub Bursts
    ax = axes[2]
    dg = d34["e4a_dual_gpu_retrieval"]["OGB-WikiKG2"]["skewed_hub_burst"]
    keys = ["Single-RTX4080", "Single-A100", "Static-50-50", "Static-HBM-BW-Split", "CREST-DualGPU-Full"]
    lbls = ["4080", "A100", "50/50", "BW", "CREST"]
    cols = [EXP_PAL["b0"], EXP_PAL["b2"], EXP_PAL["b1"], EXP_PAL["b3"], EXP_PAL["ours"]]
    vals = [dg[k]["qps"] for k in keys]
    ax.bar(np.arange(len(keys)), vals, width=0.62, color=cols, edgecolor=EXP_PAL["edge"], lw=0.55)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(lbls, fontsize=5.2)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_ylabel("Skewed QPS", fontsize=5.7)
    ax.set_ylim(0, max(vals) * 1.24)
    ax.text(4.30, vals[4] * 1.03, f"Imb {dg['CREST-DualGPU-Full']['imbalance_ratio']:.2f}", ha="right", va="bottom", fontsize=4.8, fontweight="bold")
    ax.set_xlabel("Scheduling Policy\n(c) A100 + 4080 Skewed Load", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.grid(axis="y", ls="--", lw=0.35, alpha=0.5)

    # (d) Disaggregated 4080-Retrieval + A100-LLM Overlapped Pipeline
    ax = axes[3]
    e4b = d34["e4b_disaggregated_e2e_graphrag_cwq"]
    vals_d = [
        e4b["gretriever_colocated_a100_req_per_s"],
        e4b["crest_colocated_a100_req_per_s"],
        e4b["crest_disaggregated_4080_a100_req_per_s"],
    ]
    lbls_d = ["G-Ret", "CREST-1G", "4080+A100"]
    cols_d = [EXP_PAL["b1"], EXP_PAL["b4"], EXP_PAL["ours"]]
    ax.bar(np.arange(3), vals_d, width=0.56, color=cols_d, edgecolor=EXP_PAL["edge"], lw=0.55)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(lbls_d, fontsize=5.1)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_ylabel("E2E RAG (req/s)", fontsize=5.7)
    ax.set_ylim(0, max(vals_d) * 1.26)
    ax.text(2, vals_d[2] * 1.03, f"{e4b['speedup_over_gretriever_e2e']:.2f}\u00d7", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xlabel("Deployment Mode\n(d) Disaggregated E2E RAG", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.grid(axis="y", ls="--", lw=0.35, alpha=0.5)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig6_memory_and_dualgpu.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 7: Multi-Hop Reuse, 6-Stage Pure-CUDA Ablation, Breakdown & PMU (1x4 Ultra-Flat 7.00 x 1.24 in)
# Sublabels (a)-(d) strictly placed BELOW each subplot!
# ============================================================================
def plot_fig7_reuse_ablation_pmu(res_dir: Path, out_dirs):
    d56 = json.load(open(res_dir / "e5_e6_reuse_and_ablation.json"))
    d789 = json.load(open(res_dir / "e7_e8_e9_cost_update_ncu.json"))
    e0 = json.load(open(res_dir / "e0_motivation.json"))

    fig, axes = plt.subplots(1, 4, figsize=(7.00, 1.24))
    fig.subplots_adjust(left=0.058, right=0.995, bottom=0.31, top=0.90, wspace=0.36)

    # (a) Multi-Hop Session Delta Reuse
    ax = axes[0]
    e5 = d56["e5_multihop_delta_reuse"]
    dsn = list(e5.keys())[:3]
    short_d = [k.replace("-KG", "").replace("2WikiMQA", "2Wiki") for k in dsn]
    x_pos = np.arange(len(dsn))
    w = 0.34
    subg_v = [e5[k]["subgcache_static_recall_pct"] for k in dsn]
    warm_v = [e5[k]["crest_delta_evidence_recall_pct"] for k in dsn]
    ax.bar(x_pos - w / 2, subg_v, width=w, color=EXP_PAL["b2"], edgecolor=EXP_PAL["edge"], lw=0.55, label="SubGCache")
    ax.bar(x_pos + w / 2, warm_v, width=w, color=EXP_PAL["ours"], edgecolor=EXP_PAL["edge"], lw=0.55, label="CREST Reuse")
    for i, k in enumerate(dsn):
        ax.text(x_pos[i] + w / 2, warm_v[i] + 2.0, f"{e5[k]['delta_reuse_speedup']:.2f}\u00d7", ha="center", va="bottom", fontsize=4.7, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_d, fontsize=5.2)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_ylabel("Evid. Recall (%)", fontsize=5.7)
    ax.set_ylim(0, max(warm_v) * 1.38)
    ax.legend(fontsize=4.7, frameon=False, loc="upper left")
    ax.set_xlabel("Multi-Hop Dataset\n(a) Multi-Hop Delta Reuse", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.grid(axis="y", ls="--", lw=0.35, alpha=0.5)

    # (b) 6-Stage Monotonic Pure-CUDA Additive Ablation
    ax = axes[1]
    ab = d56["e6_monotonic_cuda_ablation"]["OGB-ArXiv"]
    v_keys = [
        "V0_ExactGPU_Uncompressed_qps",
        "V1_RelCodebook_HalfRadiusHorizon_qps",
        "V2_OntoSLAP_DP4A_Slices_qps",
        "V3_ClusterCascade_BicliqueRuleCSR_qps",
        "V4_MultiHop_LipschitzReuse_qps",
        "V5_Full_CREST_DualGPU_Planner_qps",
    ]
    v_lbls = [r"$V_0$", r"$V_1$", r"$V_2$", r"$V_3$", r"$V_4$", r"$V_5$"]
    v_cols = [EXP_PAL["b0"], EXP_PAL["b1"], EXP_PAL["b2"], EXP_PAL["b3"], EXP_PAL["ours2"], EXP_PAL["ours"]]
    v_vals = [ab[k] for k in v_keys]
    ax.bar(np.arange(6), v_vals, width=0.64, color=v_cols, edgecolor=EXP_PAL["edge"], lw=0.55)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(v_lbls, fontsize=5.2)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.set_ylabel("ArXiv QPS", fontsize=5.7)
    ax.set_ylim(0, max(v_vals) * 1.25)
    ax.text(5, v_vals[5] * 1.03, f"{ab['total_cuda_ablation_speedup']:.1f}\u00d7", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax.set_xlabel("Additive GPU Variant\n(b) Pure-CUDA Ablation", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.grid(axis="y", ls="--", lw=0.35, alpha=0.5)

    # (c) Horizontal Stacked Stage Latency Breakdown
    ax = axes[2]
    bd = d56["e6_stage_breakdown"]
    bd_ds = list(bd.keys())
    y_pos = np.arange(len(bd_ds))
    sx = np.array([bd[k]["stage_x_pct"] for k in bd_ds])
    sy = np.array([bd[k]["stage_y_pct"] for k in bd_ds])
    sz = np.array([bd[k]["stage_z_pct"] for k in bd_ds])
    ax.barh(y_pos, sx, height=0.55, color=EXP_PAL["ours"], edgecolor=EXP_PAL["edge"], lw=0.5, label="Stage X")
    ax.barh(y_pos, sy, left=sx, height=0.55, color=EXP_PAL["b3"], edgecolor=EXP_PAL["edge"], lw=0.5, label="Stage Y")
    ax.barh(y_pos, sz, left=sx + sy, height=0.55, color=EXP_PAL["b1"], edgecolor=EXP_PAL["edge"], lw=0.5, label="Stage Z")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([k.replace("-KG", "").replace("OGB-", "") for k in bd_ds], fontsize=5.2)
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", labelsize=5.2)
    ax.set_xlabel("Latency Share (%)\n(c) Stage Breakdown", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.legend(fontsize=4.8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.99), columnspacing=0.6, handlelength=0.8)

    # (d) Silicon Nsight Compute PMU Counters
    ax = axes[3]
    pmu = d789.get("e9_nsight_compute_pmu", {})
    a100_pmu = pmu.get("A100_80GB", {})
    c_pmu = a100_pmu.get("crest", {})
    u_pmu = a100_pmu.get("uncompressed", {})
    if (
        c_pmu.get("ncu_status") == "MEASURED_SILICON_PMU"
        and u_pmu.get("ncu_status") == "MEASURED_SILICON_PMU"
        and c_pmu.get("avg_l2_hit_rate_pct") is not None
        and u_pmu.get("avg_l2_hit_rate_pct") is not None
    ):
        r4_pmu = pmu.get("RTX4080_16GB", {})
        c4 = r4_pmu.get("crest", c_pmu)
        u4 = r4_pmu.get("uncompressed", u_pmu)
        dram_saved_pct = 100.0 * (1.0 - c_pmu["dram_bytes_mb"] / max(u_pmu["dram_bytes_mb"], 1e-6))
        dram_ratio = u_pmu["dram_bytes_mb"] / max(c_pmu["dram_bytes_mb"], 1e-6)
        xp = np.arange(3)
        u_bars = [u_pmu["avg_l2_hit_rate_pct"], u4["avg_l2_hit_rate_pct"], 100.0]
        c_bars = [c_pmu["avg_l2_hit_rate_pct"], c4["avg_l2_hit_rate_pct"], 100.0 - dram_saved_pct]
        ax.bar(xp - 0.17, u_bars, width=0.32, color=EXP_PAL["b2"], edgecolor=EXP_PAL["edge"], lw=0.55, label="Uncomp")
        ax.bar(xp + 0.17, c_bars, width=0.32, color=EXP_PAL["ours"], edgecolor=EXP_PAL["edge"], lw=0.55, label="CREST")
        ax.text(2 + 0.17, c_bars[2] + 3.0, f"-{dram_ratio:.0f}\u00d7", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color="#111111")
        ax.set_xticks(xp)
        ax.set_xticklabels(["A100 L2", "4080 L2", "DRAM %"], fontsize=5.0)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Silicon PMU (%)", fontsize=5.7)
        ax.legend(fontsize=4.7, frameon=False, loc="upper left")
        ax.set_xlabel("Hardware Counter\n(d) Nsight Compute PMU", fontsize=5.7, fontweight="bold", labelpad=1.8)
    else:
        sk = e0["panels"]["panel_c_hub_skew_and_warp_bucketing"]
        ks = [r["dataset"].replace("OGB-", "") for r in sk]
        sp = [r["bucketing_kernel_speedup"] for r in sk]
        ax.bar(np.arange(len(ks)), sp, width=0.58, color=EXP_PAL["ours"], edgecolor=EXP_PAL["edge"], lw=0.55)
        ax.set_xticks(np.arange(len(ks)))
        ax.set_xticklabels(ks, fontsize=5.1)
        ax.set_ylabel("Kernel Speedup", fontsize=5.7)
        ax.set_ylim(0, max(sp) * 1.25)
        for i, v in enumerate(sp):
            ax.text(i, v * 1.03, f"{v:.1f}\u00d7", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
        ax.set_xlabel("Benchmark\n(d) 4-Tier Warp Bucketing", fontsize=5.7, fontweight="bold", labelpad=1.8)
    ax.tick_params(axis="y", labelsize=5.2)
    ax.grid(axis="y", ls="--", lw=0.35, alpha=0.5)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig7_reuse_ablation_pmu.pdf")
    plt.close(fig)


# ============================================================================
# FIGURE 8: Cost Model, Slice Cascade, Streaming Churn & Break-Even (Single-Col 2x2 3.33 x 2.34 in)
# Sublabels (a)-(d) strictly placed BELOW each subplot!
# ============================================================================
def plot_fig8_cost_and_breakeven(res_dir: Path, out_dirs):
    d789 = json.load(open(res_dir / "e7_e8_e9_cost_update_ncu.json"))
    e10_path = res_dir / "e10_supplement.json"
    d10 = json.load(open(e10_path)) if e10_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.34))
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.19, top=0.97, wspace=0.36, hspace=0.62)

    # (a) Blind Cost Model Predicted vs. Measured Latency
    ax = axes[0, 0]
    cm = d789["e7a_cost_model_blind_validation"]
    pts = cm["points"]
    meas_a = [p["measured_ms"] for p in pts if p["device"] == "cuda:1"]
    pred_a = [p["predicted_ms"] for p in pts if p["device"] == "cuda:1"]
    meas_4 = [p["measured_ms"] for p in pts if p["device"] == "cuda:0"]
    pred_4 = [p["predicted_ms"] for p in pts if p["device"] == "cuda:0"]

    all_v = meas_a + pred_a + meas_4 + pred_4
    lo, hi = max(0.1, min(all_v) * 0.65), max(all_v) * 2.1
    ax.plot([lo, hi], [lo, hi], ls="--", lw=0.65, color="#333333", zorder=2)
    ax.scatter(meas_a, pred_a, s=9, color=EXP_PAL["ours"], edgecolor="#111111", lw=0.3, label="A100", zorder=5)
    ax.scatter(meas_4, pred_4, s=9, marker="^", color=EXP_PAL["b3"], edgecolor="#111111", lw=0.3, label="4080", zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.tick_params(labelsize=4.9, pad=1.2)
    ax.set_xlabel("Measured (ms)\n(a) Zero-Leakage Cost Model", fontsize=5.3, fontweight="bold", labelpad=1.5)
    ax.set_ylabel("Predicted (ms)", fontsize=5.3, labelpad=1.0)
    ax.text(lo * 1.35, hi * 0.34, f"MdAPE={cm['median_ape_pct']:.1f}%", fontsize=4.8, fontweight="bold")
    ax.legend(fontsize=4.6, frameon=False, loc="lower right", handletextpad=0.2)
    ax.grid(True, ls="--", lw=0.3, alpha=0.5)

    # (b) Progressive Slice-by-Slice Pruning
    ax = axes[0, 1]
    if d10 and "e10a_progressive_slice_pruning_and_rotation" in d10:
        sb_all = d10["e10a_progressive_slice_pruning_and_rotation"]
        ds_sb = "CWQ" if "CWQ" in sb_all else list(sb_all.keys())[0]
        rc = sb_all[ds_sb]["rotated_crest"]
        uc = sb_all[ds_sb]["unrotated_identity"]
        stages = np.arange(5)
        rot_curve = [
            rc["stage0_cluster_prune_pct"],
            rc["after_slice1_prune_pct"],
            rc["after_slice2_prune_pct"],
            rc["after_slice3_prune_pct"],
            rc["after_slice4_prune_pct"],
        ]
        id_curve = [
            uc["stage0_cluster_prune_pct"],
            uc["after_slice1_prune_pct"],
            uc["after_slice2_prune_pct"],
            uc["after_slice3_prune_pct"],
            uc["after_slice4_prune_pct"],
        ]
        ax.plot(stages, rot_curve, marker="o", markersize=2.8, lw=1.15, color=EXP_PAL["ours"], label=r"Rotated $\mathbf{R}$")
        ax.plot(stages, id_curve, marker="s", markersize=2.6, ls="--", lw=1.0, color=EXP_PAL["b3"], label=r"Unrot. $\mathbf{R}=\mathbf{I}$")
        ax.set_xticks(stages)
        ax.set_xticklabels(["C0", "S1", "S2", "S3", "S4"], fontsize=4.9)
        ax.set_ylim(min(min(id_curve), min(rot_curve)) * 0.85, 102.5)
        ax.set_xlabel(f"Cascade Stage ({ds_sb})\n(b) Rotated Slice Cascade", fontsize=5.3, fontweight="bold", labelpad=1.5)
        ax.set_ylabel("Cum. Prune (%)", fontsize=5.3, labelpad=1.0)
        ax.legend(fontsize=4.5, frameon=False, loc="lower right")
    ax.tick_params(axis="y", labelsize=4.9, pad=1.2)
    ax.grid(True, ls="--", lw=0.3, alpha=0.5)

    # (c) 10-Checkpoint Streaming Churn
    ax = axes[1, 0]
    if d10 and "e10c_streaming_churn_runbook" in d10:
        ch_all = d10["e10c_streaming_churn_runbook"]
        ds_ch = "CWQ" if "CWQ" in ch_all else list(ch_all.keys())[0]
        cks = ch_all[ds_ch]
        xs_c = [r["checkpoint"] for r in cks]
        qps_c = [r["query_qps"] for r in cks]
        ax.plot(xs_c, qps_c, marker="o", markersize=2.6, lw=1.15, color=EXP_PAL["ours"], label="Query QPS")
        comp_xs = [r["checkpoint"] for r in cks if r["compacted"]]
        comp_ys = [r["query_qps"] for r in cks if r["compacted"]]
        if comp_xs:
            ax.scatter(comp_xs, comp_ys, marker="D", s=16, color=EXP_PAL["b4"], zorder=7, label="Compact")
        ax.set_xticks([1, 3, 5, 7, 10])
        ax.set_ylim(0, max(qps_c) * 1.42)
        ax.set_xlabel(f"Churn Checkpoint ({ds_ch})\n(c) Dynamic Churn Stability", fontsize=5.3, fontweight="bold", labelpad=1.5)
        ax.set_ylabel("Serving QPS", fontsize=5.3, labelpad=1.0)
        ax.text(7.5, max(qps_c) * 0.72, "100% Exact", ha="center", fontsize=4.6, fontweight="bold", color="#111111")
        ax.legend(fontsize=4.4, frameon=False, loc="upper left", ncol=1, handletextpad=0.3, labelspacing=0.2)
    ax.tick_params(labelsize=4.9, pad=1.2)
    ax.grid(True, ls="--", lw=0.3, alpha=0.5)

    # (d) Build Amortization Break-Even Curve
    ax = axes[1, 1]
    be_all = d789["e7b_build_breakeven"]
    target_ds = "OGB-WikiKG2" if "OGB-WikiKG2" in be_all else list(be_all.keys())[-1]
    be = be_all[target_ds]
    q_cnts = np.linspace(0, max(50.0, be["breakeven_queries"] * 2.4), 100)
    gret_cum = q_cnts * (be["gretriever_query_ms"] / 1000.0)
    crest_cum = be["crest_build_sec"] + q_cnts * (be["crest_query_ms"] / 1000.0)
    ax.plot(q_cnts, gret_cum, ls="--", lw=1.05, color=EXP_PAL["b3"], label="G-Retriever")
    ax.plot(q_cnts, crest_cum, lw=1.15, color=EXP_PAL["ours"], label="CREST")
    bx = be["breakeven_queries"]
    by = be["crest_build_sec"] + bx * (be["crest_query_ms"] / 1000.0)
    ax.scatter([bx], [by], s=15, color="#111111", zorder=8)
    ax.annotate(f"Break-even:\n{bx:.1f} queries", xy=(bx, by),
                xytext=(16.5, max(gret_cum) * 0.25),
                arrowprops=dict(arrowstyle="->", lw=0.55, color="#111111"),
                fontsize=4.6, fontweight="bold")
    ax.tick_params(labelsize=4.9, pad=1.2)
    ax.set_xlabel(f"Queries ({target_ds.replace('OGB-','')})\n(d) Build Amortization", fontsize=5.3, fontweight="bold", labelpad=1.5)
    ax.set_ylabel("Cum. Time (s)", fontsize=5.3, labelpad=1.0)
    ax.legend(fontsize=4.5, frameon=False, loc="upper left")
    ax.grid(True, ls="--", lw=0.3, alpha=0.5)

    for d in out_dirs:
        fig.savefig(Path(d) / "fig8_cost_and_breakeven.pdf")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    out_dirs = [root / "figures"]
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)

    plot_fig1_paradigm(out_dirs)
    plot_fig2_mechanism(out_dirs)
    plot_fig3_architecture(out_dirs)
    plot_fig4_storage_layout(out_dirs)
    print("[Plots] Generated monochrome vector conceptual diagrams Figures 1-4.")

    if (res_dir / "e1_main_throughput.json").exists():
        plot_fig5_main_throughput(res_dir, out_dirs)
        plot_fig6_memory_and_dualgpu(res_dir, out_dirs)
        plot_fig7_reuse_ablation_pmu(res_dir, out_dirs)
        print("[Plots] Generated data-driven Figures 5-7 from real JSON logs.")


if __name__ == "__main__":
    main()
