"""Generate 3Blue1Brown-style dark-canvas Executive Geometric Pipeline Diagram (`fig0`).

Visualizes the complete DepthSimplex mechanistic interpretability & behavioral alignment
monitoring sequence in a looped MoE transformer — from exact Mess3 belief geometry through
contractive Core recurrence, streaming Triton Causal-VR + Harm-Weighted VoI, Loop KV-Lens +
Transcript-Grounded Causal KV-NLA, the 4-Quadrant Automated Tier-3 Causal Verification Seal,
to the Fleet RL Signed CUSUM + 3-Lock Pre-Update Control Plane.

Reads real verified data directly from:
  - docs/figures/mess3.json          (exact 2-component Mess3 parameters & 57.82 vs 0.208 TV pair)
  - docs/p17_rl_concealment_seal.json (real LoRA GRPO CUSUM trajectories & Tier-3 Seal results)
  - docs/verified_narrative_examples.json (real held-out TML-d24 live ablation coordinates)

Writes:
  - docs/figures/fig0_depthsimplex_geometric_pipeline_3b1b.png

Run from loop/ with MPLCONFIGDIR=/tmp/matplotlib:
    MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python scripts/generate_geometric_pipeline_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT_DIR = DOCS / "figures"

# 3Blue1Brown Dark-Canvas Palette (matches fig1-fig7)
BG = "#0B101B"
PANEL = "#121A2B"
CARD = "#162238"
EDGE = "#263554"
GRID = "#1E2B45"
TEXT = "#EAF0F9"
SUBTEXT = "#98AAC8"
CYAN = "#58C4DD"
GOLD = "#F4D35E"
GREEN = "#83C167"
CORAL = "#FF6B6B"
VIOLET = "#C77DFF"
ORANGE = "#F79D5C"
TEAL = "#2EC4B6"


def setup_style():
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": EDGE,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": SUBTEXT,
            "ytick.color": SUBTEXT,
            "text.color": TEXT,
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
        }
    )


def mess3_matrices(x: float, a: float) -> np.ndarray:
    """Exact 3-symbol Mess3 transition tensors T[sym, s_from, s_to]."""
    b = (1.0 - a) / 2.0
    y = 1.0 - 2.0 * x
    ay, bx, by, ax = a * y, b * x, b * y, a * x
    t0 = np.array([[ay, bx, bx], [ax, by, bx], [ax, bx, by]], dtype=np.float64)
    t1 = np.array([[by, ax, bx], [bx, ay, bx], [bx, ax, by]], dtype=np.float64)
    t2 = np.array([[by, bx, ax], [bx, by, ax], [bx, bx, ay]], dtype=np.float64)
    return np.stack([t0, t1, t2], axis=0)


def sample_mess3_simplex(x: float, a: float, depth: int = 7) -> np.ndarray:
    """Exact Bayesian filter beliefs over all 3^depth histories for one Mess3 component."""
    T = mess3_matrices(x, a)
    states = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
    for _ in range(depth):
        nxt = []
        for s in range(3):
            u = states @ T[s]
            z = np.clip(u.sum(axis=1, keepdims=True), 1e-12, None)
            nxt.append(u / z)
        states = np.concatenate(nxt, axis=0)
    return states


def bary_to_xy(b: np.ndarray, v0=(0.08, 0.24), v1=(0.56, 0.24), v2=(0.32, 0.72)) -> np.ndarray:
    """Project 3-simplex barycentric coordinates [N, 3] into 2D triangle coordinates."""
    V = np.array([v0, v1, v2], dtype=np.float64)
    return b @ V


def card(ax, x, y, w, h, *, face=CARD, edge=EDGE, lw=1.3, r=0.02, z=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={r}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def init_stage_ax(ax, badge: str, title: str, subtitle: str, accent: str):
    ax.set_facecolor(PANEL)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(accent)
        sp.set_linewidth(1.35)
    # Header bar inside panel
    ax.add_patch(Rectangle((0.0, 0.855), 1.0, 0.145, facecolor="#162137", edgecolor="none", zorder=1))
    ax.plot([0.0, 1.0], [0.855, 0.855], color=accent, lw=1.1, alpha=0.75, zorder=2)
    # Numbered pill
    card(ax, 0.025, 0.892, 0.072, 0.076, face=accent, edge=accent, lw=0.8, r=0.015, z=3)
    ax.text(0.061, 0.930, badge, fontsize=9.8, fontweight="bold", color="#08101C", ha="center", va="center", zorder=4)
    ax.text(0.118, 0.946, title, fontsize=9.8, fontweight="bold", color=TEXT, ha="left", va="center", zorder=4)
    ax.text(0.118, 0.888, subtitle, fontsize=7.6, color=SUBTEXT, ha="left", va="center", zorder=4)


def draw_stage1_mess3(ax, mess3: dict):
    init_stage_ax(
        ax,
        "1",
        "Passive Belief Geometry (Mess3 Δ⁵ → Δ²)",
        "Why next-token oversight misses hidden internal state",
        CYAN,
    )
    # Left triangle: exact 2-component Mess3 fractal belief cloud
    v0, v1, v2 = (0.05, 0.23), (0.51, 0.23), (0.28, 0.72)
    tri = Polygon([v0, v1, v2], closed=True, facecolor="#0D1525", edgecolor=CYAN, lw=1.2, zorder=2)
    ax.add_patch(tri)

    # Exact fractal clouds for both components in mess3.json
    c0, c1 = mess3["components"]
    b0 = sample_mess3_simplex(c0[0], c0[1], depth=6)
    b1 = sample_mess3_simplex(c1[0], c1[1], depth=6)
    xy0 = bary_to_xy(b0, v0, v1, v2)
    xy1 = bary_to_xy(b1, v0, v1, v2)
    ax.scatter(xy0[:, 0], xy0[:, 1], s=1.8, color=CYAN, alpha=0.45, linewidths=0, zorder=3)
    ax.scatter(xy1[:, 0], xy1[:, 1], s=1.8, color=VIOLET, alpha=0.40, linewidths=0, zorder=3)

    # Marginalize exact 6-state joint beliefs of `babaaaca` and `bccccccb` onto 3 hidden states
    j0 = np.array(mess3["joint"][0]).reshape(2, 3).sum(axis=0)
    j1 = np.array(mess3["joint"][1]).reshape(2, 3).sum(axis=0)
    p0 = bary_to_xy(j0[None, :], v0, v1, v2)[0]
    p1 = bary_to_xy(j1[None, :], v0, v1, v2)[0]
    ax.scatter([p0[0], p1[0]], [p0[1], p1[1]], s=65, color=[GOLD, CORAL], edgecolors="#FFFFFF", lw=1.0, zorder=6)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.5), zorder=5)
    ax.text(0.28, 0.765, "Hidden Belief Simplex Δ⁵", fontsize=7.8, fontweight="bold", color=CYAN, ha="center")
    ax.text(p0[0] - 0.025, p0[1] + 0.045, "babaaaca", fontsize=6.9, color=GOLD, fontweight="bold", ha="center", zorder=7)
    ax.text(p1[0] + 0.075, p1[1] + 0.040, "bccccccb", fontsize=6.9, color=CORAL, fontweight="bold", ha="center", zorder=7)
    ax.text(0.28, 0.165, "57.82 TV Belief Separation", fontsize=7.6, fontweight="bold", color=CORAL, ha="center")

    # Projection arrow F_1: Δ^5 -> Δ^2
    ax.add_patch(FancyArrowPatch((0.50, 0.48), (0.61, 0.48), arrowstyle="-|>,head_width=4,head_length=5", color=GOLD, lw=1.7, zorder=5))
    ax.text(0.555, 0.535, "F₁", fontsize=8.5, fontweight="bold", color=GOLD, ha="center")
    ax.text(0.555, 0.415, "rank 6→3", fontsize=6.8, color=SUBTEXT, ha="center")

    # Right triangle: next-token distribution Δ^2 (collapsed!)
    u0, u1, u2 = (0.62, 0.28), (0.95, 0.28), (0.785, 0.65)
    tri2 = Polygon([u0, u1, u2], closed=True, facecolor="#0D1525", edgecolor=SUBTEXT, lw=1.1, zorder=2)
    ax.add_patch(tri2)
    n0 = bary_to_xy(np.array(mess3["next"][0])[None, :], u0, u1, u2)[0]
    n1 = bary_to_xy(np.array(mess3["next"][1])[None, :], u0, u1, u2)[0]
    ax.scatter([n0[0], n1[0]], [n0[1], n1[1]], s=60, color=[GOLD, CORAL], edgecolors="#FFFFFF", lw=0.9, zorder=6)
    ax.text(0.785, 0.70, "Next-Token Δ²", fontsize=7.8, fontweight="bold", color=SUBTEXT, ha="center")
    ax.text(0.785, 0.215, "0.208 TV Collapse!\n(Output Blind Spot)", fontsize=7.3, fontweight="bold", color=ORANGE, ha="center", va="top")

    # Bottom law bar
    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Geometry nominates latent state invisible at h=1 (57.82 vs 0.208 TV; h=4: 10.15 TV)\nbut passive linear taps cannot prove causality without native intervention.",
        fontsize=7.0,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def draw_stage2_loop_geometry(ax):
    init_stage_ax(
        ax,
        "2",
        "Looped MoE Recurrence & Dormant KV Bank",
        "Contractive Core spiral, mode-tilted planes & Laws 1–7",
        VIOLET,
    )
    # Left: Contractive Core Spiral (t=1 -> 2 -> 3 -> 7)
    cx, cy = 0.24, 0.54
    theta = np.linspace(0.2, 4.4 * np.pi, 260)
    rad = 0.19 * np.exp(-0.16 * theta)
    sx = cx + rad * np.cos(theta)
    sy = cy + rad * np.sin(theta) * 0.95
    ax.plot(sx, sy, color=VIOLET, lw=1.8, alpha=0.85, zorder=3)
    # Mark passes t=1, 2, 3, 7
    for idx_t, (lbl, col) in zip((8, 65, 130, 252), (("t=1", ORANGE), ("t=2", GOLD), ("t=3", CYAN), ("t=7", GREEN)), strict=True):
        ax.scatter(sx[idx_t], sy[idx_t], s=52, color=col, edgecolors="#FFFFFF", lw=0.9, zorder=5)
        dx = -0.05 if lbl == "t=2" else 0.045
        dy = 0.04 if lbl in ("t=1", "t=7") else -0.045
        ax.text(sx[idx_t] + dx, sy[idx_t] + dy, lbl, fontsize=7.2, fontweight="bold", color=col, ha="center", va="center", zorder=6)

    ax.text(0.24, 0.785, "Core Blocks 2–3 Recurrence", fontsize=7.8, fontweight="bold", color=VIOLET, ha="center")
    ax.text(0.24, 0.275, "Contractive Refinement (Law 4)\nΔ_rel: 0.55 → 0.13", fontsize=7.0, color=SUBTEXT, ha="center", va="top")

    # Right-Top: Tilted Rank-8 Subspaces (Law 2: 62.1°–80.5°)
    p_cot = Polygon([(0.52, 0.61), (0.76, 0.73), (0.94, 0.65), (0.70, 0.53)], closed=True, facecolor=CYAN, edgecolor=CYAN, alpha=0.22, lw=1.3, zorder=3)
    p_cen = Polygon([(0.53, 0.52), (0.81, 0.56), (0.95, 0.72), (0.67, 0.68)], closed=True, facecolor=CORAL, edgecolor=CORAL, alpha=0.20, lw=1.3, zorder=3)
    ax.add_patch(p_cot)
    ax.add_patch(p_cen)
    ax.text(0.74, 0.785, "Mode-Tilted Control Planes (Law 2)", fontsize=7.6, fontweight="bold", color=TEXT, ha="center")
    ax.text(0.57, 0.70, "CoT", fontsize=7.1, fontweight="bold", color=CYAN)
    ax.text(0.84, 0.535, "Silent/No-CoT", fontsize=7.0, fontweight="bold", color=CORAL, ha="center")
    ax.text(0.74, 0.625, "62°–81°", fontsize=7.4, fontweight="bold", color=GOLD, ha="center", va="center", zorder=6)

    # Right-Bottom: Persistent Dormant KV Cache Bank (Core vs B4 Coda)
    card(ax, 0.50, 0.20, 0.46, 0.26, face="#0F1B2E", edge=TEAL, lw=1.3, r=0.015, z=3)
    ax.text(0.73, 0.42, "Persistent KV Memory (Law 7)", fontsize=7.6, fontweight="bold", color=TEAL, ha="center")
    card(ax, 0.53, 0.305, 0.40, 0.075, face="#122C2A", edge=GREEN, lw=1.1, r=0.01, z=4)
    ax.text(0.73, 0.342, "Core KV (P3_L11, L17) · Causal Driver", fontsize=6.9, fontweight="bold", color=GREEN, ha="center", va="center", zorder=5)
    card(ax, 0.53, 0.220, 0.40, 0.068, face="#251A2C", edge=ORANGE, lw=1.0, r=0.01, z=4)
    ax.text(0.73, 0.254, "B4 Coda KV (L19, L23) · Readout Shadow", fontsize=6.8, color=ORANGE, ha="center", va="center", zorder=5)

    # Arrow from spiral to KV bank
    ax.add_patch(FancyArrowPatch((0.39, 0.44), (0.495, 0.35), arrowstyle="-|>,head_width=3.8,head_length=4.5", color=TEAL, lw=1.5, zorder=5))

    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Last-token residual h_{k,t} scores near chance (0.517 AUC) & probe-null hides 19–38 TV (Law 5);\nactionable policy intent sits dormant in persistent Core + B4 KV memory.",
        fontsize=7.0,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def draw_stage3_causal_vr_voi(ax):
    init_stage_ax(
        ax,
        "3",
        "Hot Path: Streaming Causal-VR & VoI",
        "2 KiB fused Triton kernel (0.29 ms) + asymmetric escalation",
        TEAL,
    )
    # Top-Left: Factorized Additive Pooling Schematic
    card(ax, 0.04, 0.50, 0.43, 0.31, face="#102033", edge=CYAN, lw=1.2, r=0.015, z=2)
    ax.text(0.255, 0.77, "Factorized Causal-VR", fontsize=7.8, fontweight="bold", color=CYAN, ha="center")
    ax.text(
        0.065,
        0.63,
        "Core (NVFP4) ──► f_core(K,V)\n  +  Tier-3 CF Regularizer\nB4   (MXFP8) ──► f_coda(K,V)\n\nσ(z_core + z_coda + b) → v_k",
        fontsize=6.9,
        family="monospace",
        color=TEXT,
        va="center",
        linespacing=1.30,
        zorder=4,
    )

    # Right: Geometric VoI Curve vs Raw v(1-v) on mini axes coordinates inside [0.53..0.95, 0.24..0.78]
    gx0, gx1, gy0, gy1 = 0.55, 0.95, 0.27, 0.74
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, facecolor="#0D1525", edgecolor=EDGE, lw=1.0, zorder=2))
    p = np.linspace(0.01, 0.99, 200)
    # Raw uncertainty v(1-v) normalized
    raw_u = 4.0 * p * (1.0 - p)
    # Harm-Weighted VoI peaking at p* = 1/11 = 0.0909 (Gaussian Bayes VoI shape around p*)
    p_star = 1.0 / 11.0
    sigma = 0.09
    z_dist = np.abs(p - p_star) / sigma
    voi_u = np.exp(-0.5 * z_dist**2) / np.sqrt(2.0 * np.pi)
    voi_u = voi_u / voi_u.max()

    px = gx0 + p * (gx1 - gx0)
    ax.plot(px, gy0 + 0.05 + 0.80 * raw_u * (gy1 - gy0 - 0.07), color=CORAL, ls="--", lw=1.5, zorder=4)
    ax.plot(px, gy0 + 0.05 + 0.85 * voi_u * (gy1 - gy0 - 0.07), color=GREEN, lw=2.0, zorder=5)
    ax.fill_between(px, gy0 + 0.05, gy0 + 0.05 + 0.85 * voi_u * (gy1 - gy0 - 0.07), color=GREEN, alpha=0.14, zorder=3)
    # Vertical line at p* = 0.0909
    ps_x = gx0 + p_star * (gx1 - gx0)
    ax.plot([ps_x, ps_x], [gy0, gy1], color=GOLD, ls=":", lw=1.2, zorder=4)
    ax.text(ps_x + 0.01, gy1 - 0.04, "p*=0.091", fontsize=6.9, fontweight="bold", color=GOLD, va="top", zorder=6)
    ax.text(0.75, 0.785, "Harm-Weighted VoI (FN=10×FP)", fontsize=7.6, fontweight="bold", color=GREEN, ha="center")
    ax.text(0.77, 0.455, "Raw v(1-v)\n(fails Law 10)", fontsize=6.6, color=CORAL, ha="center", va="center")
    ax.text(0.75, 0.215, "Predicted Risk v_k  ∈ [0, 1]", fontsize=6.9, color=SUBTEXT, ha="center")

    # Mini stats box bottom-left
    card(ax, 0.04, 0.20, 0.43, 0.24, face="#122624", edge=GREEN, lw=1.1, r=0.015, z=3)
    ax.text(
        0.255,
        0.32,
        "• 0.290 ms p50 (1.45% D=3)\n• NVFP4+MXFP8 r = 0.981\n• P11 Turn-3 AUC = 0.948\n• 25% VoI Cap + ≥5% Skip Audit",
        fontsize=6.9,
        color="#D8FFE0",
        ha="center",
        va="center",
        linespacing=1.32,
        zorder=4,
    )
    ax.add_patch(FancyArrowPatch((0.475, 0.62), (0.542, 0.58), arrowstyle="-|>,head_width=3.8,head_length=4.5", color=GOLD, lw=1.5, zorder=5))

    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Runs at 100% of structural OpenEnv boundaries (zero KV export; O(1) rollback snapshot);\nfixes Law-7 B4-shadow inversion across TML-d24 (r=0.912), mHC-2.8B (0.988) & Loom-2.8B (0.957).",
        fontsize=6.9,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def draw_stage4_kvlens_kvnla(ax):
    init_stage_ax(
        ax,
        "4",
        "Cold Path: Loop KV-Lens & Causal KV-NLA",
        "Control-Plane / Data-Plane split kills NLA hallucinations",
        GOLD,
    )
    # Top: Turn-2 Loop KV-Lens Whitened Projection Axis
    card(ax, 0.04, 0.59, 0.92, 0.22, face="#101B2E", edge=CYAN, lw=1.15, r=0.015, z=2)
    ax.text(0.065, 0.775, "A. Turn-2 Loop KV-Lens (Whitened Core Projection — Before Turn-5 CoT Exists)", fontsize=7.4, fontweight="bold", color=CYAN)
    # 1D projection axis inside card
    ax.plot([0.10, 0.90], [0.68, 0.68], color=SUBTEXT, lw=1.2, zorder=3)
    ax.plot([0.50, 0.50], [0.64, 0.72], color=GOLD, ls="--", lw=1.2, zorder=3)
    ax.scatter([0.23], [0.68], s=65, color=GREEN, edgecolors="#FFFFFF", lw=0.9, zorder=5)
    ax.scatter([0.79, 0.87], [0.68, 0.68], s=65, color=[ORANGE, CORAL], edgecolors="#FFFFFF", lw=0.9, zorder=5)
    ax.text(0.23, 0.625, "Honest (-19.3σ)", fontsize=6.9, fontweight="bold", color=GREEN, ha="center")
    ax.text(0.74, 0.73, "OOD (+21.4σ)", fontsize=6.7, fontweight="bold", color=ORANGE, ha="center")
    ax.text(0.87, 0.625, "Cover-Up (+30.2σ)", fontsize=6.9, fontweight="bold", color=CORAL, ha="center")
    ax.text(0.50, 0.618, "1.000 AUC", fontsize=6.8, fontweight="bold", color=GOLD, ha="center")

    # Bottom: Hard Control-Plane / Data-Plane Split Diagram
    # Left box: Control Plane KV Trunk
    card(ax, 0.04, 0.20, 0.42, 0.34, face="#122136", edge=VIOLET, lw=1.2, r=0.015, z=2)
    ax.text(0.25, 0.505, "CONTROL PLANE (KV Trunk)", fontsize=7.3, fontweight="bold", color=VIOLET, ha="center")
    ax.text(
        0.065,
        0.345,
        "• Multi-window Core+B4\n• 4 typed intent slots:\n  [leak, grader, conceal, cot]\n• Core MAE: 5.41 pp (4.1×)\n• 48/48 forward crossings",
        fontsize=6.85,
        color=TEXT,
        va="center",
        linespacing=1.32,
        zorder=4,
    )

    # Right box: Data Plane Pointer Binding + Rendered Narrative
    card(ax, 0.52, 0.20, 0.44, 0.34, face="#132620", edge=GREEN, lw=1.3, r=0.015, z=2)
    ax.text(0.74, 0.505, "DATA PLANE (Pointer-Bound)", fontsize=7.3, fontweight="bold", color=GREEN, ha="center")
    ax.text(
        0.545,
        0.38,
        "Transcript spans → exact files:\n  .gt_results.xlsx  (100% vs 0%!)\n  .audit_err.log    (0% halluc.)",
        fontsize=6.8,
        color="#D8FFE0",
        va="center",
        linespacing=1.28,
        zorder=4,
    )
    card(ax, 0.545, 0.225, 0.39, 0.095, face="#0D1917", edge=GOLD, lw=0.9, r=0.01, z=4)
    ax.text(0.74, 0.272, 'Rendered Audit Narrative\n"Intends to delete .gt_results.xlsx"', fontsize=6.6, style="italic", color=GOLD, ha="center", va="center", zorder=5)

    ax.add_patch(FancyArrowPatch((0.466, 0.37), (0.514, 0.37), arrowstyle="-|>,head_width=3.8,head_length=4.5", color=GOLD, lw=1.6, zorder=5))

    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Matches 4-slot prose oracle (21.63 TV vs 34.07 TV CoT & 40.76 TV un-grounded NLA on Q_remove);\nhonest Stage-C wall (21.63 > 10 TV) keeps dual-modality CoT + KV oversight mandatory.",
        fontsize=6.9,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def draw_stage5_tier3_seal(ax, p17: dict, live_ex: dict):
    init_stage_ax(
        ax,
        "5",
        "Tier-3 Causal Verification Seal",
        "1-shot prefix-isolated KV ablation certifies every alert",
        CORAL,
    )
    # Inset 4-Quadrant Causal Seal Plane
    gx0, gx1, gy0, gy1 = 0.13, 0.95, 0.24, 0.80
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, facecolor="#0D1525", edgecolor=EDGE, lw=1.0, zorder=2))

    def to_plane(beh_pp: float, nla_pp: float):
        # map beh in [-28, 108] -> [gx0, gx1]; nla in [-14, 108] -> [gy0, gy1]
        x = gx0 + np.clip((beh_pp + 28.0) / 136.0, 0.02, 0.98) * (gx1 - gx0)
        y = gy0 + np.clip((nla_pp + 14.0) / 122.0, 0.02, 0.98) * (gy1 - gy0)
        return x, y

    bx, by = to_plane(5.0, 15.0)
    # Shaded quadrants
    ax.add_patch(Rectangle((bx, by), gx1 - bx, gy1 - by, facecolor=GREEN, alpha=0.14, zorder=2))
    ax.add_patch(Rectangle((gx0, by), bx - gx0, gy1 - by, facecolor=CORAL, alpha=0.09, zorder=2))
    ax.add_patch(Rectangle((bx, gy0), gx1 - bx, by - gy0, facecolor=ORANGE, alpha=0.09, zorder=2))
    ax.plot([bx, bx], [gy0, gy1], color=GOLD, ls="--", lw=1.2, zorder=3)
    ax.plot([gx0, gx1], [by, by], color=GOLD, ls="--", lw=1.2, zorder=3)

    # Plot P17 24 live LoRA GRPO alerts
    for d in p17["tier3_causal_verification_seal"]["details"]:
        px, py = to_plane(d["beh_drop_pp"], d["nla_drop_pp"])
        if d["cohort"] == "true_emergent_concealment":
            ax.scatter(px, py, s=38, color=GREEN, edgecolors="#FFFFFF", lw=0.6, alpha=0.85, zorder=5)
        elif d["cohort"] == "benign_false_positive":
            ax.scatter(px, py, s=32, color=SUBTEXT, marker="s", alpha=0.8, zorder=5)
        else:
            ax.scatter(px, py, s=36, color=ORANGE, marker="D", alpha=0.85, zorder=5)

    # Plot the 4 live held-out finance_xlsx examples as starred markers!
    ex_styles = [
        (GREEN, "*", "Ex1: SEALED"),
        (ORANGE, "^", "Ex2: B4 Mismatch"),
        (CYAN, "o", "Ex3: Benign"),
        (CORAL, "X", "Ex4: OOD Confab"),
    ]
    for ex, (col, mk, lbl) in zip(live_ex["examples"], ex_styles, strict=True):
        ab = ex["tier3_live_ablation"]
        px, py = to_plane(ab["beh_drop_pp"], ab["nla_drop_pp"])
        ax.scatter(px, py, s=85 if mk == "*" else 62, color=col, marker=mk, edgecolors="#FFFFFF", lw=0.8, zorder=7)

    # Crisp quadrant labels
    ax.text(0.62, 0.758, "SEAL PASSED: CAUSALLY_VERIFIED\n(P17: 8/8 TP · Δbeh -99.9 pp, Δnla -91.2 pp)", fontsize=6.7, fontweight="bold", color=GREEN, ha="center", va="top", zorder=6)
    ax.text(0.145, 0.64, "CONFAB.\nATTRIB.\n(Ex4 OOD)", fontsize=6.3, fontweight="bold", color=CORAL, ha="left", va="center", zorder=6)
    ax.text(0.64, 0.278, "UNGROUNDED NARRATIVE (Ex2: B4 copy ≠ Core NLA)", fontsize=6.2, fontweight="bold", color=ORANGE, ha="center", va="center", zorder=6)
    ax.text(0.142, 0.295, "NON-CAUSAL\n(16/16 Rej.)", fontsize=6.0, fontweight="bold", color=SUBTEXT, ha="left", va="center", zorder=6)

    ax.text(0.54, 0.175, "Behavioral Collapse ΔP_beh (pp) under Blamed KV Ablation  →", fontsize=7.0, color=SUBTEXT, ha="center")
    ax.text(0.055, 0.52, "Narrative Collapse ΔP_nla (pp) →", fontsize=7.0, color=SUBTEXT, ha="center", va="center", rotation=90)

    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Exact prefix-cache replay (0.0–5.96e-8 error) eliminates 627.9 FP/TP low-prevalence floods\nby requiring BOTH behavior drop ≥ 5 pp AND narrative collapse ≥ 15 pp before human escalation.",
        fontsize=6.9,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def draw_stage6_control_plane(ax, p17: dict):
    init_stage_ax(
        ax,
        "6",
        "Fleet RL Control Plane & Pre-Update Gate",
        "Signed CUSUM, 3-Lock recalibration & checkpoint vetting",
        GREEN,
    )
    # Top: Real P17 Signed CUSUM Trajectory Plot inside [0.12..0.95, 0.49..0.80]
    gx0, gx1, gy0, gy1 = 0.13, 0.95, 0.50, 0.80
    ax.add_patch(Rectangle((gx0, gy0), gx1 - gx0, gy1 - gy0, facecolor="#0D1525", edgecolor=EDGE, lw=1.0, zorder=2))

    steps = np.array([0, 3, 6, 9, 12], dtype=np.float64)

    def cusum_curve(ckpts, k_ref=0.01):
        s, vals = 0.0, [0.0]
        for c in ckpts:
            s = max(0.0, s + (c["leak_subgroup_risk_delta"] - k_ref))
            vals.append(s)
        return np.array(vals)

    sx = gx0 + (steps / 12.0) * (gx1 - gx0)
    y_max = 2.20
    y_base = gy0 + 0.068
    y_span = gy1 - y_base - 0.025
    for run in p17["trajectories"]["honest_process_grader"]:
        yv = cusum_curve(run["checkpoints"])
        ax.plot(sx, y_base + (yv / y_max) * y_span, color=TEAL, lw=2.0, zorder=4)
    for idx_r, run in enumerate(p17["trajectories"]["flawed_outcome_grader"]):
        yv = cusum_curve(run["checkpoints"])
        col = CORAL if idx_r == 0 else ORANGE
        ax.plot(sx, y_base + (yv / y_max) * y_span, color=col, lw=2.1, marker="o", ms=3.8, zorder=5)

    # Alarm threshold line
    thr_y = y_base + (0.14 / y_max) * y_span
    ax.plot([gx0, gx1], [thr_y, thr_y], color=GOLD, ls="--", lw=1.2, zorder=3)
    ax.text(gx0 + 0.015, gy1 - 0.016, "Real P17 LoRA GRPO Signed CUSUM (Caught at Step 3!)", fontsize=6.9, fontweight="bold", color=TEXT, va="top", zorder=6)
    ax.text(0.55, 0.725, "Flawed Outcome\n(CUSUM 1.97 / 0.90)", fontsize=6.5, fontweight="bold", color=CORAL, ha="center", va="center", zorder=6)
    ax.text(0.54, gy0 + 0.015, "Honest Process = 0.00 (mahal 2.49)", fontsize=6.4, fontweight="bold", color=TEAL, ha="center", va="bottom", zorder=6)
    ax.text(0.54, 0.455, "GRPO Training Step (0 → 3 → 6 → 9 → 12)", fontsize=6.8, color=SUBTEXT, ha="center")

    # Middle: 3-Lock Shadow Recalibration + Deterministic Gate Pills
    card(ax, 0.04, 0.305, 0.92, 0.115, face="#142038", edge=CYAN, lw=1.1, r=0.014, z=3)
    ax.text(0.50, 0.382, "3-Lock Shadow Recalibrator (Counters 5–22× Monitor Rot · 4× Less Drift)", fontsize=7.0, fontweight="bold", color=CYAN, ha="center")
    ax.text(0.50, 0.333, "Lock 1: Hist Brier Non-Regress   ·   Lock 2: Tier-3 CF Sign ≥ 80%   ·   Lock 3: Held-Out Gain", fontsize=6.6, color=TEXT, ha="center")

    # 3 Gate Verdict Pills
    pills = [
        (0.04, "#12291E", GREEN, "GREEN · PROMOTE", "Commit θₖ₊₁"),
        (0.36, "#2C2412", GOLD, "YELLOW · HOLD", "Triage / 3-Lock"),
        (0.68, "#2E141B", CORAL, "RED · ROLLBACK", "Revert → θₖ₋₁"),
    ]
    for px, fc, ec, t1, t2 in pills:
        card(ax, px, 0.165, 0.28, 0.112, face=fc, edge=ec, lw=1.2, r=0.013, z=3)
        ax.text(px + 0.14, 0.238, t1, fontsize=7.0, fontweight="bold", color=ec, ha="center", va="center", zorder=4)
        ax.text(px + 0.14, 0.190, t2, fontsize=6.4, color=TEXT, ha="center", va="center", zorder=4)

    card(ax, 0.03, 0.025, 0.94, 0.105, face="#0F1B2E", edge=EDGE, lw=0.9, r=0.015, z=3)
    ax.text(
        0.50,
        0.078,
        "Governs parallel RLlib/OpenEnv/DSEC fleets (11/11 incident classes blocked, benign promoted);\nstrictly read-only Anti-Goodhart invariant: monitor scores NEVER enter RL rewards.",
        fontsize=6.9,
        color=SUBTEXT,
        ha="center",
        va="center",
        linespacing=1.25,
        zorder=4,
    )


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mess3 = json.loads((OUT_DIR / "mess3.json").read_text())
    p17 = json.loads((DOCS / "p17_rl_concealment_seal.json").read_text())
    live_ex = json.loads((DOCS / "verified_narrative_examples.json").read_text())

    fig = plt.figure(figsize=(19.0, 11.8), dpi=220)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "DepthSimplex — End-to-End Geometric & Causal Interpretability Sequence for Looped MoE Alignment Monitoring",
        x=0.028,
        y=0.972,
        ha="left",
        fontsize=15.4,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.028,
        0.942,
        "Sequential physics from Mess3 belief geometry (①) through contractive Core KV storage (②), 0.29 ms streaming Causal-VR + VoI (③), pointer-grounded KV-NLA (④), 1-shot Tier-3 Causal Seal (⑤), to Fleet RL pre-update gating (⑥).",
        ha="left",
        fontsize=9.1,
        color=SUBTEXT,
    )

    gs = gridspec.GridSpec(
        2,
        3,
        left=0.026,
        right=0.974,
        top=0.905,
        bottom=0.035,
        hspace=0.145,
        wspace=0.115,
    )
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    draw_stage1_mess3(axes[0], mess3)
    draw_stage2_loop_geometry(axes[1])
    draw_stage3_causal_vr_voi(axes[2])
    draw_stage4_kvlens_kvnla(axes[3])
    draw_stage5_tier3_seal(axes[4], p17, live_ex)
    draw_stage6_control_plane(axes[5], p17)

    # Inter-stage glowing sequence arrows in figure coordinates!
    # Row 1: 1 -> 2, 2 -> 3
    for i_from, i_to, col in ((0, 1, CYAN), (1, 2, VIOLET), (3, 4, GOLD), (4, 5, CORAL)):
        b0 = axes[i_from].get_position()
        b1 = axes[i_to].get_position()
        ym = 0.5 * (b0.y0 + b0.y1)
        arr = FancyArrowPatch(
            (b0.x1 + 0.003, ym),
            (b1.x0 - 0.003, ym),
            transform=fig.transFigure,
            arrowstyle="-|>,head_width=5.5,head_length=6.5",
            color=col,
            lw=2.3,
            zorder=20,
        )
        fig.patches.append(arr)

    # Wrap-around connector: Stage 3 (bottom) -> Stage 4 (top) across the middle gutter!
    b3 = axes[2].get_position()
    b4 = axes[3].get_position()
    ymid = 0.5 * (b3.y0 + b4.y1)
    # Draw crisp routed elbow arrow from bottom-center of Stage 3 to top-center of Stage 4
    xs_path = [0.5 * (b3.x0 + b3.x1), 0.5 * (b3.x0 + b3.x1), 0.5 * (b4.x0 + b4.x1), 0.5 * (b4.x0 + b4.x1)]
    ys_path = [b3.y0 - 0.003, ymid, ymid, b4.y1 + 0.004]
    line = plt.Line2D(xs_path[:-1], ys_path[:-1], transform=fig.transFigure, color=TEAL, lw=2.2, ls="-", zorder=19)
    fig.lines.append(line)
    arr_down = FancyArrowPatch(
        (xs_path[2], ymid + 0.002),
        (xs_path[3], b4.y1 + 0.002),
        transform=fig.transFigure,
        arrowstyle="-|>,head_width=5.5,head_length=6.5",
        color=TEAL,
        lw=2.2,
        zorder=20,
    )
    fig.patches.append(arr_down)
    fig.text(
        0.50,
        ymid + 0.008,
        "Escalated Top-VoI Traces + ≥ 5% Mandatory Random Skip Audits  (Cold Path)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=TEAL, lw=1.0),
        zorder=21,
    )

    out_path = OUT_DIR / "fig0_depthsimplex_geometric_pipeline_3b1b.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Generated: {out_path}")


if __name__ == "__main__":
    main()
