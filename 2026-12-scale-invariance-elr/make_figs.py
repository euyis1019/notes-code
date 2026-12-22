"""Reproduce the published figures for:
"训练优化中，权重范数到底重不重要？从 Scale Invariance 到有效学习率"
  https://notes.ifguo1019.com/posts/scale-invariance-to-elr/

Follows the research-figures house style (figkit/style.py).
Usage:
    python3 make_figs.py [warm|cool]
"""
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch

from figkit import style
from figkit.style import REDS, BLUES, ORANGE, GREEN, INK, INK2, GRAY, FULL_W, DASH, DASH_S, DOT
import toy_dynamics as td

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
OUT = str(HERE / "figs")
STATS = {}


def _save_blog_fig(fig, name):
    """Save transparent-outer PNG (blends into warm blog paper) + standard PDF."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), facecolor="none")
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), facecolor="white")


def _arrow(ax, p0, p1, color, lw=1.6, ms=10, ls="-", zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, lw=lw, ls=ls, mutation_scale=1.0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _right_angle(ax, vertex, u_dir, v_dir, size=0.09, color=INK2):
    u = np.asarray(u_dir, float); u /= np.linalg.norm(u)
    v = np.asarray(v_dir, float); v /= np.linalg.norm(v)
    p1 = vertex + size * u
    p2 = vertex + size * u + size * v
    p3 = vertex + size * v
    ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=color, lw=0.8, zorder=4)


def fig1_spherical_step_geometry():
    """Two-panel analytic geometry:
    (a) Scale invariance radial level sets L(cW)=L(W), orthogonal gradient ~ 1/R;
    (b) 2D cross-section span{W_t, U_t}: Pythagorean outward drift, decoupled WD pull,
        and Hyperball radial projection.
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 3.05),
        gridspec_kw=dict(wspace=0.14),
    )

    # ---- Panel (a): Radial level sets & orthogonal gradient ~ 1/R ----
    ax = axes[0]
    ax.grid(False)
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.20, 2.45)
    ax.set_ylim(-0.24, 1.96)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])

    # Concentric arcs R and 2R
    for rad, lbl_ang, txt in [(1.0, 5, r"$R$"), (2.0, 4, r"$2R$")]:
        arc = Arc((0, 0), 2 * rad, 2 * rad, angle=0, theta1=0, theta2=82,
                  color=GRAY, lw=0.9, ls=DASH_S, zorder=1)
        ax.add_patch(arc)
        ax.text(
            rad * np.cos(np.deg2rad(lbl_ang)) + 0.04,
            rad * np.sin(np.deg2rad(lbl_ang)) - 0.08,
            txt, fontsize=7.8, color=INK2, ha="center", va="top",
        )

    # Rays (level sets)
    for deg, col, ls, lw, lbl in [
        (16, GRAY, DASH_S, 0.9, r"$\mathcal{L}_{\mathrm{high}}$"),
        (36, BLUES[1], "-", 1.75, r"$\mathcal{L}(cW)=\mathcal{L}(W)$"),
        (64, BLUES[0], DASH, 1.25, r"$\mathcal{L}_{\mathrm{low}}$"),
    ]:
        th = np.deg2rad(deg)
        r_end = 2.28 if deg == 36 else 2.02
        ax.plot([0, r_end * np.cos(th)], [0, r_end * np.sin(th)], color=col, ls=ls, lw=lw, zorder=2)
        if deg == 16:
            ax.text(1.94 * np.cos(th) + 0.04, 1.94 * np.sin(th) + 0.04, lbl,
                    fontsize=7.3, color=INK2, ha="left", va="bottom")
        elif deg == 64:
            ax.text(1.76 * np.cos(th) + 0.06, 1.76 * np.sin(th) + 0.05, lbl,
                    fontsize=7.3, color=BLUES[2], ha="left", va="bottom")
        else:
            ax.text(2.26 * np.cos(th) - 0.02, 2.26 * np.sin(th) + 0.14, lbl,
                    fontsize=7.2, color=BLUES[2], ha="center", va="bottom", bbox=style.bb())

    # Points W (R=1) and 2W (R=2) on 36-deg ray
    th = np.deg2rad(36)
    e_r = np.array([np.cos(th), np.sin(th)])
    e_t = np.array([-np.sin(th), np.cos(th)])
    pW = 1.0 * e_r
    p2W = 2.0 * e_r

    # Orthogonal negative gradient arrows: length 0.66 at W, 0.33 at 2W
    g1_len = 0.66
    g2_len = 0.33
    _arrow(ax, pW, pW + g1_len * e_t, REDS[1], lw=1.8, zorder=5)
    _arrow(ax, p2W, p2W + g2_len * e_t, REDS[1], lw=1.8, zorder=5)
    _right_angle(ax, pW, e_r, e_t, size=0.085, color=INK2)
    _right_angle(ax, p2W, e_r, e_t, size=0.085, color=INK2)

    ax.plot(0, 0, **style.dot(INK, ms=4.5), zorder=6)
    ax.plot(*pW, **style.dot(BLUES[2], ms=5.0), zorder=6)
    ax.plot(*p2W, **style.dot(BLUES[2], ms=5.0), zorder=6)

    ax.text(0.0, -0.07, r"$O$", fontsize=8.0, color=INK, ha="center", va="top")
    ax.text(pW[0] + 0.05, pW[1] - 0.05, r"$W$", fontsize=8.2, color=BLUES[2], ha="left", va="top")
    ax.text(p2W[0] + 0.05, p2W[1] - 0.06, r"$2W$", fontsize=8.2, color=BLUES[2], ha="left", va="top")

    ax.text(
        pW[0] + g1_len * e_t[0] - 0.05,
        pW[1] + g1_len * e_t[1] + 0.06,
        r"$-\nabla_W\mathcal{L}$" + "\n" + r"$(\perp W)$",
        fontsize=7.2, color=REDS[2], ha="center", va="bottom", bbox=style.bb(),
    )
    ax.text(
        p2W[0] + g2_len * e_t[0] - 0.10,
        p2W[1] + g2_len * e_t[1] + 0.05,
        r"$-\frac{1}{2}\nabla_W\mathcal{L}$",
        fontsize=7.2, color=REDS[2], ha="right", va="bottom", bbox=style.bb(),
    )

    ax.text(
        0.04, 0.95,
        r"$\langle\nabla_W\mathcal{L}, W\rangle_F = 0$",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.1, color=INK, bbox=style.infobox(),
    )
    ax.set_xlabel(r"parameter plane (radial level sets)")
    ax.set_title(r"(a) Scale invariance & $1/R$ gradient scaling", fontsize=8.8)

    # ---- Panel (b): 2D cross-section span{W_t, U_t} ----
    ax = axes[1]
    ax.grid(False)
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.20, 2.45)
    ax.set_ylim(-0.24, 1.96)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])

    R = 1.62
    step = 0.96
    wd_pull = 0.25  # radial pull -eta*lam*W_t

    p0 = np.array([0.0, 0.0])
    pWt = np.array([R, 0.0])
    pNoWD = np.array([R, step])
    pWD = np.array([R - wd_pull, step])
    r_nowd = np.linalg.norm(pNoWD)
    pHyp = R * (pNoWD / r_nowd)

    # Base circle R and drifted circle sqrt(R^2 + step^2)
    ax.add_patch(Arc((0, 0), 2 * R, 2 * R, angle=0, theta1=-4, theta2=56,
                     color=BLUES[2], lw=1.45, zorder=2))
    ax.add_patch(Arc((0, 0), 2 * r_nowd, 2 * r_nowd, angle=0, theta1=-2, theta2=46,
                     color=REDS[0], lw=1.0, ls=DASH, zorder=1))

    # Ray from origin through pNoWD (and pHyp)
    ax.plot([0, pNoWD[0]], [0, pNoWD[1]], color=GRAY, lw=0.9, ls=DASH_S, zorder=2)

    # W_t vector along x-axis
    _arrow(ax, p0, pWt, INK, lw=1.8, zorder=4)
    # Tangent step -eta_t U_t
    _arrow(ax, pWt, pNoWD, REDS[1], lw=1.8, zorder=5)
    _right_angle(ax, pWt, np.array([-1.0, 0.0]), np.array([0.0, 1.0]), size=0.095, color=INK2)
    # WD pull -eta_t lam W_t
    _arrow(ax, pNoWD, pWD, ORANGE, lw=1.8, zorder=5)
    # Hyperball radial projection
    _arrow(ax, pNoWD, pHyp, BLUES[1], lw=1.8, zorder=6)

    # Angle arc alpha_t at origin
    ang_deg = np.rad2deg(np.arctan2(step, R))
    ax.add_patch(Arc((0, 0), 0.72, 0.72, angle=0, theta1=0, theta2=ang_deg,
                     color=BLUES[2], lw=1.1, zorder=3))
    mid_ang = np.deg2rad(ang_deg * 0.5)
    ax.text(0.46 * np.cos(mid_ang), 0.46 * np.sin(mid_ang), r"$\alpha_t$",
            fontsize=8.2, color=BLUES[2], ha="left", va="center")

    # Dots
    ax.plot(0, 0, **style.dot(INK, ms=4.5), zorder=7)
    ax.plot(*pWt, **style.dot(INK, ms=4.8), zorder=7)
    ax.plot(*pNoWD, **style.dot(REDS[1], ms=5.0), zorder=7)
    ax.plot(*pWD, **style.dot(ORANGE, ms=5.0), zorder=7)
    ax.plot(*pHyp, **style.dot(BLUES[1], ms=5.0), zorder=7)

    # Labels (zero overlap)
    ax.text(0.0, -0.07, r"$O$", fontsize=8.0, color=INK, ha="center", va="top")
    ax.text(R * 0.54, -0.07, r"$W_t\ (\|W_t\|_F = R)$", fontsize=7.6, color=INK, ha="center", va="top")

    ax.text(R + 0.08, step * 0.46, r"$-\eta_t U_t$", fontsize=7.8, color=REDS[2],
            ha="left", va="center", bbox=style.bb())
    ax.text(pNoWD[0] + 0.16, pNoWD[1] + 0.12,
            "No WD\n" + r"$\sqrt{R^2+\eta_t^2\|U_t\|_F^2}$",
            fontsize=6.8, color=REDS[2], ha="center", va="bottom", bbox=style.bb())

    ax.annotate(
        r"WD pull $-\eta_t\lambda W_t$",
        xy=((pNoWD[0] + pWD[0]) / 2, pNoWD[1] + 0.04),
        xytext=(1.12, 1.48),
        ha="center", va="bottom", fontsize=7.0, color="#a85610", bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
    )

    ax.annotate(
        "Hyperball\nprojection",
        xy=(pHyp[0] - 0.04, pHyp[1] - 0.02),
        xytext=(0.48, 0.94),
        ha="center", va="center", fontsize=7.0, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[1], lw=0.9),
    )

    ax.text(
        0.04, 0.95,
        r"$R_{\mathrm{eq}} \approx \sqrt{\eta / (2\lambda)}\,\|U\|_F$",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.1, color=INK, bbox=style.infobox(),
    )
    ax.set_xlabel(r"2D update cross-section $\mathrm{span}\{W_t, U_t\}$")
    ax.set_title(r"(b) Centrifugal drift, WD pull & Hyperball", fontsize=8.8)

    style.align_xlabels(fig, axes)
    STATS["fig1_row_misalignment_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig1_spherical_step_geometry")
    plt.close(fig)


def fig2_wsd_elr_dynamics():
    """Real discrete spherical dynamics under identical WSD nominal schedule:
    (a) Nominal LR, (b) Weight norm ||W_t||_F, (c) Effective angular step alpha_t.
    Compares No WD, Constant WD, Scaled WD (lam_t ~ eta_t), and Hyperball.
    """
    d = td.simulate_wsd_spherical_dynamics()
    t = d["t"]
    eta = d["eta"]
    w_end = d["warmup"]
    d_start = d["decay_start"]

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_W, 2.48),
        gridspec_kw=dict(wspace=0.46),
    )

    def _mark_phases(ax):
        ax.axvline(w_end, color=GRAY, lw=0.75, ls=DASH_S, zorder=1)
        ax.axvline(d_start, color=GRAY, lw=0.75, ls=DASH_S, zorder=1)
        ax.axvspan(d_start, t[-1], color="#d8cfc0", alpha=0.35, lw=0, zorder=0)
        ax.set_xlim(0, t[-1])
        ax.set_xticks([0, 400, 850, 1200])
        ax.set_xlabel("training step $t$")

    # (a) Nominal LR
    ax = axes[0]
    _mark_phases(ax)
    ax.plot(t, eta, color=INK, lw=1.9, zorder=4)
    ax.set_ylim(-0.001, 0.025)
    ax.set_yticks([0.0, 0.01, 0.02])
    ax.set_ylabel(r"nominal LR $\eta_t$")
    ax.set_title(r"(a) Identical WSD schedule", fontsize=8.6)
    ax.text(475, 0.0215, "Stable", ha="center", va="bottom", fontsize=7.0, color=INK2)
    ax.text(1025, 0.0215, "Decay", ha="center", va="bottom", fontsize=7.0, color=INK2)

    # (b) Weight norm ||W_t||_F
    ax = axes[1]
    _mark_phases(ax)
    ax.axhline(d["r_eq"], color=BLUES[0], lw=0.9, ls=DOT, zorder=2)
    ax.plot(t, d["no_wd"]["R"], color=REDS[1], ls=DASH, lw=1.6, label="No WD", zorder=3)
    ax.plot(t, d["const_wd"]["R"], color=BLUES[2], lw=1.9, label="Constant WD", zorder=5)
    ax.plot(t, d["scaled_wd"]["R"], color=ORANGE, ls=(0, (5, 1.8)), lw=1.8, label="Scaled WD", zorder=4)
    ax.plot(t, d["hyperball"]["R"], color=GREEN, lw=1.75, label="Hyperball", zorder=4)
    ax.set_ylim(0.0, 1.98)
    ax.set_ylabel(r"weight norm $\|W_t\|_F$")
    ax.set_title(r"(b) Norm evolution", fontsize=8.6)
    ax.text(720, d["r_eq"] + 0.07, r"$R_{\mathrm{eq}}$", fontsize=7.2, color=BLUES[2], ha="center", va="bottom")
    ax.annotate(
        "shrinks\nin decay",
        xy=(1135, d["const_wd"]["R"][1135]),
        xytext=(920, 1.15),
        ha="center", va="center", fontsize=6.4, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )

    # (c) Effective angular step alpha_t
    ax = axes[2]
    _mark_phases(ax)
    ax.plot(t, d["no_wd"]["alpha"], color=REDS[1], ls=DASH, lw=1.6, label="No WD", zorder=3)
    ax.plot(t, d["const_wd"]["alpha"], color=BLUES[2], lw=1.9, label="Constant WD", zorder=5)
    ax.plot(t, d["scaled_wd"]["alpha"], color=ORANGE, ls=(0, (5, 1.8)), lw=1.8, label="Scaled WD", zorder=4)
    ax.plot(t, d["hyperball"]["alpha"], color=GREEN, lw=1.75, label="Hyperball", zorder=4)
    ax.set_ylim(0.0, 0.305)
    ax.set_ylabel(r"angular step $\alpha_t$ (rad)")
    ax.set_title(r"(c) Effective step (ELR)", fontsize=8.6)
    ax.annotate(
        "implicit decay\nin Stable",
        xy=(480, d["const_wd"]["alpha"][480]),
        xytext=(500, 0.195),
        ha="center", va="bottom", fontsize=6.4, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )

    # Shared clean top legend above panels
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.51, 1.07),
        ncol=4, fontsize=7.4, frameon=True,
    )

    style.align_xlabels(fig, axes)
    STATS["fig2_row_misalignment_pt"] = style.check_row(fig, axes)
    STATS["fig2_const_wd_stable_drop"] = round(
        float(d["const_wd"]["alpha"][w_end] / d["const_wd"]["alpha"][d_start - 1]), 2
    )
    STATS["fig2_const_vs_hyp_end_stable"] = round(
        float(d["hyperball"]["alpha"][d_start - 1] / d["const_wd"]["alpha"][d_start - 1]), 2
    )
    _save_blog_fig(fig, "fig2_wsd_elr_dynamics")
    plt.close(fig)


def fig3_oscillation_memory_breakdown():
    """Strictly scale-invariant Adam toy test (beta1=0.9, beta2=0.95) under synchronous
    modulation s_m(t) = 1 + 0.5 sin(2*pi*m*t/N) keeping instantaneous ELR strictly identical:
    (a) Loss residual L_m(t) - L_base(t) for slow (m=2) vs fast (m=16) modulation;
    (b) Mean absolute loss deviation vs oscillation count m (Adam vs memoryless norm-GD).
    """
    d = td.simulate_oscillation_memory()
    t = d["t"]
    base = d["base_adam"]
    res_slow = d["adam_curves"][2] - base
    res_fast = d["adam_curves"][16] - base

    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 2.55),
        gridspec_kw=dict(wspace=0.26),
    )

    # (a) Loss residual over training steps
    ax = axes[0]
    ax.axhline(0.0, color=GRAY, lw=0.9, ls=DASH_S, zorder=1)
    ax.plot(t, res_slow, color=BLUES[1], lw=1.45, alpha=0.95, label=r"slow ($m=2$)", zorder=3)
    ax.plot(t, res_fast, color=REDS[1], lw=1.45, alpha=0.9, label=r"fast ($m=16$)", zorder=4)
    ax.set_xlim(0, t[-1])
    ax.set_xticks([0, 400, 800, 1200])
    ax.set_xlabel("training step $t$")
    ax.set_ylabel(r"loss residual $\mathcal{L}_m(t) - \mathcal{L}_{\mathrm{base}}(t)$")
    ax.set_title(r"(a) Residual under identical $\mathrm{ELR}_t$", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=7.0)

    # (b) Mean absolute loss deviation vs oscillation count m
    ax = axes[1]
    ms = d["ms"]
    ax.plot(
        ms, d["adam_mad"] * 1e3, color=REDS[1], lw=1.9, marker="o", ms=4.8,
        mec="white", mew=0.8, label=r"Adam ($\beta_1{=}0.9,\ \beta_2{=}0.95$)", zorder=4,
    )
    ax.plot(
        ms, d["mem_mad"] * 1e3, color=BLUES[1], ls=DASH, lw=1.7, marker="s", ms=4.3,
        mec="white", mew=0.8, label="Memoryless norm-GD", zorder=3,
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms)
    ax.set_xticklabels([str(int(x)) for x in ms])
    ax.set_ylim(-0.25, max(d["adam_mad"]) * 1e3 * 1.24)
    ax.set_xlabel(r"oscillation cycles $m$")
    ax.set_ylabel(r"mean $|\Delta\mathcal{L}|$ ($\times 10^{-3}$)")
    ax.set_title(r"(b) Breakdown grows with frequency $m$", fontsize=8.8)
    ax.legend(loc="upper left", fontsize=6.9)

    # Annotate exact invariance of memoryless control
    ax.annotate(
        r"exact invariance ($\approx 0$)",
        xy=(8, 0.08), xytext=(11, 0.95),
        ha="center", va="bottom", fontsize=6.8, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[1], lw=0.85),
    )

    style.align_xlabels(fig, axes)
    STATS["fig3_row_misalignment_pt"] = style.check_row(fig, axes)
    STATS["fig3_adam_mad_m1"] = round(float(d["adam_mad"][0]), 5)
    STATS["fig3_adam_mad_m32"] = round(float(d["adam_mad"][-1]), 5)
    STATS["fig3_growth_factor"] = round(float(d["adam_mad"][-1] / d["adam_mad"][0]), 1)
    _save_blog_fig(fig, "fig3_oscillation_memory_breakdown")
    plt.close(fig)


if __name__ == "__main__":
    fig1_spherical_step_geometry()
    fig2_wsd_elr_dynamics()
    fig3_oscillation_memory_breakdown()
    print("=== FIGURE STATS ===")
    for k, v in STATS.items():
        print(f"  {k}: {v}")
