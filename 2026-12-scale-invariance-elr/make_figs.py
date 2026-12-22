"""Reproduce the published figures for the 3-part blog series:
"权重范数与学习率（一）～（三）：从旋转平衡到有效学习率与流形约束"
  https://notes.ifguo1019.com/posts/scale-invariance-to-elr-1/
  https://notes.ifguo1019.com/posts/scale-invariance-to-elr-2/
  https://notes.ifguo1019.com/posts/scale-invariance-to-elr-3/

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


def _arrow(ax, p0, p1, color, lw=1.6, ls="-", zorder=5):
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


def fig1_part1_geometry():
    """Part I frameless 2D geometric diagram (no bottom x-labels, no premature Hyperball):
    (a) Scale invariance radial level sets L(cW)=L(W) & 1/R gradient scaling;
    (b) Discrete centrifugal drift vs. decoupled WD centripetal pull (rotational equilibrium).
    """
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 2.85),
        gridspec_kw=dict(wspace=0.14),
    )

    # ---- Panel (a): Radial level sets & orthogonal gradient ~ 1/R ----
    ax = axes[0]
    ax.grid(False)
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.20, 2.45)
    ax.set_ylim(-0.22, 1.94)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])

    for rad, lbl_ang, txt in [(1.0, 5, r"$R$"), (2.0, 4, r"$2R$")]:
        arc = Arc((0, 0), 2 * rad, 2 * rad, angle=0, theta1=0, theta2=82,
                  color=GRAY, lw=0.9, ls=DASH_S, zorder=1)
        ax.add_patch(arc)
        ax.text(
            rad * np.cos(np.deg2rad(lbl_ang)) + 0.04,
            rad * np.sin(np.deg2rad(lbl_ang)) - 0.08,
            txt, fontsize=7.8, color=INK2, ha="center", va="top",
        )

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

    th = np.deg2rad(36)
    e_r = np.array([np.cos(th), np.sin(th)])
    e_t = np.array([-np.sin(th), np.cos(th)])
    pW = 1.0 * e_r
    p2W = 2.0 * e_r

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
    ax.set_title(r"(a) Scale invariance & $1/R$ gradient scaling", fontsize=8.8)

    # ---- Panel (b): Centrifugal drift vs WD pull (Rotational Equilibrium) ----
    ax = axes[1]
    ax.grid(False)
    ax.set_facecolor("none")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(-0.20, 2.45)
    ax.set_ylim(-0.22, 1.94)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])

    R = 1.62
    step = 0.96
    # Exact WD pull landing back onto circle of radius R: R - sqrt(R^2 - step^2)
    x_eq = np.sqrt(R * R - step * step)
    p0 = np.array([0.0, 0.0])
    pWt = np.array([R, 0.0])
    pNoWD = np.array([R, step])
    pWD = np.array([x_eq, step])
    r_nowd = np.linalg.norm(pNoWD)

    ax.add_patch(Arc((0, 0), 2 * R, 2 * R, angle=0, theta1=-4, theta2=56,
                     color=BLUES[2], lw=1.5, zorder=2))
    ax.add_patch(Arc((0, 0), 2 * r_nowd, 2 * r_nowd, angle=0, theta1=-2, theta2=46,
                     color=REDS[0], lw=1.0, ls=DASH, zorder=1))

    # Ray from origin through equilibrium point pWD
    ax.plot([0, pWD[0]], [0, pWD[1]], color=GRAY, lw=0.9, ls=DASH_S, zorder=2)

    _arrow(ax, p0, pWt, INK, lw=1.8, zorder=4)
    _arrow(ax, pWt, pNoWD, REDS[1], lw=1.8, zorder=5)
    _right_angle(ax, pWt, np.array([-1.0, 0.0]), np.array([0.0, 1.0]), size=0.095, color=INK2)
    _arrow(ax, pNoWD, pWD, BLUES[1], lw=1.85, zorder=6)

    ang_deg = np.rad2deg(np.arctan2(pWD[1], pWD[0]))
    ax.add_patch(Arc((0, 0), 0.72, 0.72, angle=0, theta1=0, theta2=ang_deg,
                     color=BLUES[2], lw=1.1, zorder=3))
    mid_ang = np.deg2rad(ang_deg * 0.48)
    ax.text(0.46 * np.cos(mid_ang), 0.46 * np.sin(mid_ang), r"$\alpha_t$",
            fontsize=8.2, color=BLUES[2], ha="left", va="center")

    ax.plot(0, 0, **style.dot(INK, ms=4.5), zorder=7)
    ax.plot(*pWt, **style.dot(INK, ms=4.8), zorder=7)
    ax.plot(*pNoWD, **style.dot(REDS[1], ms=5.0), zorder=7)
    ax.plot(*pWD, **style.dot(BLUES[1], ms=5.2), zorder=7)

    ax.text(0.0, -0.07, r"$O$", fontsize=8.0, color=INK, ha="center", va="top")
    ax.text(R * 0.54, -0.07, r"$W_t\ (\|W_t\|_F = R)$", fontsize=7.6, color=INK, ha="center", va="top")
    ax.text(R + 0.08, step * 0.46, r"$-\eta_t U_t$", fontsize=7.8, color=REDS[2],
            ha="left", va="center", bbox=style.bb())
    ax.text(pNoWD[0] + 0.16, pNoWD[1] + 0.11,
            "No WD\n" + r"$\sqrt{R^2+\eta_t^2\|U_t\|_F^2}$",
            fontsize=6.8, color=REDS[2], ha="center", va="bottom", bbox=style.bb())

    ax.annotate(
        r"WD pull $-\eta_t\lambda W_t$",
        xy=((pNoWD[0] + pWD[0]) / 2, pNoWD[1] + 0.04),
        xytext=(1.02, 1.46),
        ha="center", va="bottom", fontsize=7.2, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[1], lw=0.9),
    )
    ax.text(
        pWD[0] - 0.08, pWD[1] - 0.06,
        r"$W_{t+1}$",
        fontsize=7.8, color=BLUES[2], ha="right", va="top", bbox=style.bb(),
    )
    ax.text(
        0.04, 0.95,
        r"$R_{\mathrm{eq}} \approx \sqrt{\eta / (2\lambda)}\,\|U\|_F$",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.1, color=INK, bbox=style.infobox(),
    )
    ax.set_title(r"(b) Centrifugal drift & rotational equilibrium", fontsize=8.8)

    STATS["fig1_part1_row_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig1_part1_geometry")
    plt.close(fig)


def _plot_wsd_panels(modes, out_name):
    """Shared plotter for Part I (2 curves: No WD vs Constant WD) and
    Part II (4 curves: No WD, Constant WD, Scaled WD, Hyperball).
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

    # (a) WSD schedule
    ax = axes[0]
    _mark_phases(ax)
    ax.plot(t, eta, color=INK, lw=1.9, zorder=4)
    ax.set_ylim(-0.001, 0.025)
    ax.set_yticks([0.0, 0.01, 0.02])
    ax.set_ylabel(r"learning rate $\eta_t$")
    ax.set_title(r"(a) WSD schedule", fontsize=8.6)
    ax.text(475, 0.0215, "Stable", ha="center", va="bottom", fontsize=7.0, color=INK2)
    ax.text(1025, 0.0215, "Decay", ha="center", va="bottom", fontsize=7.0, color=INK2)

    cfg = {
        "no_wd": ("No WD", REDS[1], DASH, 1.65, 3),
        "const_wd": ("Constant WD", BLUES[2], "-", 1.95, 5),
        "scaled_wd": ("Scaled WD", ORANGE, (0, (5, 1.8)), 1.8, 4),
        "hyperball": ("Hyperball (fixed norm)", GREEN, "-", 1.75, 4),
    }

    # (b) Weight norm ||W_t||_F
    ax = axes[1]
    _mark_phases(ax)
    ax.axhline(d["r_eq"], color=BLUES[0], lw=0.9, ls=DOT, zorder=2)
    for m in modes:
        lbl, col, ls, lw, zo = cfg[m]
        ax.plot(t, d[m]["R"], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)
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
    for m in modes:
        lbl, col, ls, lw, zo = cfg[m]
        ax.plot(t, d[m]["alpha"], color=col, ls=ls, lw=lw, label=lbl, zorder=zo)
    y_top = 0.305 if "hyperball" in modes else 0.195
    ax.set_ylim(0.0, y_top)
    ax.set_ylabel(r"angular step $\alpha_t$ (rad)")
    ax.set_title(r"(c) Effective step", fontsize=8.6)
    ann_y = 0.195 if "hyperball" in modes else 0.138
    ax.annotate(
        "implicit decay\nin Stable",
        xy=(480, d["const_wd"]["alpha"][480]),
        xytext=(510, ann_y),
        ha="center", va="bottom", fontsize=6.4, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.51, 1.07),
        ncol=len(modes), fontsize=7.4, frameon=True,
    )

    style.align_xlabels(fig, axes)
    STATS[f"{out_name}_row_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, out_name)
    plt.close(fig)


def fig3_oscillation_memory_breakdown():
    """Part III: Strictly scale-invariant Adam toy test (beta1=0.9, beta2=0.95)
    under synchronous modulation s_m(t) = 1 + 0.5 sin(2*pi*m*t/N).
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

    ax.annotate(
        r"exact invariance ($\approx 0$)",
        xy=(8, 0.08), xytext=(11, 0.95),
        ha="center", va="bottom", fontsize=6.8, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[1], lw=0.85),
    )

    style.align_xlabels(fig, axes)
    STATS["fig3_row_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig3_oscillation_memory_breakdown")
    plt.close(fig)


if __name__ == "__main__":
    fig1_part1_geometry()
    _plot_wsd_panels(["no_wd", "const_wd"], "fig2_part1_wsd_wd")
    _plot_wsd_panels(["no_wd", "const_wd", "scaled_wd", "hyperball"], "fig2_part2_wsd_interventions")
    fig3_oscillation_memory_breakdown()
    print("=== FIGURE STATS ===")
    for k, v in STATS.items():
        print(f"  {k}: {v}")
