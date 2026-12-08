"""Reproduce the published figures for:
"Weight Space 中的矩阵几何：Model Merging 视角"
  ZH: https://notes.ifguo1019.com/posts/weight-matrix-merging/
  EN: https://notes.ifguo1019.com/en/posts/weight-matrix-merging/

Follows the research-figures house style (figkit/style.py).
Usage:
    python3 make_figs.py [warm|cool]
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from figkit import style
from figkit.style import REDS, BLUES, INK2, FULL_W, DASH, DASH_S

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
OUT = str(HERE / "figs")
DATA_PATH = HERE / "data" / "real_clip_b32_data.json"
STATS = {}


def _load_real_clip_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def fig2_knife2_spectrum():
    """Post-hoc singular spectrum shaping on real CLIP ViT-B/32 (8 tasks, 12-block median mlp.c_fc):
    Iso-C (flatten all, nuclear-norm preserving), Subspace Boosting (lift tail), SVC (shrink head).
    """
    data = _load_real_clip_data()["spectrum_c_fc_12block_median"]
    S_ta = np.array(data["S_ta"])
    S_iso = np.array(data["S_iso"])
    S_sb = np.array(data["S_sb"])
    S_svc = np.array(data["S_svc"])
    k_sb = int(data["k_sb"])
    beta = float(data["beta_sb"])
    ks = np.arange(1, len(S_ta) + 1)

    fig, axes = plt.subplots(
        1, 3, figsize=(FULL_W, 2.35), sharey=True,
        gridspec_kw=dict(wspace=0.12),
    )

    panels = [
        (axes[0], S_iso, "Iso-C", "(a) Iso-C (flatten all)"),
        (axes[1], S_sb, f"Subspace Boost ($\\beta$={beta:.2f})", "(b) Subspace Boost (lift tail)"),
        (axes[2], S_svc, "SVC ($\\alpha_{\\min}$=0.7)", "(c) SVC (shrink head)"),
    ]

    for idx, (ax, S_m, label_m, title) in enumerate(panels):
        ax.plot(ks, S_ta, color=REDS[1], ls=DASH, lw=1.45, alpha=0.9, label="Task Arithmetic", zorder=3)
        ax.plot(ks, S_m, color=BLUES[1], lw=1.95, label=label_m, zorder=4)
        ax.fill_between(
            ks, S_m, S_ta, where=(S_m < S_ta),
            color=REDS[0], alpha=0.28, lw=0, interpolate=True, zorder=2,
        )
        ax.fill_between(
            ks, S_m, S_ta, where=(S_m > S_ta),
            color=BLUES[0], alpha=0.35, lw=0, interpolate=True, zorder=2,
        )
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(1, len(S_ta))
        ax.set_ylim(4.5e-3, 0.55)
        ax.set_xticks([1, 256, 512, 768])
        ax.set_xlabel("singular value index $k$")
        if idx == 0:
            ax.set_ylabel(r"singular value $\sigma_k$")
        else:
            ax.tick_params(labelleft=False)
        ax.legend(loc="upper right", fontsize=6.4, handlelength=1.6)
        ax.set_title(title, fontsize=8.8)

    # Panel (a) Iso-C annotations
    ax = axes[0]
    ax.annotate(
        r"same $\|\Delta\|_*$",
        xy=(480, S_iso[0]), xytext=(360, 0.115),
        ha="center", fontsize=6.8, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )
    ax.annotate(
        "lift tail",
        xy=(640, S_iso[0] * 0.92), xytext=(590, 0.0085),
        ha="center", fontsize=6.6, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )

    # Panel (b) Subspace Boost annotations
    ax = axes[1]
    ax.axvline(k_sb, color=INK2, lw=0.85, ls=DASH_S, zorder=2)
    ax.text(
        k_sb - 24, 0.135, "head\nkept", ha="right", va="top",
        fontsize=6.6, color=INK2, bbox=style.bb(),
    )
    ax.annotate(
        "tail lifted\nto floor",
        xy=(620, S_sb[-1] * 0.92), xytext=(590, 0.0072),
        ha="center", fontsize=6.6, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.8),
    )

    # Panel (c) SVC annotations
    ax = axes[2]
    head_ratio = S_ta[0] / S_svc[0]
    ax.annotate(
        f"head shrunk\n({head_ratio:.1f}" + r"$\times$ at $k$=1)",
        xy=(14, S_svc[13]), xytext=(270, 0.13),
        ha="center", fontsize=6.6, color=REDS[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=REDS[2], lw=0.8),
    )
    ax.text(
        555, 0.0072, "tail mostly\npreserved", ha="center", va="bottom",
        fontsize=6.6, color=INK2, bbox=style.bb(),
    )

    STATS["fig2_rank"] = int(len(S_ta))
    STATS["fig2_ta_s1"] = round(float(S_ta[0]), 4)
    STATS["fig2_iso_sbar"] = round(float(S_iso[0]), 4)
    STATS["fig2_sb_k80"] = k_sb
    STATS["fig2_sb_floor"] = round(float(S_sb[-1]), 4)
    STATS["fig2_svc_s1"] = round(float(S_svc[0]), 4)
    STATS["fig2_svc_head_shrink_k1"] = round(float(head_ratio), 2)

    style.align_xlabels(fig, axes)
    STATS["fig2_row_misalignment_pt"] = style.check_row(fig, axes)
    style.save(fig, "fig2_knife2_spectrum", OUT)
    plt.close(fig)


def fig3_knife3_activation_swudi():
    """Weight vs. input-activation metric on all 74 linear layers of CLIP ViT-B/32 (8 tasks),
    and SWUDI spectral filtering over the real WUDI proxy Gram eigenvalue spectrum.
    """
    real = _load_real_clip_data()
    tail_frob = np.array(real["activation_tail90_74layers"]["tail_share_frobenius"]) * 100.0
    tail_inp = np.array(real["activation_tail90_74layers"]["tail_share_input_only"]) * 100.0
    eigs_c = np.array(real["wudi_proxy_gram_c_fc_12block_median_eigs"])

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.55), gridspec_kw=dict(wspace=0.34))

    # (a) Real 74-layer Frobenius vs Input-activation tail-90% energy share
    ax = axes[0]
    lim_x = (4.0, 68.0)
    lim_y = (0.03, 72.0)
    diag = np.array([4.0, 68.0])
    ax.plot(diag, diag, color=INK2, ls=DASH, lw=1.0, zorder=1)
    ax.text(
        5.1, 6.6, r"$y = x$ (equal)", rotation=22, ha="left", va="bottom",
        fontsize=6.7, color=INK2,
    )

    y_clipped = np.clip(tail_inp, 0.045, None)
    ax.scatter(
        tail_frob, y_clipped, s=16, color=BLUES[1], edgecolors="white",
        linewidths=0.45, alpha=0.88, zorder=3, label="74 linear layers (CLIP ViT-B/32)",
    )

    med_x = float(np.median(tail_frob))
    med_y = float(np.median(tail_inp))
    ax.plot([med_x, med_x], [med_y, med_x], color=REDS[1], lw=1.3, ls=DASH_S, zorder=4)
    ax.plot(med_x, med_x, **style.dot(REDS[1], ms=4.5), zorder=5)
    ax.plot(med_x, med_y, **style.dot(BLUES[2], ms=5.2), zorder=5)
    ax.annotate(
        f"median: {med_x:.1f}% " + r"$\to$" + f" {med_y:.1f}%\n({med_x/med_y:.1f}" + r"$\times$ lower under $A$)",
        xy=(med_x, med_y), xytext=(11.8, 0.23),
        ha="center", fontsize=6.7, color=BLUES[2], bbox=style.infobox(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.85, connectionstyle="arc3,rad=0.15"),
    )
    ax.text(
        0.04, 0.94, "74/74 layers below $y=x$",
        transform=ax.transAxes, va="top", fontsize=6.8, color=INK2, bbox=style.bb(),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim_x)
    ax.set_ylim(*lim_y)
    ax.set_xticks([5, 10, 20, 50])
    ax.set_xticklabels(["5", "10", "20", "50"])
    ax.set_yticks([0.1, 1, 10, 50])
    ax.set_yticklabels(["0.1", "1", "10", "50"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("tail-90% energy, weight norm (%)")
    ax.set_ylabel("tail-90% energy, input metric $A$ (%)")
    ax.set_title("(a) Weight vs. input-activation metric")

    # (b) SWUDI spectral filtering over real CLIP ViT-B/32 WUDI proxy Gram eigenvalues
    ax = axes[1]
    lam_min, lam_max = float(eigs_c.min()), float(eigs_c.max())
    lam_grid = np.geomspace(1.5e-4, 0.55, 400)
    t_swudi = 250.0
    lam_cut = float(np.percentile(eigs_c, 10))
    inv_exact = 1.0 / lam_grid
    grad_flow = (1.0 - np.exp(-t_swudi * lam_grid)) / lam_grid
    swudi_trunc = np.where(lam_grid >= lam_cut, grad_flow, np.nan)

    ax.axvspan(lam_grid.min(), lam_cut, color=REDS[0], alpha=0.24, lw=0, zorder=1)
    ax.axvline(lam_cut, color=INK2, lw=0.85, ls=DASH_S, zorder=2)

    ax.plot(lam_grid, inv_exact, color=REDS[1], ls=DASH, lw=1.7, label=r"Exact inverse $1/\lambda$", zorder=3)
    ax.plot(lam_grid, grad_flow, color=BLUES[0], lw=1.5, label=r"Grad. flow $(1-e^{-t\lambda})/\lambda$", zorder=4)
    ax.plot(lam_grid, swudi_trunc, color=BLUES[1], lw=2.2, label="SWUDI (filtered + cutoff)", zorder=5)

    rug_sample = eigs_c[::4]
    ax.plot(
        rug_sample, np.full_like(rug_sample, 1.55), "|",
        color=INK2, alpha=0.38, ms=4.2, mew=0.65, zorder=2,
    )
    ax.text(
        1.5e-2, 3.0,
        r"CLIP $C$ eigs ($\kappa \approx 1.9\times 10^3$)",
        ha="center", va="bottom", fontsize=6.4, color=INK2, bbox=style.bb(),
    )

    ax.text(
        4.8e-4, 22.0, "noisy tail\n(dropped)", ha="center", va="bottom",
        fontsize=6.7, color=REDS[2], bbox=style.bb(),
    )
    ax.text(
        lam_cut * 1.25, 22.0, "cutoff", ha="left", va="bottom",
        fontsize=6.8, color=INK2, bbox=style.bb(),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lam_grid.min(), lam_grid.max())
    ax.set_ylim(1.2, 1.0e4)
    ax.set_xlabel(r"eigenvalue $\lambda$ of proxy Gram $C$")
    ax.set_ylabel("inverse scaling gain")
    ax.legend(loc="upper right", fontsize=6.4)
    ax.set_title("(b) SWUDI spectral filtering")

    STATS["fig3_n_layers"] = int(len(tail_frob))
    STATS["fig3_below_diag"] = int(np.sum(tail_inp < tail_frob))
    STATS["fig3_med_frob_pct"] = round(med_x, 2)
    STATS["fig3_med_inp_pct"] = round(med_y, 2)
    STATS["fig3_ratio_frob_over_inp"] = round(med_x / med_y, 2)
    STATS["fig3_wudi_cond"] = round(lam_max / lam_min, 1)
    STATS["fig3_lam_cut"] = round(lam_cut, 5)

    style.align_xlabels(fig, axes)
    STATS["fig3_row_misalignment_pt"] = style.check_row(fig, axes)
    style.save(fig, "fig3_knife3_activation_swudi", OUT)
    plt.close(fig)


if __name__ == "__main__":
    fig2_knife2_spectrum()
    fig3_knife3_activation_swudi()
    print("=== FIGURE STATS ===")
    for k_, v_ in STATS.items():
        print(f"  {k_}: {v_}")
