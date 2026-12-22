"""Reproduce the figures for:
"WSM 与 WSD 到底等不等价？从降噪玩具模型到五层实证拆解"

Follows the research-figures house style (figkit/style.py) with transparent outer margins
(facecolor="none") for seamless blending on warm-paper blog pages.
Usage:
    python3 make_figs.py [warm|cool]
"""
import csv
import json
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
from matplotlib.lines import Line2D

from figkit import style
from figkit.style import REDS, BLUES, ORANGE, GREEN, INK, INK2, GRAY, FULL_W, DASH, DASH_S, DOT
import toy_wsm as tw

style.apply(sys.argv[1] if len(sys.argv) > 1 else "warm")
OUT = str(HERE / "figs")
DATA = HERE / "data"
STATS = {}


def _save_blog_fig(fig, name):
    """Save transparent-outer PNG (blends into warm blog paper) + standard PDF."""
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), facecolor="none")
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), facecolor="white")


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ==============================================================================
# Figure 1: Toy Model — Early vs Late A-J Trade-off & 3-Step Trajectory Split
# ==============================================================================
def fig1_toy_early_late_tradeoff():
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 2.85),
        gridspec_kw=dict(wspace=0.30),
    )

    # ---- Panel (a): River-Valley OU early (high r) vs late (low r) ----
    ax = axes[0]
    eta, h, sigma = 0.05, 1.0, 2.0
    tau = 1.0 / (eta * h)  # 20 steps
    G = 0.5 * eta * (sigma ** 2) / (2.0 - eta * h)

    W_grid = np.linspace(1.0, 600.0, 300)
    r_early = 0.00125   # early high-SNR regime: progress lag dominates
    r_late = 0.000045   # late low-SNR regime: variance dominates

    _, _, d_early = tw.ou_window_analytic(W_grid, G=G, tau=tau, r=r_early)
    _, _, d_late = tw.ou_window_analytic(W_grid, G=G, tau=tau, r=r_late)

    # Monte Carlo verification points
    W_mc = np.array([40, 120, 240, 400, 560])
    _, mc_early = tw.simulate_ou_mc(W_mc, eta=eta, h=h, sigma=sigma, r=r_early, n_seeds=2500, seed=7)
    _, mc_late = tw.simulate_ou_mc(W_mc, eta=eta, h=h, sigma=sigma, r=r_late, n_seeds=2500, seed=7)

    ax.axhline(0.0, color=INK, lw=0.85, ls=DASH_S, zorder=2)
    ax.axhline(-1.0, color=GRAY, lw=0.8, ls=DOT, zorder=1)
    ax.text(29.0, -0.95, r"noise floor $-G$", fontsize=6.7, color=INK2, ha="right", va="bottom")

    x_tau = W_grid / tau
    ax.fill_between(x_tau, 0.0, d_early / G, where=(d_early > 0), color=REDS[0], alpha=0.22, lw=0)
    ax.fill_between(x_tau, 0.0, d_late / G, where=(d_late < 0), color=BLUES[0], alpha=0.28, lw=0)

    ax.plot(x_tau, d_early / G, color=REDS[1], lw=1.75, label=r"Early (high SNR, large $r$)", zorder=4)
    ax.plot(W_mc / tau, mc_early / G, **style.dot(REDS[1], ms=4.2), zorder=5)

    ax.plot(x_tau, d_late / G, color=BLUES[1], lw=1.75, label=r"Late (low SNR, $r \to 0$)", zorder=4)
    ax.plot(W_mc / tau, mc_late / G, **style.dot(BLUES[1], ms=4.2), zorder=5)

    idx_opt = int(np.argmin(d_late))
    ax.plot(x_tau[idx_opt], d_late[idx_opt] / G, marker="D", ms=5.0, color=BLUES[2],
            mec="white", mew=0.8, zorder=6)
    ax.annotate(
        r"$W^* \approx 2\sqrt{\tau G / r}$",
        xy=(x_tau[idx_opt], d_late[idx_opt] / G),
        xytext=(x_tau[idx_opt] + 3.2, -0.32),
        fontsize=7.1, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[2], lw=0.9),
    )

    ax.text(22.5, 0.68, r"WSM lags ($A > J$)", fontsize=6.9, color=REDS[2], ha="center", bbox=style.bb())
    ax.text(8.8, -0.52, r"denoising ($J > A$)", fontsize=6.9, color=BLUES[2], ha="center", bbox=style.bb())

    ax.set_xlim(0, 30.2)
    ax.set_ylim(-1.12, 2.35)
    ax.set_xlabel(r"averaging window $W / \tau$")
    ax.set_ylabel(r"net loss change $(L(M)-L(C)) / G$")
    ax.set_title(r"(a) Early lag vs. late denoising ($A - J$)", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.92)

    # ---- Panel (b): 3-step L(x) = 0.5 x^2 algebraic vs re-run split ----
    ax = axes[1]
    res = tw.three_step_quadratic()
    s = res["steps"]

    ax.plot(s, res["x_const"], "-o", color=INK, lw=1.55, ms=4.6, mec="white", mew=0.8,
            label=r"Constant $\eta=\frac{1}{2}$", zorder=3)
    ax.plot(s, res["x_rerun"], "-s", color=REDS[1], lw=1.7, ms=4.8, mec="white", mew=0.8,
            label=r"Re-run $(\frac{1}{2}, \frac{1}{3}, \frac{1}{6})$", zorder=4)
    ax.plot(3.0, res["M"], marker="D", ms=6.0, color=BLUES[1], mec="white", mew=0.9,
            label=r"Uniform avg $M=\frac{7}{24}$", zorder=6)

    for k in [1, 2, 3]:
        ax.plot([k, 3.0], [res["x_const"][k], res["M"]], color=BLUES[0], lw=0.9, ls=DOT, zorder=2)

    ax.text(0.14, 1.00, r"$x_0=1$", fontsize=7.2, color=INK, ha="left", va="center")
    ax.text(1.07, 0.54, r"$\frac{1}{2}$", fontsize=7.4, color=INK, ha="left", va="bottom")
    ax.text(2.04, 0.38, r"$\frac{1}{3}$", fontsize=7.4, color=REDS[2], ha="left", va="bottom")
    ax.text(2.06, 0.21, r"$\frac{1}{4}$", fontsize=7.4, color=INK2, ha="left", va="top")
    ax.text(2.88, 0.11, r"$C=\frac{1}{8}$", fontsize=7.1, color=INK2, ha="right", va="top")

    ax.annotate(
        r"$M = \frac{7}{24}$",
        xy=(3.0, res["M"]),
        xytext=(2.36, 0.62),
        fontsize=7.3, color=BLUES[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=BLUES[1], lw=0.95),
    )
    ax.annotate(
        r"$D = \frac{5}{18}$",
        xy=(3.0, res["D"]),
        xytext=(2.36, 0.45),
        fontsize=7.3, color=REDS[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=REDS[1], lw=0.95),
    )
    ax.text(
        0.04, 0.06,
        r"$M - D = \frac{1}{72}$" + "\n(100% rerun feedback)",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=6.8, color=INK, bbox=style.infobox(),
    )

    ax.set_xlim(-0.18, 3.28)
    ax.set_ylim(0.0, 1.12)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel(r"gradient step $t$ on $L(x) = \frac{1}{2}x^2$")
    ax.set_ylabel(r"iterate value $x_t$")
    ax.set_title("(b) Tail-sum match still splits trajectory", fontsize=8.8)
    ax.legend(loc="upper right", fontsize=6.5, framealpha=0.92)

    style.align_xlabels(fig, axes)
    STATS["fig1_row_misalignment_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig1_toy_early_late_tradeoff")
    plt.close(fig)


# ==============================================================================
# Figure 2: OLMoE-1B-7B Four-Layer Audit (Real Verified Data from paper-a)
# ==============================================================================
def fig2_olmoe_four_layer_audit():
    end_rows = {r["rate"]: r for r in _read_csv(DATA / "olmoe_endpoints.csv")}
    lev_rows = {(r["scale"], r["method"]): r for r in _read_csv(DATA / "olmoe_levels.csv")}
    grams = json.loads((DATA / "olmoe_grams.json").read_text())
    ent_rows = [r for r in _read_csv(DATA / "olmoe_entropy.csv") if r["scale"] == "0p3x"]

    rates = ["0.3x", "0.5x", "1x", "3x", "6x"]
    x_mult = np.array([0.3, 0.5, 1.0, 3.0, 6.0])
    dnll = np.array([abs(float(end_rows[r]["u6"]) - float(end_rows[r]["wsd"])) for r in rates])
    kl_vals = np.array([float(lev_rows[(r, "uniform6")]["kl_to_wsd"]) for r in rates])
    aff_floor = np.array([float(grams[r.replace(".", "p")]["relative_floors"][0]) * 100.0 for r in rates])

    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 2.85),
        gridspec_kw=dict(wspace=0.40),
    )

    # ---- Panel (a): Macro |ΔNLL| vs KL (left log) & Oracle L2 floor (right linear) ----
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.grid(False)

    l1, = ax.plot(x_mult, kl_vals, "-o", color=BLUES[1], ms=4.8, mec="white", mew=0.8, lw=1.75,
                  label=r"L3: $\mathrm{KL}(P_M\Vert P_D)$", zorder=4)
    l2, = ax.plot(x_mult, dnll, "-s", color=REDS[1], ms=4.5, mec="white", mew=0.8, lw=1.65,
                  label=r"Macro: $|L(M)-L(D)|$", zorder=4)
    l3, = ax2.plot(x_mult, aff_floor, "--^", color=INK, ms=4.4, mec="white", mew=0.7, lw=1.35,
                   label=r"L1: Oracle 12-ckpt L2 (%)", zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x_mult)
    ax.set_xticklabels(["0.3x", "0.5x", "1x", "3x", "6x"])
    ax.minorticks_off()
    ax.set_ylim(2.2e-4, 0.18)
    ax2.set_ylim(0, 27)
    ax2.set_yticks([0, 5, 10, 15, 20, 25])
    ax2.set_ylabel("Oracle rel. L2 floor (%)", color=INK2)
    ax2.tick_params(axis="y", labelcolor=INK2)

    ax.annotate(
        "", xy=(0.30, kl_vals[0] * 0.85), xytext=(0.30, dnll[0] * 1.25),
        arrowprops=dict(arrowstyle="<->", color=BLUES[2], lw=1.0),
    )
    ax.text(0.33, 0.0085, r"$40\times$ gap" + "\n(0.45 vs 18.1)",
            fontsize=6.5, color=BLUES[2], ha="left", va="center", bbox=style.bb())

    ax.set_xlabel("peak LR multiplier (OLMoE-1B-7B)")
    ax.set_ylabel("NLL gap / token KL (nats)")
    ax.set_title("(a) Parameter & KL diverge as NLL ties", fontsize=8.8)

    ax.legend(handles=[l1, l2, l3], loc="lower right", fontsize=6.3, framealpha=0.92)

    # ---- Panel (b): 0.3x Entropy Deciles (4.19M tokens) ----
    ax = axes[1]
    dec = np.array([int(r["decile"]) for r in ent_rows])
    diff_mnats = np.array([float(r["M_minus_D"]) * 1000.0 for r in ent_rows])
    bar_cols = [REDS[1] if v > 0 else BLUES[1] for v in diff_mnats]

    ax.axhline(0.0, color=INK, lw=0.85, zorder=2)
    ax.bar(dec, diff_mnats, width=0.68, color=bar_cols, edgecolor="white", linewidth=0.5, zorder=3)

    ax.text(3.3, 1.15, "Low entropy (factual)\nWSM worse than WSD",
            fontsize=6.7, color=REDS[2], ha="center", va="bottom", bbox=style.bb())
    ax.text(8.5, 1.15, "High entropy (open)\nWSM beats WSD",
            fontsize=6.7, color=BLUES[2], ha="center", va="bottom", bbox=style.bb())

    ax.text(
        0.04, 0.07,
        r"0.3x overall: $|\Delta\mathrm{NLL}| = 0.45$ mnats" + "\nMMLU: +0.68 pp net, 17.4% flips",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=6.6, color=INK, bbox=style.infobox(),
    )

    ax.set_xticks(dec)
    ax.set_xticklabels([f"D{d}" for d in dec], fontsize=7.5)
    ax.set_xlim(0.3, 10.7)
    ax.set_ylim(-4.1, 2.35)
    ax.set_xlabel("WSD prediction-entropy decile (4.19M tokens)")
    ax.set_ylabel(r"$L(M) - L(D)$ (milli-nats)")
    ax.set_title("(b) 0.3x NLL tie masks entropy cancellation", fontsize=8.8)

    style.align_xlabels(fig, axes)
    STATS["fig2_row_misalignment_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig2_olmoe_four_layer_audit")
    plt.close(fig)


# ==============================================================================
# Figure 3: L5 Downstream Robustness — SFT Reversals & Curvature Context
# ==============================================================================
def fig3_l5_ptq_sft_reversals():
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_W, 2.95),
        gridspec_kw=dict(wspace=0.45),
    )

    # ---- Panel (a): Maskey et al. 2026 (30B-A3B MoE across 4 stages) ----
    ax = axes[0]
    stages = ["Pretrain", "Mid-train", "Long-Ctx", "Post-SFT"]
    raw = {
        "MERGE":    [0.460, 0.540, 0.644, 0.363],
        "CONSTANT": [0.415, 0.556, 0.636, 0.360],
        "COOLDOWN": [0.440, 0.515, 0.637, 0.247],
    }
    best = [max(v[i] for v in raw.values()) for i in range(4)]
    cfg = {
        "MERGE":    dict(color=BLUES[1], marker="o", lw=1.8, offsets=[(0, 7), (16, -2), (0, 7), (0, 7)]),
        "CONSTANT": dict(color=INK,      marker="s", lw=1.45, offsets=[(0, -11), (0, 7), (-16, -11), (0, -11)]),
        "COOLDOWN": dict(color=REDS[1],  marker="^", lw=1.7, offsets=[(0, -11), (0, -11), (0, 0), (0, -11)]),
    }

    xs = np.arange(4)
    for name, vals in raw.items():
        pct = [100.0 * v / b for v, b in zip(vals, best)]
        c = cfg[name]
        ax.plot(xs, pct, marker=c["marker"], color=c["color"], lw=c["lw"], ms=5.0,
                mec="white", mew=0.8, label=name, zorder=4 if name != "CONSTANT" else 3)
        for i, (p, v) in enumerate(zip(pct, vals)):
            if name == "COOLDOWN" and i == 2:
                continue  # 0.637 coincides with CONSTANT 0.636
            dx, dy = c["offsets"][i]
            ax.annotate(
                f"{v:.3f}", (i, p),
                xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center", fontsize=6.4,
                color=c["color"] if name != "CONSTANT" else INK2,
            )

    ax.annotate(
        "68% of best",
        xy=(2.95, 100.0 * 0.247 / 0.363),
        xytext=(1.78, 72.5),
        fontsize=6.8, color=REDS[2], bbox=style.bb(),
        arrowprops=dict(arrowstyle="->", color=REDS[1], lw=0.9),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=7.6)
    ax.set_xlim(-0.35, 3.38)
    ax.set_ylim(60, 107)
    ax.set_xlabel("training stage (30B-A3B MoE, Good-PT-Bad-SFT)")
    ax.set_ylabel("aggregate score (% of stage best)")
    ax.set_title("(a) Cooldown drops after SFT; Merge holds", fontsize=8.8)
    ax.legend(loc="lower left", fontsize=6.5, framealpha=0.92)

    # ---- Panel (b): Yano et al. 2026 (8B, 500B tokens) PT vs SFT delta ----
    ax = axes[1]
    rows = ["WSO (no decay)", "WSD (0.1)", "WSD (0)", "Linear (0.1)", "Linear (0)", "Cosine (0.1)", "Cosine (0)"]
    d8b = [(-0.8, 1.1), (-0.2, -0.8), (0.0, -0.3), (-1.9, -0.6), (-1.8, 0.0), (-2.2, -0.3), (-2.3, -0.1)]
    y = np.arange(len(rows))[::-1]

    ax.axvline(0.0, color=INK, lw=0.85, ls=DASH_S, zorder=1)
    ax.grid(axis="y", visible=False)

    for idx, (yi, (pt, sft)) in enumerate(zip(y, d8b)):
        is_wso = (idx == 0)
        line_col = BLUES[0] if is_wso else "#c6bfb5"
        sft_col = BLUES[1] if is_wso else REDS[1]
        ax.plot([pt, sft], [yi, yi], color=line_col, lw=2.2, zorder=2, solid_capstyle="round")
        ax.plot(pt, yi, marker="o", ms=5.0, color=INK2, mec="white", mew=0.7, zorder=3)
        ax.plot(sft, yi, marker="o", ms=5.4, color=sft_col, mec="white", mew=0.8, zorder=4)
        lo, hi = min(pt, sft), max(pt, sft)
        left_val = pt if pt <= sft else sft
        right_val = sft if pt <= sft else pt
        ax.text(lo - 0.14, yi, f"{left_val:+.1f}", ha="right", va="center", fontsize=6.4, color=INK2)
        ax.text(hi + 0.14, yi, f"{right_val:+.1f}", ha="left", va="center", fontsize=6.4,
                color=BLUES[2] if is_wso else INK2)

    # Place legend and curvature callout in the completely empty right region (x > 0.55)
    handles = [
        Line2D([], [], marker="o", ls="none", ms=4.8, color=INK2, mec="white", label="PT zero-shot"),
        Line2D([], [], marker="o", ls="none", ms=5.0, color=BLUES[1], mec="white", label="SFT (WSO)"),
        Line2D([], [], marker="o", ls="none", ms=5.0, color=REDS[1], mec="white", label="SFT (decay)"),
    ]
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(0.99, 0.54),
              fontsize=6.2, handletextpad=0.3, framealpha=0.92)

    ax.text(
        0.97, 0.06,
        r"$\mathrm{L2}\to\mathrm{L5}$ sharpness:" + "\n"
        + r"Decay $2\text{-}3\times$ sharper",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.1, color=INK, bbox=style.infobox(),
    )

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=7.2)
    ax.set_xlim(-3.2, 2.85)
    ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.set_xlabel("score delta vs. best decay (8B, WSO)")
    ax.set_title("(b) Decay wins PT; no-decay flips in SFT", fontsize=8.8)

    style.align_xlabels(fig, axes)
    STATS["fig3_row_misalignment_pt"] = style.check_row(fig, axes)
    _save_blog_fig(fig, "fig3_l5_ptq_sft_reversals")
    plt.close(fig)


if __name__ == "__main__":
    fig1_toy_early_late_tradeoff()
    fig2_olmoe_four_layer_audit()
    fig3_l5_ptq_sft_reversals()
    print("Generated all 3 figures successfully.")
    for k, v in STATS.items():
        print(f"  {k}: {v}")
