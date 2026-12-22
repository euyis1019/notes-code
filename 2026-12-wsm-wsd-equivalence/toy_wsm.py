"""Reproducible toy models for:
"WSM 与 WSD 到底等不等价？从降噪玩具模型到五层实证拆解"

1. River-Valley discrete OU trade-off: lag penalty A = rW/2 vs denoising gain J = G(1 - 2*tau/W)
   verified against Monte Carlo discrete OU trajectories.
2. Three-step 1D quadratic counterexample L(x) = 0.5 * x^2 separating algebraic tail-sum weights
   from re-evaluated gradient trajectories (M = 7/24 vs D = 5/18, gap = 1/72).
"""
import numpy as np


def ou_window_analytic(W_grid, G=0.10, tau=20.0, r=0.0):
    """Expected L(M) - L(C) = A - J for uniform averaging over window W."""
    W = np.asarray(W_grid, dtype=float)
    A = 0.5 * r * W
    # Exact continuous-time OU variance reduction factor for uniform average over [0, W]:
    # Var(bar_y) / Var(y) = (2*tau/W) * (1 - (tau/W)*(1 - exp(-W/tau)))
    u = W / tau
    var_ratio = (2.0 / u) * (1.0 - (1.0 - np.exp(-u)) / u)
    J = G * (1.0 - var_ratio)
    return A, J, A - J


def simulate_ou_mc(W_list, eta=0.05, h=1.0, sigma=2.0, r=0.0, n_seeds=2000, burn_in=400, seed=42):
    """Discrete OU Monte Carlo verification of E[L(M) - L(C)] across window lengths."""
    rng = np.random.default_rng(seed)
    max_W = int(max(W_list))
    total_T = burn_in + max_W + 1
    y = np.zeros((n_seeds, total_T), dtype=float)
    noise = rng.normal(0.0, sigma, size=(n_seeds, total_T))
    for t in range(total_T - 1):
        y[:, t + 1] = (1.0 - eta * h) * y[:, t] - eta * noise[:, t]

    # Exact discrete stationary excess G_disc = 0.5 * h * eta * sigma^2 / (h * (2 - eta*h))
    G_disc = 0.5 * eta * (sigma ** 2) / (2.0 - eta * h)
    y_end = y[:, -1]
    loss_end = 0.5 * h * (y_end ** 2)

    deltas = []
    for W in W_list:
        W_int = int(W)
        seg = y[:, -W_int:]  # last W steps including endpoint
        y_bar = seg.mean(axis=1)
        loss_bar = 0.5 * h * (y_bar ** 2)
        # Linear drift along river adds exact lag r * (W - 1) / 2
        lag = 0.5 * r * (W_int - 1)
        deltas.append(float(np.mean(loss_bar - loss_end) + lag))
    return G_disc, np.array(deltas)


def three_step_quadratic():
    """Exact 3-step trajectory for L(x) = 0.5 * x^2 from x0 = 1.
    Constant eta = 1/2 -> x = [1, 1/2, 1/4, 1/8]; uniform average of (x1, x2, x3) = 7/24.
    Tail-sum step sizes for averaging (x1, x2, x3) are (1/2, 1/3, 1/6) -> re-run ends at 5/18.
    """
    x0 = 1.0
    # Constant LR = 1/2
    x_const = [x0]
    for _ in range(3):
        x_const.append(x_const[-1] - 0.5 * x_const[-1])
    M = float(np.mean(x_const[1:]))  # (1/2 + 1/4 + 1/8) / 3 = 7/24

    # Re-run with matched tail-sum schedule (1/2, 1/3, 1/6)
    etas_tail = [0.5, 1.0 / 3.0, 1.0 / 6.0]
    x_rerun = [x0]
    for eta in etas_tail:
        x_rerun.append(x_rerun[-1] - eta * x_rerun[-1])
    D = x_rerun[-1]  # 1 * (1/2) * (2/3) * (5/6) = 5/18

    return {
        "steps": np.array([0, 1, 2, 3]),
        "x_const": np.array(x_const),
        "x_rerun": np.array(x_rerun),
        "M": M,
        "D": D,
        "gap": M - D,  # 7/24 - 5/18 = 1/72
    }


if __name__ == "__main__":
    res = three_step_quadratic()
    print(f"3-step quadratic: M={res['M']:.6f} (7/24={7/24:.6f}), D={res['D']:.6f} (5/18={5/18:.6f}), gap={res['gap']:.6f} (1/72={1/72:.6f})")
    G_disc, mc_late = simulate_ou_mc([20, 60, 120, 240, 400], r=0.00012)
    print(f"OU MC (late, G_disc={G_disc:.4f}):", np.round(mc_late, 4))
