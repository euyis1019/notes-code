"""Toy numerical simulations for:
"训练优化中，权重范数到底重不重要？从 Scale Invariance 到有效学习率"

1. Discrete spherical norm & effective angular step dynamics under WSD schedule
   (No WD, Constant WD, Scaled WD, Hyperball).
2. Strictly scale-invariant Adam simulation under synchronous sinusoidal modulation
   s_m(t) = 1 + A sin(2*pi*m*t/N), keeping instantaneous ELR = eta_t / ||W_t|| identical
   while exposing optimizer state memory lag (beta_1, beta_2).
"""
import numpy as np


def wsd_schedule(n_steps=1200, eta_max=0.02, warmup=100, decay_start=850, eta_min=0.0):
    t = np.arange(n_steps, dtype=float)
    eta = np.empty(n_steps, dtype=float)
    for i in range(n_steps):
        if i < warmup:
            eta[i] = eta_max * (i + 1) / warmup
        elif i < decay_start:
            eta[i] = eta_max
        else:
            frac = (i - decay_start) / max(1, n_steps - 1 - decay_start)
            eta[i] = eta_max * (1.0 - frac) + eta_min * frac
    return t, eta


def simulate_wsd_spherical_dynamics(
    n_steps=1200,
    eta_max=0.02,
    lam0=0.20,
    r0=0.22,
    u_norm=3.0,
    warmup=100,
    decay_start=850,
):
    """Exact orthogonal-update discrete dynamics:
    W_{t+1} = (1 - eta_t * lam_t) W_t - eta_t U_t, with <W_t, U_t> = 0.
    Relaxation timescale tau = 1 / (eta_max * lam0) = 250 steps, so Stable (750 steps = 3*tau)
    clearly reaches Rotational Equilibrium R_eq = sqrt(eta_max / (2*lam0)) * u_norm ~ 0.671,
    and Decay (350 steps) clearly separates Constant WD (norm shrinks) from Scaled WD (norm flat).
    """
    t, eta = wsd_schedule(n_steps, eta_max=eta_max, warmup=warmup, decay_start=decay_start)

    def run_wd(mode):
        R = np.empty(n_steps, dtype=float)
        alpha = np.empty(n_steps, dtype=float)
        r = float(r0)
        for i in range(n_steps):
            R[i] = r
            e = eta[i]
            if mode == "no_wd":
                lam = 0.0
            elif mode == "const_wd":
                lam = lam0
            elif mode == "scaled_wd":
                lam = lam0 * (e / eta_max)
            elif mode == "hyperball":
                alpha[i] = np.arctan(e * u_norm / r0)
                continue
            else:
                raise ValueError(mode)
            rad = (1.0 - e * lam) * r
            tan = e * u_norm
            alpha[i] = np.arctan2(tan, rad)
            r = np.hypot(rad, tan)
        return R, alpha

    out = {"t": t, "eta": eta, "warmup": warmup, "decay_start": decay_start, "r0": r0}
    out["r_eq"] = np.sqrt(eta_max / (2.0 * lam0)) * u_norm
    for mode in ("no_wd", "const_wd", "scaled_wd", "hyperball"):
        R, alpha = run_wd(mode)
        out[mode] = {"R": R, "alpha": alpha}
    return out


def simulate_oscillation_memory(
    ms=(1, 2, 4, 8, 16, 32),
    n_steps=1200,
    dim=64,
    amp=0.5,
    base_lr=0.03,
    beta1=0.9,
    beta2=0.95,
    eps=1e-8,
    noise_std=0.06,
    seed=7,
):
    """Strictly scale-invariant directional quadratic loss:
        L(W) = 0.5 * sum_i a_i (W_hat_i - w*_i)^2,   W_hat = W / ||W||_2.
    Synchronous modulation R_t = s_m(t) * R_0 and eta_t = s_m(t) * eta_base(t)
    keeps instantaneous ELR_t = eta_t / R_t === eta_base(t) / R_0 strictly identical.
    """
    rng = np.random.default_rng(seed)
    a = np.geomspace(1.0, 20.0, dim)
    a = a / np.mean(a)
    w_star = rng.normal(size=dim)
    w_star /= np.linalg.norm(w_star)
    w0_dir = rng.normal(size=dim)
    w0_dir /= np.linalg.norm(w0_dir)
    noises = rng.normal(0.0, noise_std, size=(n_steps, dim))

    _, eta_base = wsd_schedule(
        n_steps=n_steps, eta_max=base_lr, warmup=50, decay_start=750, eta_min=0.003
    )

    def loss_and_grad(w, noise_vec):
        r = np.linalg.norm(w)
        u = w / r
        diff = u - w_star
        loss = 0.5 * float(np.sum(a * diff * diff))
        g_u = a * diff + noise_vec
        g_tan = g_u - float(np.dot(g_u, u)) * u
        g_w = g_tan / r
        return loss, g_w

    def run_adam(m_freq):
        w = w0_dir.copy()
        m_buf = np.zeros(dim)
        v_buf = np.zeros(dim)
        losses = np.empty(n_steps)
        eff_step = np.empty(n_steps)
        s_arr = np.ones(n_steps)
        for t in range(n_steps):
            s = 1.0 if m_freq == 0 else 1.0 + amp * np.sin(2.0 * np.pi * m_freq * t / n_steps)
            s_arr[t] = s
            w = (w / np.linalg.norm(w)) * s
            loss, g = loss_and_grad(w, noises[t])
            losses[t] = loss

            m_buf = beta1 * m_buf + (1.0 - beta1) * g
            v_buf = beta2 * v_buf + (1.0 - beta2) * (g * g)
            m_hat = m_buf / (1.0 - beta1 ** (t + 1))
            v_hat = v_buf / (1.0 - beta2 ** (t + 1))
            upd = m_hat / (np.sqrt(v_hat) + eps)
            eta_t = s * eta_base[t]
            w_new = w - eta_t * upd
            u_old = w / np.linalg.norm(w)
            u_new = w_new / np.linalg.norm(w_new)
            eff_step[t] = float(np.linalg.norm(u_new - u_old))
            w = u_new * s
        return losses, eff_step, s_arr

    def run_memoryless(m_freq):
        w = w0_dir.copy()
        losses = np.empty(n_steps)
        for t in range(n_steps):
            s = 1.0 if m_freq == 0 else 1.0 + amp * np.sin(2.0 * np.pi * m_freq * t / n_steps)
            w = (w / np.linalg.norm(w)) * s
            loss, g = loss_and_grad(w, noises[t])
            losses[t] = loss
            upd = g / (np.sqrt(np.mean(g * g)) + eps)
            eta_t = s * eta_base[t]
            w = w - eta_t * upd
            w = (w / np.linalg.norm(w)) * s
        return losses

    base_adam, base_step, _ = run_adam(0)
    base_mem = run_memoryless(0)

    adam_curves = {}
    adam_mad = []
    mem_mad = []
    for m_freq in ms:
        l_a, _, _ = run_adam(m_freq)
        l_m = run_memoryless(m_freq)
        adam_curves[m_freq] = l_a
        adam_mad.append(float(np.mean(np.abs(l_a - base_adam))))
        mem_mad.append(float(np.mean(np.abs(l_m - base_mem))))

    return {
        "t": np.arange(n_steps),
        "ms": np.array(ms, dtype=float),
        "base_adam": base_adam,
        "adam_curves": adam_curves,
        "adam_mad": np.array(adam_mad),
        "mem_mad": np.array(mem_mad),
    }


if __name__ == "__main__":
    wsd = simulate_wsd_spherical_dynamics()
    print("WSD R_eq:", round(wsd["r_eq"], 4))
    for k in ("no_wd", "const_wd", "scaled_wd", "hyperball"):
        print(
            f"  {k:10s}: R(end_stable)={wsd[k]['R'][849]:.3f}, R(end)={wsd[k]['R'][-1]:.3f}, "
            f"alpha(100)={wsd[k]['alpha'][100]:.4f}, alpha(849)={wsd[k]['alpha'][849]:.4f}"
        )
    osc = simulate_oscillation_memory()
    print("Oscillation MAD (Adam vs Memoryless):")
    for m, a_err, m_err in zip(osc["ms"], osc["adam_mad"], osc["mem_mad"]):
        print(f"  m={int(m):2d}: Adam MAD={a_err:.5f}, Memoryless MAD={m_err:.2e}")
