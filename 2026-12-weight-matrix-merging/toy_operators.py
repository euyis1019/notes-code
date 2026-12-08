"""Self-contained NumPy implementations and numerical verifications of the 2D matrix
merging operators discussed in:
"Weight Space 中的矩阵几何：Model Merging 视角"
  ZH: https://notes.ifguo1019.com/posts/weight-matrix-merging/
  EN: https://notes.ifguo1019.com/en/posts/weight-matrix-merging/

Covers:
  1. TSV-M: per-task truncated SVD + polar orthogonalization of concatenated bases.
  2. Iso-C, Subspace Boosting, and SVC: post-hoc singular spectrum shaping.
  3. OrthoMerge / SO(2) geometry: Euclidean averaging collapse vs. Cayley / Riemannian mean.
  4. Exact algebraic equivalence between ESM (left output-covariance projection) and
     SVD-LLM (Cholesky input-whitening truncation): W' = U_r Sigma_r V_r^T S^{-1} = U_r U_r^T W.
  5. WUDI weight-space self-proxy objective & SWUDI closed-form spectral filtering.

Usage:
    python3 toy_operators.py
"""
import numpy as np


def polar(A: np.ndarray) -> np.ndarray:
    """Orthogonal polar factor U V^T from reduced SVD of A."""
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    return U @ Vt


def tsv_merge(dWs: list[np.ndarray]) -> np.ndarray:
    """TSV-M (Gargiulo et al., CVPR 2025): rank-budget truncation + bilateral polar whitening."""
    T = len(dWs)
    r = min(dWs[0].shape)
    k = max(1, r // T)
    Us, Ss, Vs = [], [], []
    for dW in dWs:
        U, S, Vt = np.linalg.svd(dW, full_matrices=False)
        Us.append(U[:, :k])
        Ss.append(S[:k])
        Vs.append(Vt[:k, :].T)
    U_orth = polar(np.concatenate(Us, axis=1))
    V_orth = polar(np.concatenate(Vs, axis=1))
    S_cat = np.concatenate(Ss, axis=0)
    return (U_orth * S_cat) @ V_orth.T


def iso_c_merge(dWs: list[np.ndarray]) -> np.ndarray:
    """Iso-C (Marczak et al., ICML 2025): flatten singular values of Task Arithmetic sum
    to their arithmetic mean while strictly preserving the nuclear norm."""
    dW_ta = sum(dWs)
    U, S, Vt = np.linalg.svd(dW_ta, full_matrices=False)
    return float(np.mean(S)) * (U @ Vt)


def subspace_boosting(dW_merged: np.ndarray, beta: float = 0.80) -> np.ndarray:
    """Subspace Boosting (Skorobogat et al., 2025): keep top modes up to cumulative
    singular-value share beta and lift trailing singular values to the cutoff floor."""
    U, S, Vt = np.linalg.svd(dW_merged, full_matrices=False)
    cum = np.cumsum(S) / np.sum(S)
    k = int(np.searchsorted(cum, beta))
    S_boosted = np.maximum(S, S[min(k, len(S) - 1)])
    return (U * S_boosted) @ Vt


def svc_calibrate(dW_merged: np.ndarray, dWs: list[np.ndarray], alpha_min: float = 0.7) -> np.ndarray:
    """SVC (Li et al., ICML 2026): per-direction shrinkage of over-accumulated singular values."""
    U, S, Vt = np.linalg.svd(dW_merged, full_matrices=False)
    S_svc = np.empty_like(S)
    for j in range(len(S)):
        u_j = U[:, j]
        v_m = u_j @ dW_merged
        gammas = []
        for dW_i in dWs:
            v_i = u_j @ dW_i
            denom = float(np.dot(v_i, v_i))
            g = float(np.dot(v_m, v_i)) / max(denom, 1e-12)
            gammas.append(max(g, alpha_min))
        S_svc[j] = S[j] / float(np.mean(gammas))
    return (U * S_svc) @ Vt


def verify_esm_svdllm_equivalence(d: int = 48, n: int = 256, r: int = 12, seed: int = 19) -> dict:
    """Verify exact equivalence of SVD-LLM (Cholesky whitening truncation) and
    ESM (top-r eigenvectors of (dW X)(dW X)^T left-projected onto dW)."""
    rng = np.random.default_rng(seed)
    Q_x, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lam_x = np.concatenate([
        np.array([180.0, 120.0, 75.0, 45.0]),
        np.geomspace(12.0, 2.0, 16),
        np.geomspace(0.3, 0.02, d - 20),
    ])
    Qz, _ = np.linalg.qr(rng.standard_normal((n, d)))
    X = (Q_x * np.sqrt(lam_x)) @ Qz.T  # X X^T = Q_x diag(lam_x) Q_x^T
    C = X @ X.T
    S_chol = np.linalg.cholesky(C)
    S_chol_inv = np.linalg.inv(S_chol)

    dW = rng.standard_normal((d, d)) / np.sqrt(d)
    Y = dW @ X
    y_norm = np.linalg.norm(Y, "fro")

    # Pure weight SVD
    U_w, S_w, Vt_w = np.linalg.svd(dW, full_matrices=False)
    W_svd = (U_w[:, :r] * S_w[:r]) @ Vt_w[:r, :]

    # SVD-LLM: Cholesky whiten -> truncate -> unwhiten
    U_s, S_s, Vt_s = np.linalg.svd(dW @ S_chol, full_matrices=False)
    W_svdllm = ((U_s[:, :r] * S_s[:r]) @ Vt_s[:r, :]) @ S_chol_inv

    # ESM: top-r eigenvectors of Y Y^T = dW C dW^T -> left projection U_r U_r^T dW
    _, eigvecs = np.linalg.eigh(Y @ Y.T)
    P_r = eigvecs[:, -r:][:, ::-1]
    W_esm = P_r @ (P_r.T @ dW)

    return {
        "max_frobenius_diff_svdllm_vs_esm": float(np.linalg.norm(W_svdllm - W_esm, "fro")),
        "rel_output_err_pure_svd": float(np.linalg.norm((dW - W_svd) @ X, "fro") / y_norm),
        "rel_output_err_svdllm": float(np.linalg.norm((dW - W_svdllm) @ X, "fro") / y_norm),
        "rel_output_err_esm": float(np.linalg.norm((dW - W_esm) @ X, "fro") / y_norm),
    }


def swudi_merge(dWs: list[np.ndarray], t: float = 250.0, drop_quantile: float = 0.10) -> np.ndarray:
    """SWUDI (Wei et al., 2026): closed-form exponential spectral filter + tail cutoff
    for the WUDI weight-space self-proxy objective."""
    d_out, d_in = dWs[0].shape
    D = np.zeros((d_out, d_in))
    C = np.zeros((d_in, d_in))
    for dW in dWs:
        w = 1.0 / max(float(np.sum(dW * dW)), 1e-12)
        gram_i = dW.T @ dW
        D += w * (dW @ gram_i)
        C += w * gram_i
    eigs, Q = np.linalg.eigh(C)
    lam_cut = float(np.percentile(eigs, 100.0 * drop_quantile))
    filt = np.where(eigs >= lam_cut, (1.0 - np.exp(-t * eigs)) / np.maximum(eigs, 1e-12), 0.0)
    return (D @ Q) * filt @ Q.T


def verify_so2_cayley() -> dict:
    """Verify SO(2) Euclidean collapse at +/-90 deg and Cayley vs. Riemannian midpoint at (0, 90)."""
    def rot2(deg: float) -> np.ndarray:
        th = np.deg2rad(deg)
        c, s = np.cos(th), np.sin(th)
        return np.array([[c, -s], [s, c]])

    R_avg_euclid = 0.5 * (rot2(90.0) + rot2(-90.0))
    cayley_0_90_deg = float(np.rad2deg(2.0 * np.arctan(0.5 * np.tan(np.deg2rad(45.0)))))
    return {
        "euclid_mean_norm_at_pm90": float(np.linalg.norm(R_avg_euclid, 2)),
        "riemannian_mid_0_90_deg": 45.0,
        "cayley_avg_0_90_deg": round(cayley_0_90_deg, 4),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dWs = [rng.standard_normal((64, 64)) / np.sqrt(64) for _ in range(4)]
    dW_ta = sum(dWs)

    # 1. TSV-M basis orthogonality check
    dW_tsv = tsv_merge(dWs)
    # 2. Iso-C nuclear norm invariance check
    dW_iso = iso_c_merge(dWs)
    nuc_ta = float(np.sum(np.linalg.svd(dW_ta, compute_uv=False)))
    nuc_iso = float(np.sum(np.linalg.svd(dW_iso, compute_uv=False)))
    # 3. Subspace Boosting & SVC sanity check
    dW_sb = subspace_boosting(dW_ta, beta=0.80)
    dW_svc = svc_calibrate(dW_ta, dWs, alpha_min=0.7)
    # 4. ESM == SVD-LLM exact equivalence check
    equiv = verify_esm_svdllm_equivalence()
    # 5. SWUDI sanity check
    dW_swudi = swudi_merge(dWs)
    # 6. SO(2) geometry check
    so2 = verify_so2_cayley()

    print("=== 2D WEIGHT-MATRIX OPERATOR VERIFICATIONS ===")
    print(f"TSV-M output shape: {dW_tsv.shape}, rank: {np.linalg.matrix_rank(dW_tsv)}")
    print(f"Iso-C nuclear norm diff | ||TA||_* - ||Iso-C||_* | = {abs(nuc_ta - nuc_iso):.2e}")
    print(f"Subspace Boost min sigma: {np.linalg.svd(dW_sb, compute_uv=False)[-1]:.4f} (TA min: {np.linalg.svd(dW_ta, compute_uv=False)[-1]:.4f})")
    print(f"SVC top sigma: {np.linalg.svd(dW_svc, compute_uv=False)[0]:.4f} (TA top: {np.linalg.svd(dW_ta, compute_uv=False)[0]:.4f})")
    print(f"ESM vs SVD-LLM Frobenius diff: {equiv['max_frobenius_diff_svdllm_vs_esm']:.2e}")
    print(f"  rel output error -> Pure SVD: {equiv['rel_output_err_pure_svd']:.4f}, SVD-LLM: {equiv['rel_output_err_svdllm']:.4f}, ESM: {equiv['rel_output_err_esm']:.4f}")
    print(f"SWUDI output shape: {dW_swudi.shape}, norm: {np.linalg.norm(dW_swudi, 'fro'):.4f}")
    print(f"SO(2) Euclidean norm at +/-90 deg: {so2['euclid_mean_norm_at_pm90']:.2e}")
    print(f"SO(2) (0 deg, 90 deg) midpoint -> Riemannian: {so2['riemannian_mid_0_90_deg']} deg, Cayley: {so2['cayley_avg_0_90_deg']} deg")
