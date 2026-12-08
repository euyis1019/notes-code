# Weight Space 中的矩阵几何：Model Merging 视角

Companion code and precomputed CLIP ViT-B/32 statistics for:

- **中文原文**：[Weight Space 中的矩阵几何：Model Merging 视角](https://notes.ifguo1019.com/posts/weight-matrix-merging/)
- **English Version**：[Matrix Geometry in Weight Space: A Model Merging Perspective](https://notes.ifguo1019.com/en/posts/weight-matrix-merging/)

## Contents

| File | Description |
| :--- | :--- |
| [`data/real_clip_b32_data.json`](data/real_clip_b32_data.json) | Precomputed real CLIP ViT-B/32 (8 tasks: Cars, DTD, EuroSAT, GTSRB, MNIST, RESISC45, SVHN, SUN397) measurements: 12-block median `mlp.c_fc` singular spectra (rank 768) under TA / Iso-C / Subspace Boosting / SVC; 74-layer weight vs. input-activation tail-90% energy shares; and normalized WUDI proxy Gram eigenvalues. |
| [`make_figs.py`](make_figs.py) | Reproduces both original figures from the post using `figkit/style.py` (CPU-only, ~2s). |
| [`toy_operators.py`](toy_operators.py) | Self-contained NumPy implementations and numerical checks of TSV-M, Iso-C (nuclear-norm invariance), Subspace Boosting, SVC, the exact **ESM $\equiv$ SVD-LLM** identity ($W' = U_r \Sigma_r V_r^\top S^{-1} = U_r U_r^\top W$), SWUDI spectral filtering, and $SO(2)$ Cayley vs. Riemannian averaging. |

## Reproduce

From the repository root (after `pip install -e .`):

```bash
python3 2026-12-weight-matrix-merging/make_figs.py
python3 2026-12-weight-matrix-merging/toy_operators.py
```

## Figures

### 1. Post-hoc Singular Spectrum Shaping on Real CLIP ViT-B/32

![Three singular spectrum shaping methods on real CLIP ViT-B/32 weights](figs/fig2_knife2_spectrum.png)

*12-block median `mlp.c_fc` spectrum (rank 768) across 8 fine-tuned CLIP ViT-B/32 experts: Iso-C flattens the entire spectrum preserving nuclear norm; Subspace Boosting ($\beta=0.80$) keeps the head and lifts the tail to a floor; SVC ($\alpha_{\min}=0.7$) shrinks the over-accumulated head ($4.5\times$ at $k=1$) while leaving the tail largely intact.*

### 2. Weight vs. Input-Activation Metric & SWUDI Spectral Filtering

![Weight vs input-activation metric on real CLIP ViT-B/32 and SWUDI spectral filtering](figs/fig3_knife3_activation_swudi.png)

*(a) Across all 74 linear layers of CLIP ViT-B/32, the trailing 90% singular directions account for a median 34.5% of Frobenius weight energy, dropping $5.1\times$ to 6.7% under the input-activation metric $A = \mathbb{E}[xx^\top]$ (74/74 layers below $y=x$). (b) Over the real eigenvalue range of the normalized WUDI proxy Gram matrix $C$ ($\kappa \approx 1.9\times 10^3$), exact pseudoinverse $1/\lambda$ explodes in the noisy tail while gradient flow and SWUDI filter and truncate it.*
