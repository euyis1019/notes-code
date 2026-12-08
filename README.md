# notes-code

Companion experiments, numerical verifications, and reproducible figure scripts for technical essays on [**notes.ifguo1019.com**](https://notes.ifguo1019.com/).

Each post lives in its own dated subdirectory and shares the common matplotlib house style in [`figkit/style.py`](figkit/style.py) (from [`euyis1019/research-figures`](https://github.com/euyis1019/research-figures)).

## Posts

| Date | Post | Directory | Highlights |
| :--- | :--- | :--- | :--- |
| 2026-12 | [Weight Space 中的矩阵几何：Model Merging 视角](https://notes.ifguo1019.com/posts/weight-matrix-merging/) ([EN](https://notes.ifguo1019.com/en/posts/weight-matrix-merging/)) | [`2026-12-weight-matrix-merging/`](2026-12-weight-matrix-merging/) | Real CLIP ViT-B/32 (8-task) spectral shaping & activation-metric plots; standalone NumPy operator verifications (TSV-M, Iso-C, Subspace Boost, SVC, ESM $\equiv$ SVD-LLM, SWUDI, $SO(2)$ Cayley) |

## Quickstart

```bash
git clone https://github.com/euyis1019/notes-code.git
cd notes-code
pip install -e .
```

Then run any post directory's figure or verification script directly (CPU only, no GPU required for bundled precomputed statistics):

```bash
python3 2026-12-weight-matrix-merging/make_figs.py
python3 2026-12-weight-matrix-merging/toy_operators.py
```

## License

MIT © [Yifu Guo](https://ifguo1019.com/)
