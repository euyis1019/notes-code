# Scale Invariance, Weight Norm, and Effective Learning Rate (ELR)

Companion simulation and figure-generation code for the three-part blog series:

- **Part I**: `https://notes.ifguo1019.com/posts/scale-invariance-to-elr-1/`
- **Part II**: `https://notes.ifguo1019.com/posts/scale-invariance-to-elr-2/`
- **Part III**: `https://notes.ifguo1019.com/posts/scale-invariance-to-elr-3/`

## Contents

- `toy_dynamics.py` — Discrete spherical norm / effective angular step (`ELR`) dynamics under a shared WSD schedule (No WD, Constant WD, Scaled WD, Hyperball), plus a strictly scale-invariant Adam toy test under synchronous sinusoidal modulation $s_m(t) = 1 + 0.5\sin(2\pi m t / N)$ showing optimizer state memory breakdown vs. memoryless normalized GD.
- `make_figs.py` — Reproduces all three warm-paper figures using the shared `figkit/style.py`.
- `figs/` — Rendered `.png` (transparent outer margin) and `.pdf` figures.

## Reproduce

```bash
python3 make_figs.py warm
```
