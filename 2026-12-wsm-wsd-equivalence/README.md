# WSM vs. WSD Equivalence (`2026-12-wsm-wsd-equivalence`)

Reproducible toy models, raw OLMoE-1B-7B audit data, and `research-figures` plotting scripts for:

> **WSM 与 WSD 到底等不等价？从降噪玩具模型到五层实证拆解**

## Contents

- `toy_wsm.py`: River-Valley discrete OU early-vs-late $A - J$ trade-off simulation and 3-step $L(x) = \tfrac{1}{2}x^2$ trajectory divergence ($M = 7/24$ vs. $D = 5/18$).
- `data/`: Verified raw OLMoE-1B-7B five-LR bifurcation audit logs (`olmoe_endpoints.csv`, `olmoe_levels.csv`, `olmoe_grams.json`, `olmoe_entropy.csv`, `olmoe_mmlu.csv`).
- `make_figs.py`: Generates all three blog figures in `figs/` using shared `figkit/style.py` (warm paper theme, transparent outer margins for blog embedding).

## Usage

```bash
python3 make_figs.py warm
```
