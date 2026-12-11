# Results: SkillSpan reproduction

Span-F1 from the authors' `nereval.perl`; mean ± sample std over seeds. `ours` = this repo, `paper` = Zhang et al. 2022, Table 5.

## Dev set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| bert-base-cased (n=5) | house | ours | 56.31 ± 1.15 | – | 54.58 ± 1.85 | – | 55.68 ± 0.78 | – |
| | house | paper | 56.83 ± 1.29 | 55.89 ± 1.90 | 55.00 ± 1.11 | 54.05 ± 1.00 | 56.17 ± 0.92 | 55.20 ± 1.35 |
| | house | Δ | -0.52 | – | -0.42 | – | -0.49 | – |
| bert-base-cased (n=5) | tech | ours | 59.51 ± 0.73 | – | 65.11 ± 0.54 | – | 62.93 ± 0.53 | – |
| | tech | paper | 59.05 ± 0.71 | 58.34 ± 0.75 | 64.08 ± 1.04 | 63.77 ± 1.18 | 62.10 ± 0.67 | 61.65 ± 0.62 |
| | tech | Δ | +0.46 | – | +1.03 | – | +0.83 | – |
| | avg(H,T) | ours | 57.91 ± 0.44 | – | 59.85 ± 0.90 | – | 59.31 ± 0.41 | – |
| jobbert-base-cased (n=5) | house | ours | 60.93 ± 1.02 | – | 56.55 ± 0.75 | – | 59.34 ± 0.77 | – |
| | house | paper | 59.81 ± 1.17 | 59.97 ± 0.85 | 54.94 ± 1.15 | 54.23 ± 2.60 | 58.02 ± 0.93 | 57.80 ± 1.50 |
| | house | Δ | +1.12 | – | +1.61 | – | +1.32 | – |
| jobbert-base-cased (n=5) | tech | ours | 61.44 ± 0.90 | – | 67.70 ± 0.17 | – | 65.30 ± 0.32 | – |
| | tech | paper | 59.81 ± 0.75 | 59.36 ± 0.90 | 64.57 ± 0.42 | 63.15 ± 0.94 | 62.69 ± 0.40 | 61.67 ± 0.90 |
| | tech | Δ | +1.63 | – | +3.13 | – | +2.61 | – |
| | avg(H,T) | ours | 61.18 ± 0.90 | – | 62.12 ± 0.44 | – | 62.32 ± 0.50 | – |
| feature CRF (ours, not in paper) | house | ours | 27.06 | – | 30.77 | – | 28.41 | – |
| feature CRF (ours, not in paper) | tech | ours | 32.87 | – | 48.82 | – | 42.72 | – |

## Test set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| bert-base-cased (n=5) | house | ours | 52.39 ± 0.75 | – | 55.93 ± 0.76 | – | 53.77 ± 0.27 | – |
| bert-base-cased (n=5) | tech | ours | 51.37 ± 1.07 | – | 70.48 ± 0.81 | – | 63.99 ± 0.43 | – |
| | avg(H,T) | ours | 51.88 ± 0.31 | – | 63.21 ± 0.44 | – | 58.88 ± 0.23 | – |
| | avg(B,H,T)* | paper | 54.34 ± 0.74 | 54.20 ± 0.68 | 62.43 ± 0.41 | 61.66 ± 0.83 | 58.16 ± 0.47 | 57.73 ± 0.66 |
| jobbert-base-cased (n=5) | house | ours | 55.74 ± 2.53 | – | 59.80 ± 1.49 | – | 57.32 ± 1.51 | – |
| jobbert-base-cased (n=5) | tech | ours | 54.00 ± 0.89 | – | 72.62 ± 0.69 | – | 66.38 ± 0.61 | – |
| | avg(H,T) | ours | 54.87 ± 1.63 | – | 66.21 ± 0.84 | – | 61.85 ± 0.87 | – |
| | avg(B,H,T)* | paper | 56.11 ± 0.49 | 55.46 ± 0.75 | 63.88 ± 0.28 | 63.35 ± 0.30 | 59.73 ± 0.38 | 59.18 ± 0.37 |
| feature CRF (ours, not in paper) | house | ours | 22.27 | – | 36.84 | – | 27.66 | – |
| feature CRF (ours, not in paper) | tech | ours | 30.01 | – | 53.52 | – | 45.66 | – |

\* The paper's test numbers average over Big + House + Tech; Big is not public, so they are not directly comparable with our House/Tech average.
