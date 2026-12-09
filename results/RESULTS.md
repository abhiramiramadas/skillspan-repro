# Results: SkillSpan reproduction

Span-F1 from the authors' `nereval.perl`; mean ± sample std over seeds. `ours` = this repo, `paper` = Zhang et al. 2022, Table 5.

## Dev set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| bert-base-cased (n=1) | house | ours | 57.42 ± 0.00 | – | 55.88 ± 0.00 | – | 56.86 ± 0.00 | – |
| | house | paper | 56.83 ± 1.29 | 55.89 ± 1.90 | 55.00 ± 1.11 | 54.05 ± 1.00 | 56.17 ± 0.92 | 55.20 ± 1.35 |
| | house | Δ | +0.59 | – | +0.88 | – | +0.69 | – |
| bert-base-cased (n=1) | tech | ours | 59.81 ± 0.00 | – | 65.09 ± 0.00 | – | 63.05 ± 0.00 | – |
| | tech | paper | 59.05 ± 0.71 | 58.34 ± 0.75 | 64.08 ± 1.04 | 63.77 ± 1.18 | 62.10 ± 0.67 | 61.65 ± 0.62 |
| | tech | Δ | +0.76 | – | +1.01 | – | +0.95 | – |
| | avg(H,T) | ours | 58.62 ± 0.00 | – | 60.48 ± 0.00 | – | 59.95 ± 0.00 | – |
| jobbert-base-cased (n=1) | house | ours | 60.45 ± 0.00 | – | 56.76 ± 0.00 | – | 59.10 ± 0.00 | – |
| | house | paper | 59.81 ± 1.17 | 59.97 ± 0.85 | 54.94 ± 1.15 | 54.23 ± 2.60 | 58.02 ± 0.93 | 57.80 ± 1.50 |
| | house | Δ | +0.64 | – | +1.82 | – | +1.08 | – |
| jobbert-base-cased (n=1) | tech | ours | 61.09 ± 0.00 | – | 67.56 ± 0.00 | – | 65.08 ± 0.00 | – |
| | tech | paper | 59.81 ± 0.75 | 59.36 ± 0.90 | 64.57 ± 0.42 | 63.15 ± 0.94 | 62.69 ± 0.40 | 61.67 ± 0.90 |
| | tech | Δ | +1.28 | – | +2.99 | – | +2.39 | – |
| | avg(H,T) | ours | 60.77 ± 0.00 | – | 62.16 ± 0.00 | – | 62.09 ± 0.00 | – |
| feature CRF (ours, not in paper) | house | ours | 27.06 | – | 30.77 | – | 28.41 | – |
| feature CRF (ours, not in paper) | tech | ours | 32.87 | – | 48.82 | – | 42.72 | – |

## Test set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| bert-base-cased (n=1) | house | ours | 52.81 ± 0.00 | – | 54.93 ± 0.00 | – | 53.63 ± 0.00 | – |
| bert-base-cased (n=1) | tech | ours | 50.72 ± 0.00 | – | 71.45 ± 0.00 | – | 64.28 ± 0.00 | – |
| | avg(H,T) | ours | 51.77 ± 0.00 | – | 63.19 ± 0.00 | – | 58.95 ± 0.00 | – |
| | avg(B,H,T)* | paper | 54.34 ± 0.74 | 54.20 ± 0.68 | 62.43 ± 0.41 | 61.66 ± 0.83 | 58.16 ± 0.47 | 57.73 ± 0.66 |
| jobbert-base-cased (n=1) | house | ours | 59.40 ± 0.00 | – | 60.08 ± 0.00 | – | 59.66 ± 0.00 | – |
| jobbert-base-cased (n=1) | tech | ours | 54.71 ± 0.00 | – | 71.91 ± 0.00 | – | 66.21 ± 0.00 | – |
| | avg(H,T) | ours | 57.05 ± 0.00 | – | 66.00 ± 0.00 | – | 62.93 ± 0.00 | – |
| | avg(B,H,T)* | paper | 56.11 ± 0.49 | 55.46 ± 0.75 | 63.88 ± 0.28 | 63.35 ± 0.30 | 59.73 ± 0.38 | 59.18 ± 0.37 |
| feature CRF (ours, not in paper) | house | ours | 22.27 | – | 36.84 | – | 27.66 | – |
| feature CRF (ours, not in paper) | tech | ours | 30.01 | – | 53.52 | – | 45.66 | – |

\* The paper's test numbers average over Big + House + Tech; Big is not public, so they are not directly comparable with our House/Tech average.
