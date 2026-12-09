# Results: SkillSpan reproduction

Span-F1 from the authors' `nereval.perl`; mean ± sample std over seeds. `ours` = this repo, `paper` = Zhang et al. 2022, Table 5.

## Dev set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| feature CRF (ours, not in paper) | house | ours | 27.06 | – | 30.77 | – | 28.41 | – |
| feature CRF (ours, not in paper) | tech | ours | 32.87 | – | 48.82 | – | 42.72 | – |

## Test set

| Model | Source | | skill_stl | skill_mtl | knowledge_stl | knowledge_mtl | combined_stl | combined_mtl |
|---|---|---|---|---|---|---|---|---|
| feature CRF (ours, not in paper) | house | ours | 22.27 | – | 36.84 | – | 27.66 | – |
| feature CRF (ours, not in paper) | tech | ours | 30.01 | – | 53.52 | – | 45.66 | – |

\* The paper's test numbers average over Big + House + Tech; Big is not public, so they are not directly comparable with our House/Tech average.
