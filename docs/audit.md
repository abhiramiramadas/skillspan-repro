# Audit: this implementation vs. the paper and original code

I checked against three sources: the paper (Table 4 hyper-parameters, Table 5 results), the authors' repo (`kris927b/SkillSpan`: configs and evaluation scripts), and the MaChAmp v0.2 / v0.4.2 source they trained with.

## Matches

- **Data:** the same CoNLL files. Span counts match Table 2 for train and dev. Test is within 5 spans per source, because the public release is de-identified.
- **Metric:** the authors' own `nereval.perl` is used for every reported number. The Python re-implementation is used only for picking the best epoch, and it matches the perl script exactly, including two quirks of that script (see below).
- **Hyper-parameters (Table 4):** AdamW β=(0.9, 0.99), lr 1e-4, weight decay 0.01, dropout 0.2, batch 32, 20 epochs, slanted triangular (cut_frac 0.2, ratio 32), decay factor 0.38, the 5 seeds.
- **Learning-rate schedule:** ported from MaChAmp's AllenNLP `SlantedTriangular`. MaChAmp uses **two** parameter groups (the whole transformer, and the decoder heads). So "discriminative fine-tuning" means transformer lr = 0.38 × head lr, and "gradual unfreezing" means epoch 1 trains only the heads. *(My first draft used per-layer groups as in ULMFiT. That would have left the lower BERT layers almost frozen at lr ≈ 1e-10. Reading the MaChAmp source caught it.)*
- **Word representation:** mean of sub-word vectors, as in MaChAmp v0.2's mismatched embedder.
- **Gradient clipping** at 1.0 (MaChAmp v0.2 `grad_norm`).
- **Model selection:** the best epoch on dev (MaChAmp keeps the top-1 checkpoint).

## Known differences

| Difference | Why | Expected impact |
|---|---|---|
| Trained and evaluated on house + tech only | The "big" subset is not public | Per-source dev rows are directly comparable. The paper's test numbers average in "big", so for test only the per-source pattern can be compared. |
| Long sentences (>128 sub-words) are split into word windows | AllenNLP folds them into 128-piece segments, which is a similar idea | Very few windows start in the middle of a span (23 of 4,960 with the smoke-test tokenizer; the exact count depends on the tokenizer). Those get their first tag relabelled I→B so they are valid targets for the constrained CRF. |
| PyTorch AdamW (with bias correction) | MaChAmp used HF AdamW with `correct_bias=false` | Small, only in the first few hundred steps |
| Batches are length-bucketed by count (32) | MaChAmp also caps batches at 1,024 tokens | Small |
| Dataset embeddings off | MaChAmp's default is 0 dims | None |
| Our own CRF (constrained BIO) instead of AllenNLP's | No AllenNLP dependency | Checked against brute-force enumeration |

## Quirks of `nereval.perl` (kept so our numbers stay comparable)

1. Blank lines are skipped, so a sentence that starts with `I-X` continues a chunk left open by the previous sentence.
2. A chunk that ends on the last token of the file is never counted as correct.

Neither matters for CRF output, because the constrained CRF never starts a sentence with `I-`. They are reproduced so the metric matches the original exactly.

## Bugs found during reproduction

1. **CRF loss blow-up.** Windows cut from long sentences can start with `I-X`. That is impossible under the BIO constraint, so it added a −1e4 penalty and made the loss larger than random guessing. Fixed with `repair_bio()` for training targets.
2. **Per-layer discriminative LR** (see above). Fixed to the 2-group MaChAmp setup.
