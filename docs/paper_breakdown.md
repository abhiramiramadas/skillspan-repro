# Paper → implementation tasks

**Paper:** Zhang, Jensen, Sonniks & Plank. *SkillSpan: Hard and Soft Skill Extraction from English Job Postings.* NAACL 2022. [arXiv:2204.12811](https://arxiv.org/abs/2204.12811)

## What the paper claims

1. A new dataset: 391 job postings, 14.5K sentences, 12.5K expert-annotated spans in two layers, **skill** and **knowledge** components. The layers can overlap.
2. Skill extraction framed as sequence labelling (BIO + CRF), trained either **single-task** (one model per layer) or **multi-task** (one shared encoder with two CRF heads).
3. **Domain-adapted encoders** (JobBERT and JobSpanBERT, further pre-trained on 3.2M job-posting sentences) beat their general-domain versions.
4. **Single-task beats multi-task.**

## Tasks, as built in this repo

| # | Task | File | Status |
|---|---|---|---|
| 1 | Load the released CoNLL data (house + tech; "big" is not public) and check the span counts against Table 2 | `skillspan/data.py` | ✅ counts match Table 2 (test differs by ≤5 spans after de-identification) |
| 2 | Use the authors' metric (GermEval `nereval.perl`, strict span F1: skill = outer level, knowledge = inner level, combined = strict combined) | `skillspan/metrics.py`, `scripts/nereval.perl` | ✅ the Python version matches perl exactly (`tests/test_metrics.py`) |
| 3 | Encoder + CRF tagger. Word vector = mean of its sub-words, dropout 0.2, BIO-constrained CRF per layer | `skillspan/model.py` | ✅ CRF checked by brute force (`tests/test_crf.py`) |
| 4 | Training loop with the MaChAmp v0.2 schedule: AdamW, lr 1e-4, 2-group slanted triangular, discriminative 0.38, gradual unfreezing, grad clip 1, 20 epochs, best epoch on dev | `skillspan/train.py` | ✅ schedule tested (`tests/test_schedule.py`) |
| 5 | STL skill, STL knowledge, MTL (both heads) | `--task skill/knowledge/multi` | ✅ |
| 6 | "Combined STL" = merge the predictions of the STL skill and STL knowledge models, then score jointly | `skillspan/report.py` | ✅ |
| 7 | 5 seeds (3477689, 4213916, 8749520, 6828303, 9364029), mean ± std | `scripts/run_all.sh full` | ✅ scripted (needs a GPU) |
| 8 | Compare with Table 5 per source (dev) | `skillspan/report.py` → `results/RESULTS.md` | ✅ |
| 9 | Extra baseline (not in the paper): a feature-based CRF, to show how much the transformers add | `skillspan/crf_baseline.py` | ✅ run, see `results/` |

## Models

| Paper name | Hugging Face id |
|---|---|
| BERTbase | `bert-base-cased` |
| JobBERT | `jjzha/jobbert-base-cased` |
| SpanBERT | `SpanBERT/spanbert-base-cased` |
| JobSpanBERT | `jjzha/jobspanbert-base-cased` |

To run more models: `MODELS="SpanBERT/spanbert-base-cased jjzha/jobspanbert-base-cased" bash scripts/run_all.sh full`
