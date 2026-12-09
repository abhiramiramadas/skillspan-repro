"""Classical feature-based CRF baseline (no neural network, runs on CPU in ~1 min).

Not part of the original paper: added as a pre-transformer reference point so the
gain from BERT / JobBERT is visible. Scored with the same nereval.perl.

  python -m skillspan.crf_baseline --out results/crf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sklearn_crfsuite

from .data import SOURCES, load_all, load_split
from .metrics import nereval


def word_feats(toks, i):
    w = toks[i]
    f = {
        "bias": 1.0, "w.lower": w.lower(), "w[-3:]": w[-3:], "w[-2:]": w[-2:], "w[:3]": w[:3],
        "w.isupper": w.isupper(), "w.istitle": w.istitle(), "w.isdigit": w.isdigit(),
        "w.hasdigit": any(c.isdigit() for c in w), "w.len": min(len(w), 12),
        "w.punct": not any(c.isalnum() for c in w),
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        if 0 <= j < len(toks):
            f[f"{d}:w.lower"] = toks[j].lower()
            f[f"{d}:w.istitle"] = toks[j].istitle()
            f[f"{d}:w[-3:]"] = toks[j][-3:]
        else:
            f[f"{d}:pad"] = True
    if 0 < i < len(toks) - 1:
        f["bigram-1"] = toks[i - 1].lower() + "|" + w.lower()
        f["bigram+1"] = w.lower() + "|" + toks[i + 1].lower()
    return f


def featurise(sents):
    return [[word_feats(s.tokens, i) for i in range(len(s.tokens))] for s in sents]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", type=float, default=0.1)
    ap.add_argument("--c2", type=float, default=0.1)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--out", default="results/crf")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    train = load_all("train")
    Xtr = featurise(train)
    models = {}
    for layer in ("skill", "knowledge"):
        m = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=a.c1, c2=a.c2, max_iterations=a.iters,
                                 all_possible_transitions=True)
        m.fit(Xtr, [s.tags[layer] for s in train])
        models[layer] = m

    res = {}
    for split in ("dev", "test"):
        for src in SOURCES:
            sents = load_split(split, src)
            X = featurise(sents)
            pred = {k: [list(t) for t in m.predict(X)] for k, m in models.items()}
            res[f"{split}.{src}"] = nereval(sents, pred)
    json.dump({"scores": res, "args": vars(a)}, open(out / "results.json", "w"), indent=2)
    for k, v in res.items():
        print(k, {m: round(x["f1"], 2) for m, x in v.items()})


if __name__ == "__main__":
    main()
