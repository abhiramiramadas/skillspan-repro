"""Span-level evaluation.

Two implementations:
  * `nereval(...)`  – runs the exact GermEval-2014 `nereval.perl` script the SkillSpan
    authors used (scripts/nereval.perl). This is the number to compare with the paper.
  * `python_scores(...)` – a pure-Python re-implementation of the same strict metrics,
    used for model selection during training and cross-checked against the perl script
    in tests/test_metrics.py.

Metric mapping (as in the original repo):
  Skill     = "3.1 Per-Level Evaluation (outer chunks)"   (column 1)
  Knowledge = "3.2 Per-Level Global Evaluation (inner chunks)" (column 2)
  Combined  = "1. Strict, Combined Evaluation (official)"  (both layers pooled)
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

from .data import Sentence

NEREVAL = Path(__file__).resolve().parent.parent / "scripts" / "nereval.perl"
Span = Tuple[int, int, int, str]  # (sentence idx, start, end, type)


def bio_spans(tags: Sequence[str]) -> List[Tuple[int, int, str]]:
    """conlleval-style chunking: an I- tag that does not continue a chunk of the
    same type starts a new chunk."""
    spans, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        prefix, _, ty = t.partition("-")
        if start is not None and not (prefix == "I" and ty == typ):
            spans.append((start, i - 1, typ))
            start, typ = None, None
        if prefix == "B" or (prefix == "I" and start is None):
            start, typ = i, ty
    return spans


def _prf(gold: Set, pred: Set, never_correct: Set = frozenset()) -> Dict[str, float]:
    tp = len((gold & pred) - never_correct)
    p = 100.0 * tp / len(pred) if pred else 0.0
    r = 100.0 * tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def collect(tag_lists: List[List[str]]) -> Set[Span]:
    return {(si, s, e, t) for si, tags in enumerate(tag_lists) for s, e, t in bio_spans(tags)}


def python_scores(gold: List[Sentence], pred: Dict[str, List[List[str]]],
                  perl_eof_quirk: bool = True) -> Dict[str, Dict[str, float]]:
    """pred: layer -> list of tag sequences (one per sentence). Missing layers are
    treated as all-O.

    perl_eof_quirk: reproduce two quirks of nereval.perl so both implementations agree
    exactly: (1) it skips blank lines, so tags are one continuous stream and a sentence
    starting with I-X continues a chunk left open by the previous sentence; (2) a chunk
    ending on the very last token of the file is never credited as correct. Both are
    negligible for CRF output (which never starts a sentence with I-)."""
    out, g_all, p_all, nc_all = {}, set(), set(), set()
    n_tok = sum(len(s.tokens) for s in gold)
    for layer in ("skill", "knowledge"):
        gl = [s.tags[layer] for s in gold]
        pl = pred[layer] if pred.get(layer) is not None else [["O"] * len(s.tokens) for s in gold]
        if perl_eof_quirk:  # perl reads the file as one tag stream (blank lines skipped)
            gl, pl = [[t for x in gl for t in x]], [[t for x in pl for t in x]]
        g, p = collect(gl), collect(pl)
        nc = {x for x in g if perl_eof_quirk and x[2] == n_tok - 1}
        g_all |= {(layer,) + x for x in g}
        p_all |= {(layer,) + x for x in p}
        nc_all |= {(layer,) + x for x in nc}
        out[layer] = _prf(g, p, nc)
    out["combined"] = _prf(g_all, p_all, nc_all)
    return out


_SECTION = {
    "1. Strict, Combined Evaluation (official)": "combined",
    "3.1 Per-Level Evaluation (outer chunks)": "skill",
    "3.2 Per-Level Global Evaluation (inner chunks)": "knowledge",
}


def nereval(gold: List[Sentence], pred: Dict[str, List[List[str]]]) -> Dict[str, Dict[str, float]]:
    """Score with the original perl script. Layers absent from `pred` are all-O."""
    blank = [["O"] * len(s.tokens) for s in gold]
    sk = pred["skill"] if pred.get("skill") is not None else blank
    kn = pred["knowledge"] if pred.get("knowledge") is not None else blank
    with tempfile.NamedTemporaryFile("w", suffix=".conll", delete=False, encoding="utf-8") as f:
        for s, ps, pk in zip(gold, sk, kn):
            for tok, gs, gk, a, b in zip(s.tokens, s.tags["skill"], s.tags["knowledge"], ps, pk):
                f.write(f"1\t{tok}\t{gs}\t{gk}\t{a}\t{b}\n")
            f.write("\n")
        tmp = f.name
    try:
        with open(tmp, encoding="utf-8") as fh:
            txt = subprocess.run(["perl", str(NEREVAL)], stdin=fh, capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(tmp)
    out: Dict[str, Dict[str, float]] = {}
    for header, key in _SECTION.items():
        block = txt.split(header, 1)[1]
        p = float(re.search(r"Precision:\s*([\d.]+)%", block).group(1))
        r = float(re.search(r"Recall:\s*([\d.]+)%", block).group(1))
        f1 = float(re.search(r"FB1:\s*([\d.]+)", block).group(1))
        out[key] = {"precision": p, "recall": r, "f1": f1}
    return out
