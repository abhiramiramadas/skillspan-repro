"""Checks that the Python span metric agrees with the original nereval.perl, and that
BIO chunking follows conlleval rules. Run: python -m pytest tests -q"""
import random

from skillspan.data import load_split
from skillspan.metrics import bio_spans, nereval, python_scores


def test_bio_spans():
    assert bio_spans(["B-S", "I-S", "O", "B-S"]) == [(0, 1, "S"), (3, 3, "S")]
    assert bio_spans(["I-S", "I-S"]) == [(0, 1, "S")]          # I- without B- starts a chunk
    assert bio_spans(["B-S", "B-S"]) == [(0, 0, "S"), (1, 1, "S")]
    assert bio_spans(["B-S", "I-K"]) == [(0, 0, "S"), (1, 1, "K")]


def _noisy(tags, rng):
    choices = sorted(set(tags) | {"O"})
    return [rng.choice(choices) if rng.random() < 0.15 else t for t in tags]


def test_python_matches_perl():
    rng = random.Random(0)
    for src in ("house", "tech"):
        gold = load_split("dev", src)
        labels = {"skill": ["O", "B-Skill", "I-Skill"], "knowledge": ["O", "B-Knowledge", "I-Knowledge"]}
        pred = {}
        for k in ("skill", "knowledge"):
            pred[k] = [[rng.choice(labels[k]) if rng.random() < 0.1 else t for t in s.tags[k]] for s in gold]
        py, pl = python_scores(gold, pred), nereval(gold, pred)
        for k in ("skill", "knowledge", "combined"):
            assert abs(py[k]["f1"] - pl[k]["f1"]) < 0.01, (src, k, py[k], pl[k])


def test_gold_is_perfect():
    gold = load_split("dev", "house")
    pred = {k: [s.tags[k] for s in gold] for k in ("skill", "knowledge")}
    assert nereval(gold, pred)["combined"]["f1"] == 100.0
