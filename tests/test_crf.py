"""Brute-force checks of the CRF: log-partition and Viterbi against enumeration."""
import itertools

import torch

from skillspan.model import CRF

LABELS = ["O", "B-Skill", "I-Skill"]


def _score(crf, em, path):
    T = crf._T()
    s = crf.start[path[0]] + crf.smask[path[0]] + em[0, path[0]]
    for a, b, t in zip(path, path[1:], range(1, len(path))):
        s = s + T[a, b] + em[t, b]
    return s + crf.end[path[-1]]


def _setup(seed=0):
    torch.manual_seed(seed)
    crf = CRF(LABELS)
    with torch.no_grad():
        crf.trans.normal_(); crf.start.normal_(); crf.end.normal_()
    em = torch.randn(2, 5, 3)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    return crf, em, mask


def test_partition_and_nll():
    crf, em, mask = _setup()
    tags = torch.tensor([[1, 2, 0, 1, 2], [0, 1, 2, 0, 0]])
    total = 0.0
    for b in range(2):
        n = int(mask[b].sum())
        scores = torch.stack([_score(crf, em[b], p) for p in itertools.product(range(3), repeat=n)])
        logZ = torch.logsumexp(scores, 0)
        total += logZ - _score(crf, em[b], tags[b, :n].tolist())
    assert torch.allclose(crf.nll(em, tags, mask), total, atol=1e-4)


def test_viterbi():
    crf, em, mask = _setup(1)
    out = crf.decode(em, mask)
    for b in range(2):
        n = int(mask[b].sum())
        best = max(itertools.product(range(3), repeat=n), key=lambda p: float(_score(crf, em[b], p)))
        assert out[b] == list(best)
        assert LABELS[out[b][0]] != "I-Skill"  # BIO constraint
