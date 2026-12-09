"""Transformer encoder + one linear-chain CRF per tag layer.

Mirrors the MaChAmp `seq_bio` setup used in the paper:
  * word representation = mean of the word's sub-words, last encoder layer
    (AllenNLP "mismatched" embedder used by MaChAmp v0.2)
  * dropout 0.2 on the encoder output
  * a CRF decoder per task (STL = one head, MTL = two heads, hard parameter sharing)
  * BIO-constrained transitions (no O -> I-X, no B-X/I-X -> I-Y)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel


class CRF(nn.Module):
    def __init__(self, labels: List[str], constrain_bio: bool = True):
        super().__init__()
        n = len(labels)
        self.n = n
        self.trans = nn.Parameter(torch.zeros(n, n))  # trans[i, j]: score i -> j
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        mask = torch.zeros(n, n)
        start_mask = torch.zeros(n)
        if constrain_bio:
            for j, lj in enumerate(labels):
                if lj.startswith("I-"):
                    start_mask[j] = -1e4
                    for i, li in enumerate(labels):
                        if li == "O" or li[2:] != lj[2:]:
                            mask[i, j] = -1e4
        self.register_buffer("tmask", mask)
        self.register_buffer("smask", start_mask)

    def _T(self):
        return self.trans + self.tmask

    def nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """emissions [B,L,n], tags [B,L], mask [B,L] bool (contiguous from position 0)."""
        T = self._T()
        B, L, _ = emissions.shape
        maskf = mask.float()
        # gold path score
        st = self.start + self.smask
        score = st[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, L):
            s = T[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + s * maskf[:, t]
        last = tags.gather(1, (mask.sum(1) - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]
        # partition function
        alpha = st + emissions[:, 0]
        for t in range(1, L):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + T.unsqueeze(0), dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t:t + 1], nxt, alpha)
        logZ = torch.logsumexp(alpha + self.end, dim=1)
        return (logZ - score).sum()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        T = self._T()
        B, L, _ = emissions.shape
        score = self.start + self.smask + emissions[:, 0]
        history = []
        for t in range(1, L):
            cand = score.unsqueeze(2) + T.unsqueeze(0)  # [B, from, to]
            best, idx = cand.max(1)
            nxt = best + emissions[:, t]
            score = torch.where(mask[:, t:t + 1], nxt, score)
            history.append(idx)
        score = score + self.end
        lengths = mask.sum(1).tolist()
        out = []
        for b in range(B):
            n = lengths[b]
            if n == 0:
                out.append([]); continue
            best = int(score[b].argmax())
            path = [best]
            for t in range(n - 1, 0, -1):
                best = int(history[t - 1][b, best])
                path.append(best)
            out.append(path[::-1])
        return out


class Tagger(nn.Module):
    def __init__(self, model_name: str, label_sets: Dict[str, List[str]], dropout: float = 0.2,
                 encoder: Optional[nn.Module] = None):
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.layers = list(label_sets)
        self.proj = nn.ModuleDict({k: nn.Linear(h, len(v)) for k, v in label_sets.items()})
        self.crf = nn.ModuleDict({k: CRF(v) for k, v in label_sets.items()})

    def emissions(self, input_ids, attention_mask, pool):
        """pool: [B, W, L] averaging matrix (row w has 1/n on the n sub-words of word w)."""
        hid = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        words = torch.bmm(pool, hid)  # [B, W, H]
        words = self.dropout(words)
        return {k: self.proj[k](words) for k in self.layers}

    def forward(self, input_ids, attention_mask, pool, word_mask, labels: Dict[str, torch.Tensor]):
        em = self.emissions(input_ids, attention_mask, pool)
        loss = sum(self.crf[k].nll(em[k], labels[k], word_mask) for k in self.layers)
        return loss / input_ids.size(0)

    def predict(self, input_ids, attention_mask, pool, word_mask):
        em = self.emissions(input_ids, attention_mask, pool)
        return {k: self.crf[k].decode(em[k], word_mask) for k in self.layers}
