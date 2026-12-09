"""Load SkillSpan CoNLL files.

Each line is `token \t skill_tag \t knowledge_tag`; blank lines separate sentences.
The two tag layers are independent BIO sequences and spans may overlap across layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SOURCES = ("house", "tech")  # the "big" subset is not publicly released
LAYERS = ("skill", "knowledge")


@dataclass
class Sentence:
    tokens: List[str]
    tags: Dict[str, List[str]] = field(default_factory=dict)  # layer -> BIO tags
    source: str = ""


def read_conll(path: str | Path, source: str = "") -> List[Sentence]:
    sents: List[Sentence] = []
    toks, sk, kn = [], [], []

    def flush():
        if toks:
            sents.append(Sentence(list(toks), {"skill": list(sk), "knowledge": list(kn)}, source))
            toks.clear(); sk.clear(); kn.clear()

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                flush()
                continue
            cols = line.split("\t")
            toks.append(cols[0])
            sk.append(cols[1])
            kn.append(cols[2])
    flush()
    return sents


def load_split(split: str, source: str, data_dir: str | Path = DATA_DIR) -> List[Sentence]:
    return read_conll(Path(data_dir) / f"skillspan_{source}_{split}.conll", source)


def load_all(split: str, data_dir: str | Path = DATA_DIR) -> List[Sentence]:
    out: List[Sentence] = []
    for s in SOURCES:
        out.extend(load_split(split, s, data_dir))
    return out


def label_set(layer: str) -> List[str]:
    name = "Skill" if layer == "skill" else "Knowledge"
    return ["O", f"B-{name}", f"I-{name}"]
