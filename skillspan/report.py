"""Aggregate runs into the paper's Table 5 layout and compare with the reported numbers.

  python -m skillspan.report --runs runs --out results

Combined-STL is built the way the paper describes: predictions of the single-task
skill model and the single-task knowledge model (same seed) are merged and scored
jointly with nereval.perl ("strict, combined").
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import SOURCES, read_conll
from .metrics import nereval
from .paper_numbers import COLS, DEV, TEST_AVG_WITH_BIG

DATA = Path(__file__).resolve().parent.parent / "data"


def load_pred(path: Path):
    sents = read_conll(path)
    return {"skill": [s.tags["skill"] for s in sents], "knowledge": [s.tags["knowledge"] for s in sents]}


def score_runs(runs: Path):
    """-> scores[model][split][source][col] = list over seeds"""
    found = defaultdict(lambda: defaultdict(dict))  # model -> seed -> task -> dir
    for d in sorted(runs.iterdir()):
        if not (d / "results.json").exists():
            continue
        model, task, seed = d.name.rsplit(".", 2)
        found[model][seed][task] = d
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for model, seeds in found.items():
        for seed, tasks in seeds.items():
            for split in ("dev", "test"):
                for src in SOURCES:
                    gold = read_conll(DATA / f"skillspan_{src}_{split}.conll", src)
                    f = f"{split}.{src}.conll"
                    row = {}
                    if "skill" in tasks and "knowledge" in tasks:
                        pred = {"skill": load_pred(tasks["skill"] / f)["skill"],
                                "knowledge": load_pred(tasks["knowledge"] / f)["knowledge"]}
                        sc = nereval(gold, pred)
                        row.update(skill_stl=sc["skill"]["f1"], knowledge_stl=sc["knowledge"]["f1"],
                                   combined_stl=sc["combined"]["f1"])
                    else:
                        for t in ("skill", "knowledge"):
                            if t in tasks:
                                row[f"{t}_stl"] = nereval(gold, {t: load_pred(tasks[t] / f)[t]})[t]["f1"]
                    if "multi" in tasks:
                        sc = nereval(gold, load_pred(tasks["multi"] / f))
                        row.update(skill_mtl=sc["skill"]["f1"], knowledge_mtl=sc["knowledge"]["f1"],
                                   combined_mtl=sc["combined"]["f1"])
                    for c, v in row.items():
                        scores[model][split][src][c].append(v)
    return scores, found


def ms(vals):
    if not vals:
        return None
    a = np.array(vals)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def fmt(x):
    if x is None:
        return "–"
    m, s = x
    return f"{m:.2f} ± {s:.2f}"


def crf_row(path: Path):
    if not path.exists():
        return None
    r = json.load(open(path))["scores"]
    return {k: {c: r[k][c.split("_")[0]]["f1"] for c in ("skill_stl", "knowledge_stl", "combined_stl")} for k in r}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scores, found = score_runs(Path(a.runs))
    crf = crf_row(out / "crf" / "results.json")

    lines = ["# Results: SkillSpan reproduction", "",
             "Span-F1 from the authors' `nereval.perl`; mean ± sample std over seeds. "
             "`ours` = this repo, `paper` = Zhang et al. 2022, Table 5.", ""]
    summary = {}
    hdr = "| Model | Source | | " + " | ".join(COLS) + " |"
    sep = "|" + "---|" * (len(COLS) + 3)
    for split in ("dev", "test"):
        lines += [f"## {split.capitalize()} set", "", hdr, sep]
        for model in sorted(scores):
            n_seeds = len(found[model])
            for src in SOURCES:
                cur = {c: ms(scores[model][split][src][c]) for c in COLS}
                summary.setdefault(model, {}).setdefault(split, {})[src] = cur
                lines.append(f"| {model} (n={n_seeds}) | {src} | ours | " + " | ".join(fmt(cur[c]) for c in COLS) + " |")
                if split == "dev" and model in DEV:
                    lines.append(f"| | {src} | paper | " + " | ".join(fmt(DEV[model][src][c]) for c in COLS) + " |")
                    delta = [f"{cur[c][0] - DEV[model][src][c][0]:+.2f}" if cur[c] else "–" for c in COLS]
                    lines.append(f"| | {src} | Δ | " + " | ".join(delta) + " |")
            # house/tech average (per seed, then mean ± std)
            avg = {}
            for c in COLS:
                h, t = scores[model][split]["house"][c], scores[model][split]["tech"][c]
                avg[c] = ms([(x + y) / 2 for x, y in zip(h, t)]) if h and t else None
            summary[model][split]["avg_house_tech"] = avg
            lines.append(f"| | avg(H,T) | ours | " + " | ".join(fmt(avg[c]) for c in COLS) + " |")
            if split == "test" and model in TEST_AVG_WITH_BIG:
                lines.append(f"| | avg(B,H,T)* | paper | " + " | ".join(fmt(TEST_AVG_WITH_BIG[model][c]) for c in COLS) + " |")
        if crf:
            for src in SOURCES:
                r = crf[f"{split}.{src}"]
                lines.append(f"| feature CRF (ours, not in paper) | {src} | ours | " +
                             " | ".join(f"{r[c]:.2f}" if c in r else "–" for c in COLS) + " |")
        lines.append("")
    lines += ["\\* The paper's test numbers average over Big + House + Tech; Big is not public, "
              "so they are not directly comparable with our House/Tech average.", ""]
    (out / "RESULTS.md").write_text("\n".join(lines))
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
