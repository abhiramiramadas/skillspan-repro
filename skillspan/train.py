"""Fine-tune a transformer + CRF tagger on SkillSpan (house + tech).

Example:
  python -m skillspan.train --model bert-base-cased --task skill --seed 3477689
  python -m skillspan.train --model jjzha/jobbert-base-cased --task multi --seed 3477689

Defaults follow Table 4 of the paper and the MaChAmp v0.2 trainer it used:
AdamW (0.9, 0.99), lr 1e-4, weight decay 0.01, dropout 0.2, batch 32, 20 epochs,
gradient clipping 1.0, slanted triangular LR (cut_frac 0.2, ratio 32) over TWO
parameter groups (transformer, decoder heads) with discriminative fine-tuning
(transformer lr x 0.38) and gradual unfreezing (epoch 1 trains only the heads);
best epoch picked on dev span-F1.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer

from .data import LAYERS, SOURCES, Sentence, label_set, load_all, load_split
from .metrics import nereval, python_scores
from .model import Tagger

TASKS = {"skill": ["skill"], "knowledge": ["knowledge"], "multi": ["skill", "knowledge"]}


# ----------------------------------------------------------------------------- data

def make_chunks(sents: List[Sentence], tok, max_len: int):
    """Tokenise; split sentences whose sub-words exceed max_len into word windows.
    Returns list of (sent_idx, word_start, input_ids, word_piece_spans[(start, end)])."""
    budget = max_len - 2
    chunks = []
    for si, s in enumerate(sents):
        pieces = [tok(w, add_special_tokens=False)["input_ids"] or [tok.unk_token_id] for w in s.tokens]
        start = 0
        while start < len(pieces):
            ids, wspans, end = [tok.cls_token_id], [], start
            while end < len(pieces) and len(ids) - 1 + len(pieces[end]) <= budget:
                wspans.append((len(ids), len(ids) + len(pieces[end]))); ids.extend(pieces[end]); end += 1
            if end == start:  # single word longer than budget: truncate it
                wspans.append((len(ids), len(ids) + budget)); ids.extend(pieces[end][:budget]); end += 1
            ids.append(tok.sep_token_id)
            chunks.append((si, start, ids, wspans))
            start = end
    return chunks


def repair_bio(tags: List[str]) -> List[str]:
    """Training targets must be valid under the BIO-constrained CRF. A window that
    starts inside a span (long sentence split) begins with I-X: relabel it B-X."""
    out, prev = [], "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            t = "B-" + t[2:]
        out.append(t)
        prev = t
    return out


def collate(chunks, sents, layers, label_maps, pad_id, device):
    B = len(chunks)
    L = max(len(c[2]) for c in chunks)
    W = max(len(c[3]) for c in chunks)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    pool = torch.zeros((B, W, L))
    wmask = torch.zeros((B, W), dtype=torch.bool)
    labels = {k: torch.zeros((B, W), dtype=torch.long) for k in layers}
    for b, (si, ws, toks, wspans) in enumerate(chunks):
        ids[b, :len(toks)] = torch.tensor(toks)
        att[b, :len(toks)] = 1
        for w, (a, e) in enumerate(wspans):
            pool[b, w, a:e] = 1.0 / (e - a)
        wmask[b, :len(wspans)] = True
        for k in layers:
            tags = repair_bio(sents[si].tags[k][ws:ws + len(wspans)])
            labels[k][b, :len(tags)] = torch.tensor([label_maps[k][t] for t in tags])
    mv = lambda x: x.to(device)
    return mv(ids), mv(att), mv(pool), mv(wmask), {k: mv(v) for k, v in labels.items()}


def batches(chunks, bs, shuffle, rng):
    order = list(range(len(chunks)))
    if shuffle:
        # MaChAmp-style: sort by length into buckets, shuffle bucket order
        order.sort(key=lambda i: len(chunks[i][2]))
        groups = [order[i:i + bs] for i in range(0, len(order), bs)]
        rng.shuffle(groups)
        return groups
    return [order[i:i + bs] for i in range(0, len(order), bs)]


# ------------------------------------------------------------------------ optimiser

def param_groups(model: Tagger):
    """MaChAmp: group 0 = the whole transformer, group 1 = decoder heads (top)."""
    enc = [p for p in model.encoder.parameters()]
    seen = {id(p) for p in enc}
    heads = [p for p in model.parameters() if id(p) not in seen]
    return [enc, heads]


class SlantedTriangular:
    """Port of AllenNLP's SlantedTriangular as used by MaChAmp (ULMFiT schedule).

    With gradual unfreezing and G groups, epoch e trains the top (e+1) groups; while
    some groups are still frozen the triangle restarts every epoch, afterwards one
    triangle spans all remaining steps. With MaChAmp's 2 groups this means: epoch 1
    trains only the heads (own short triangle), epochs 2-20 train everything."""

    def __init__(self, opt, n_groups, epochs, steps_per_epoch, cut_frac=0.2, ratio=32,
                 gradual_unfreezing=True):
        self.opt, self.n, self.E, self.S = opt, n_groups, epochs, steps_per_epoch
        self.cut_frac, self.ratio, self.gu = cut_frac, ratio, gradual_unfreezing
        self.base = [g["lr"] for g in opt.param_groups]
        self.unfreeze_epochs = n_groups - 1 if gradual_unfreezing else 0

    def trainable_groups(self, epoch):
        return self.n if not self.gu else min(self.n, epoch + 1)

    def set(self, epoch, step_in_epoch):
        if self.gu and epoch < self.unfreeze_epochs:
            num, step = self.S, step_in_epoch
        else:
            frozen = self.unfreeze_epochs * self.S
            num = max(1, self.E * self.S - frozen)
            step = epoch * self.S + step_in_epoch - frozen
        cut = max(1, int(num * self.cut_frac))
        p = step / cut if step < cut else 1 - (step - cut) / max(1, num - cut)
        for g, lr in zip(self.opt.param_groups, self.base):
            g["lr"] = lr * (1 + p * (self.ratio - 1)) / self.ratio


# --------------------------------------------------------------------------- loops

@torch.no_grad()
def predict(model, sents, tok, args, label_maps, device) -> Dict[str, List[List[str]]]:
    model.eval()
    chunks = make_chunks(sents, tok, args.max_len)
    inv = {k: {i: t for t, i in m.items()} for k, m in label_maps.items()}
    out = {k: [["O"] * len(s.tokens) for s in sents] for k in model.layers}
    for idx in batches(chunks, args.eval_batch_size, False, None):
        cs = [chunks[i] for i in idx]
        ids, att, pool, wm, _ = collate(cs, sents, model.layers, label_maps, tok.pad_token_id, device)
        paths = model.predict(ids, att, pool, wm)
        for k in model.layers:
            for (si, ws, _, wspans), path in zip(cs, paths[k]):
                out[k][si][ws:ws + len(path)] = [inv[k][j] for j in path]
    return out


def write_preds(path: Path, sents: List[Sentence], pred: Dict[str, List[List[str]]]):
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(sents):
            for j, t in enumerate(s.tokens):
                sk = pred["skill"][i][j] if "skill" in pred else "O"
                kn = pred["knowledge"][i][j] if "knowledge" in pred else "O"
                f.write(f"{t}\t{sk}\t{kn}\n")
            f.write("\n")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-cased")
    ap.add_argument("--task", choices=list(TASKS), default="skill")
    ap.add_argument("--seed", type=int, default=3477689)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--cut_frac", type=float, default=0.2)
    ap.add_argument("--decay_factor", type=float, default=0.38)
    ap.add_argument("--no_gradual_unfreezing", action="store_true")
    ap.add_argument("--no_discriminative", action="store_true")
    ap.add_argument("--grad_norm", type=float, default=1.0)
    ap.add_argument("--train_limit", type=int, default=0, help="debug: use first N train sentences")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--save_model", action="store_true",
                    help="also save the best weights, label maps and tokenizer to <out>/<run>/model/ (for the demo)")
    ap.add_argument("--max_minutes", type=float, default=0,
                    help="stop after the epoch that would overrun this wall-clock budget (0 = no limit)")
    ap.add_argument("--encoder", default=None, help=argparse.SUPPRESS)  # tests: tiny local encoder
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = TASKS[args.task]
    label_maps = {k: {t: i for i, t in enumerate(label_set(k))} for k in layers}
    dd = {"data_dir": args.data_dir} if args.data_dir else {}

    train = load_all("train", **dd)
    if args.train_limit:
        train = train[:args.train_limit]
    dev = load_all("dev", **dd)

    if args.encoder:  # local tiny encoder for smoke tests (no download)
        from .tiny import tiny_encoder_and_tokenizer
        enc, tok = tiny_encoder_and_tokenizer(args.encoder)
        model = Tagger("", {k: label_set(k) for k in layers}, args.dropout, encoder=enc)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = Tagger(args.model, {k: label_set(k) for k in layers}, args.dropout)
    model.to(device)

    groups = param_groups(model)
    n = len(groups)
    decay = 1.0 if args.no_discriminative else args.decay_factor
    opt = torch.optim.AdamW(
        [{"params": g, "lr": args.lr * decay ** (n - 1 - i)} for i, g in enumerate(groups)],
        lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)

    train_chunks = make_chunks(train, tok, args.max_len)
    rng = random.Random(args.seed)
    steps = math.ceil(len(train_chunks) / args.batch_size)
    sched = SlantedTriangular(opt, n, args.epochs, steps, args.cut_frac,
                              gradual_unfreezing=not args.no_gradual_unfreezing)

    name = f"{args.model.split('/')[-1]}.{args.task}.{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)

    best_f1, best_state, log = -1.0, None, []
    started = time.time()
    for epoch in range(args.epochs):
        if args.max_minutes and log:
            per_epoch = (time.time() - started) / len(log)
            if time.time() - started + per_epoch > args.max_minutes * 60:
                print(json.dumps({"stopped_early": True, "epochs_done": len(log)}), flush=True)
                break
        model.train()
        k_train = sched.trainable_groups(epoch)
        for i, g in enumerate(groups):
            for p in g:
                p.requires_grad = i >= n - k_train
        t0, total = time.time(), 0.0
        for step, idx in enumerate(batches(train_chunks, args.batch_size, True, rng)):
            sched.set(epoch, step)
            ids, att, pool, wm, lab = collate([train_chunks[i] for i in idx], train, layers,
                                               label_maps, tok.pad_token_id, device)
            loss = model(ids, att, pool, wm, lab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_norm > 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_norm)
            opt.step()
            total += loss.item()
        pred = predict(model, dev, tok, args, label_maps, device)
        sc = python_scores(dev, pred)
        f1 = sc["combined"]["f1"] if args.task == "multi" else sc[layers[0]]["f1"]
        log.append({"epoch": epoch + 1, "loss": total / max(1, steps), "dev_f1": f1,
                    "trainable_groups": k_train, "secs": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    results = {"best_dev_f1_python": best_f1, "epochs_done": len(log), "epochs_planned": args.epochs,
               "log": log, "scores": {}}
    for split in ("dev", "test"):
        for src in SOURCES:
            sents = load_split(split, src, **dd)
            pred = predict(model, sents, tok, args, label_maps, device)
            write_preds(out / f"{split}.{src}.conll", sents, pred)
            results["scores"][f"{split}.{src}"] = nereval(sents, pred)
    json.dump(results, open(out / "results.json", "w"), indent=2)
    if args.save_model:
        mdir = out / "model"
        mdir.mkdir(exist_ok=True)
        torch.save(best_state, mdir / "weights.pt")
        json.dump({"args": vars(args), "label_maps": label_maps}, open(mdir / "meta.json", "w"), indent=2, default=str)
        if hasattr(tok, "save_pretrained"):
            tok.save_pretrained(mdir / "tokenizer")
    print(json.dumps(results["scores"], indent=1))
    return results


if __name__ == "__main__":
    main()
