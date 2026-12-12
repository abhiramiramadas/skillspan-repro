"""Turn the trained multi-task JobBERT tagger into files a browser can run.

    python demo/export_model.py RUN_DIR OUT_DIR

RUN_DIR holds model/weights.pt, model/meta.json and model/tokenizer/ (from `train.py --save_model`).
Writes to OUT_DIR:
  encoder.int8.onnx.part0..N   the transformer, int8-quantised, split into <95 MB pieces
  heads.json                   per-task linear layer + CRF (transitions, start/end, BIO masks)
  vocab.txt                    the WordPiece vocabulary
  check.json                   dev-set span-F1 of the exported model vs the PyTorch model
The browser does tokenisation, sub-word mean pooling, the linear heads and Viterbi itself,
so the check runs exactly that pipeline in Python (onnxruntime) to prove the export is faithful.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from skillspan.data import load_split  # noqa: E402
from skillspan.metrics import nereval  # noqa: E402
from skillspan.model import Tagger  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PART = 95 * 1024 * 1024


class Encoder(torch.nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids, attention_mask):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def viterbi(em, trans, start, end):
    n = em.shape[1]
    score = start + em[0]
    back = []
    for t in range(1, len(em)):
        cand = score[:, None] + trans
        back.append(cand.argmax(0))
        score = cand.max(0) + em[t]
    score = score + end
    best = [int(score.argmax())]
    for b in reversed(back):
        best.append(int(b[best[-1]]))
    return best[::-1]


def pipeline_predict(sess, tok, heads, sents, max_len=128):
    """Exactly what the browser does, in numpy."""
    out = {k: [] for k in heads}
    for s in sents:
        pieces = [tok(w, add_special_tokens=False)["input_ids"] or [tok.unk_token_id] for w in s.tokens]
        tags = {k: [] for k in heads}
        start = 0
        while start < len(pieces):          # same windowing as training
            ids, spans, end = [tok.cls_token_id], [], start
            while end < len(pieces) and len(ids) - 1 + len(pieces[end]) <= max_len - 2:
                spans.append((len(ids), len(ids) + len(pieces[end]))); ids.extend(pieces[end]); end += 1
            if end == start:
                spans.append((len(ids), len(ids) + max_len - 2)); ids.extend(pieces[end][:max_len - 2]); end += 1
            ids.append(tok.sep_token_id)
            hid = sess.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                  "attention_mask": np.ones((1, len(ids)), dtype=np.int64)})[0][0]
            words = np.stack([hid[a:e].mean(0) for a, e in spans])
            for k, h in heads.items():
                em = words @ np.array(h["W"]).T + np.array(h["b"])
                T = np.array(h["trans"]) + np.array(h["tmask"])
                path = viterbi(em, T, np.array(h["start"]) + np.array(h["smask"]), np.array(h["end"]))
                tags[k] += [h["labels"][i] for i in path]
            start = end
        for k in heads:
            out[k].append(tags[k])
    return out


def main(run_dir: str, out_dir: str):
    run, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "model" / "meta.json").read_text())
    label_maps = meta["label_maps"]
    labels = {k: [t for t, _ in sorted(m.items(), key=lambda x: x[1])] for k, m in label_maps.items()}
    if meta["args"].get("encoder"):           # offline smoke test with the tiny random encoder
        from skillspan.tiny import tiny_encoder_and_tokenizer
        enc, tok = tiny_encoder_and_tokenizer(meta["args"]["encoder"])
        model = Tagger(meta["args"]["model"], labels, encoder=enc)
    else:
        tok = AutoTokenizer.from_pretrained(run / "model" / "tokenizer")
        model = Tagger(meta["args"]["model"], labels)
    model.load_state_dict(torch.load(run / "model" / "weights.pt", map_location="cpu"))
    model.eval()

    heads = {}
    for k in labels:
        crf = model.crf[k]
        heads[k] = {"labels": labels[k],
                    "W": model.proj[k].weight.detach().numpy().round(6).tolist(),
                    "b": model.proj[k].bias.detach().numpy().round(6).tolist(),
                    "trans": crf.trans.detach().numpy().round(6).tolist(),
                    "start": crf.start.detach().numpy().round(6).tolist(),
                    "end": crf.end.detach().numpy().round(6).tolist(),
                    "tmask": crf.tmask.numpy().tolist(), "smask": crf.smask.numpy().tolist()}
    (out / "heads.json").write_text(json.dumps(heads))
    vocab = run / "model" / "tokenizer" / "vocab.txt"
    if vocab.exists():
        shutil.copy(vocab, out / "vocab.txt")
    else:
        inv = sorted(tok.get_vocab().items(), key=lambda x: x[1])
        (out / "vocab.txt").write_text("\n".join(t for t, _ in inv) + "\n")

    fp32 = out / "encoder.onnx"
    dummy = tok("Experience with SAP SuccessFactors", return_tensors="pt")
    torch.onnx.export(Encoder(model.encoder), (dummy["input_ids"], dummy["attention_mask"]), fp32,
                      input_names=["input_ids", "attention_mask"], output_names=["hidden"],
                      dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                                    "hidden": {0: "b", 1: "t"}}, opset_version=17, dynamo=False)
    # Quantisation options to compare. Each is checked on the dev sets; the smallest one that stays
    # within 2.5 combined-F1 points of PyTorch on both sources ships (else the most accurate one).
    # 2.5 because the browser download size matters: fp32 embeddings cost ~65 MB for ~1 point.
    variants = {
        "int8_per_tensor": dict(per_channel=False, op_types_to_quantize=["MatMul", "Gather"]),
        "int8_per_channel": dict(per_channel=True, op_types_to_quantize=["MatMul", "Gather"]),
        "int8_per_channel_fp32_embeddings": dict(per_channel=True, op_types_to_quantize=["MatMul"]),
    }
    paths = {"onnx_fp32": fp32}
    for name, kw in variants.items():
        paths[name] = out / f"{name}.onnx"
        quantize_dynamic(fp32, paths[name], weight_type=QuantType.QInt8, **kw)

    # Faithfulness check on the dev sets: PyTorch vs the browser pipeline on every export.
    check = {"size_mb": {n: round(p.stat().st_size / 2**20, 1) for n, p in paths.items()}}
    from skillspan.train import predict as torch_predict

    class A:  # the bits of argparse predict() reads
        max_len, eval_batch_size = 128, 32
    for src in ("house", "tech"):
        sents = load_split("dev", src)
        ref = nereval(sents, torch_predict(model, sents, tok, A, label_maps, "cpu"))
        row = {"pytorch": {k: ref[k]["f1"] for k in ("skill", "knowledge", "combined")}}
        for name, path in paths.items():
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            sc = nereval(sents, pipeline_predict(sess, tok, heads, sents))
            row[name] = {k: sc[k]["f1"] for k in ("skill", "knowledge", "combined")}
        check[f"dev.{src}"] = row
        print(src, json.dumps(row), flush=True)
    drop = {n: max(check[f"dev.{s}"]["pytorch"]["combined"] - check[f"dev.{s}"][n]["combined"] for s in ("house", "tech"))
            for n in variants}
    ok = [n for n in variants if drop[n] <= 2.5]
    chosen = min(ok, key=lambda n: check["size_mb"][n]) if ok else min(variants, key=lambda n: drop[n])
    check["max_combined_f1_drop"] = {n: round(d, 2) for n, d in drop.items()}
    check["shipped"] = chosen
    print("shipping", chosen, check["max_combined_f1_drop"], flush=True)
    (out / "check.json").write_text(json.dumps(check, indent=1))
    int8 = paths[chosen]

    data = int8.read_bytes()
    parts = [data[i:i + PART] for i in range(0, len(data), PART)]
    for i, p in enumerate(parts):
        (out / f"encoder.int8.onnx.part{i}").write_bytes(p)
    (out / "manifest.json").write_text(json.dumps({"encoder_parts": len(parts), "encoder_bytes": len(data),
                                                   "max_len": 128, "tasks": list(labels)}))
    for p in paths.values():
        p.unlink()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
