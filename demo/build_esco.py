"""Fetch the ESCO skills taxonomy and embed every skill label for the browser demo.

    python demo/build_esco.py OUT_DIR

Writes to OUT_DIR:
  esco.json            [{uri, label}] for every ESCO skill/knowledge concept (English)
  esco.f16             float16 matrix, one L2-normalised 384-d row per concept (same order)
  minilm.int8.onnx     all-MiniLM-L6-v2 (quantised ONNX), the sentence encoder the browser runs
  minilm.vocab.txt     its WordPiece vocabulary (uncased)
The labels are embedded with the same ONNX file and the same tokenisation the browser uses,
so a skill extracted in the browser and an ESCO label land in the same space.

ESCO (European Skills, Competences, Qualifications and Occupations) is published by the
European Commission and may be reused with attribution: https://esco.ec.europa.eu
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

API = "https://ec.europa.eu/esco/api"
HF = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
UA = {"User-Agent": "skillspan-repro demo builder (github.com/abhiramiramadas/skillspan-repro)"}


def get(url, tries=5):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  retry {a + 1}: {e}", flush=True)
            time.sleep(5 * (a + 1))
    raise RuntimeError(url)


def fetch_esco():
    """Page through /search?type=skill. Handles both page-number and item offsets."""
    seen, out = set(), []
    limit, offset, step, total = 100, 0, None, None
    while True:
        q = {"type": "skill", "language": "en", "limit": limit, "offset": offset, "full": "false"}
        data = json.loads(get(f"{API}/search?" + urllib.parse.urlencode(q)))
        if total is None:
            total = data.get("total")
            print("ESCO total:", total, "| keys:", list(data)[:8], flush=True)
        results = data.get("_embedded", {}).get("results", [])
        new = 0
        for r in results:
            uri = r.get("uri")
            if not uri or uri in seen:
                continue
            seen.add(uri)
            new += 1
            pl = r.get("preferredLabel") or {}
            label = (pl.get("en") if isinstance(pl, dict) else None) or r.get("title") or ""
            out.append({"uri": uri, "label": label.strip()})
        if step is None:                       # is offset a page number or an item index?
            step = 1 if offset == 0 else step
            if offset == 0:
                probe = json.loads(get(f"{API}/search?" + urllib.parse.urlencode({**q, "offset": 1})))
                p_uris = [r.get("uri") for r in probe.get("_embedded", {}).get("results", [])]
                overlap = len(set(p_uris) & seen)
                step = limit if overlap > limit // 2 else 1
                print("offset is", "an item index" if step == limit else "a page number", flush=True)
        if not results or (total and len(out) >= total) or new == 0:
            break
        offset += step
        if len(out) % 2000 < limit:
            print(f"  {len(out)} skills", flush=True)
    return out


def mean_pool(hidden, mask):
    m = mask[..., None].astype(np.float32)
    v = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "minilm.int8.onnx").write_bytes(get(f"{HF}/onnx/model_quantized.onnx"))
    (out / "minilm.vocab.txt").write_bytes(get(f"{HF}/vocab.txt"))
    tok = Tokenizer.from_str(get(f"{HF}/tokenizer.json").decode())
    tok.enable_truncation(64)

    skills = fetch_esco()
    print(f"fetched {len(skills)} ESCO concepts", flush=True)
    skills = [s for s in skills if s["label"]]
    sess = ort.InferenceSession(str(out / "minilm.int8.onnx"), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    vecs = []
    for i in range(0, len(skills), 256):
        enc = tok.encode_batch([s["label"] for s in skills[i:i + 256]])
        L = max(len(e.ids) for e in enc)
        ids = np.array([e.ids + [0] * (L - len(e.ids)) for e in enc], dtype=np.int64)
        mask = np.array([[1] * len(e.ids) + [0] * (L - len(e.ids)) for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        vecs.append(mean_pool(sess.run(None, feed)[0], mask))
    mat = np.concatenate(vecs).astype(np.float16)
    mat.tofile(out / "esco.f16")
    (out / "esco.json").write_text(json.dumps(skills, separators=(",", ":")))
    print("wrote", len(skills), "rows,", mat.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
