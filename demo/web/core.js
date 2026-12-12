// Skill/knowledge extraction (SkillSpan JobBERT, multi-task CRF) and ESCO matching.
// Pure logic: the onnxruntime module and the raw files are passed in, so the same code runs in
// the browser (onnxruntime-web) and in Node tests (onnxruntime-node).
import { WordPiece } from "./tokenizer.js";

const MAX_LEN = 128;

export class Extractor {
  constructor(ort, session, vocabText, heads) {
    this.ort = ort;
    this.session = session;
    this.tok = new WordPiece(vocabText, { lower: false });
    this.heads = heads;
    for (const h of Object.values(heads)) {
      h.T = h.trans.map((row, i) => row.map((v, j) => v + h.tmask[i][j]));
      h.S = h.start.map((v, i) => v + h.smask[i]);
    }
  }

  // tags[task][wordIndex] for one sentence (array of words), windowed like training
  async tagWords(words) {
    const pieces = words.map(w => this.tok.encodeWord(w));
    const tags = Object.fromEntries(Object.keys(this.heads).map(k => [k, []]));
    let start = 0;
    while (start < pieces.length) {
      const ids = [this.tok.cls], spans = [];
      let end = start;
      while (end < pieces.length && ids.length - 1 + pieces[end].length <= MAX_LEN - 2) {
        spans.push([ids.length, ids.length + pieces[end].length]); ids.push(...pieces[end]); end++;
      }
      if (end === start) { spans.push([ids.length, ids.length + MAX_LEN - 2]); ids.push(...pieces[end].slice(0, MAX_LEN - 2)); end++; }
      ids.push(this.tok.sep);
      const L = ids.length;
      const feeds = {
        input_ids: new this.ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, L]),
        attention_mask: new this.ort.Tensor("int64", new BigInt64Array(L).fill(1n), [1, L]),
      };
      const out = await this.session.run(feeds);
      const hid = Object.values(out)[0];            // [1, L, H]
      const H = hid.dims[2], data = hid.data;
      const wordsVec = spans.map(([a, e]) => {
        const v = new Float32Array(H);
        for (let t = a; t < e; t++) for (let d = 0; d < H; d++) v[d] += data[t * H + d];
        for (let d = 0; d < H; d++) v[d] /= (e - a);
        return v;
      });
      for (const [k, h] of Object.entries(this.heads)) {
        const em = wordsVec.map(v => h.W.map((row, c) => { let s = h.b[c]; for (let d = 0; d < H; d++) s += row[d] * v[d]; return s; }));
        tags[k].push(...viterbi(em, h.T, h.S, h.end).map(i => h.labels[i]));
      }
      start = end;
    }
    return tags;
  }

  // -> [{text, type: "skill"|"knowledge", sentence, start, end}]
  async extract(sents, onProgress = () => {}) {
    const spans = [];
    for (let si = 0; si < sents.length; si++) {
      const { words } = sents[si];
      const tags = await this.tagWords(words);
      for (const [task, seq] of Object.entries(tags)) {
        let cur = null;
        seq.forEach((t, i) => {
          if (t.startsWith("B-") || (t.startsWith("I-") && !cur)) { if (cur) spans.push(cur); cur = { type: task, sentence: si, start: i, end: i + 1 }; }
          else if (t.startsWith("I-") && cur) cur.end = i + 1;
          else { if (cur) spans.push(cur); cur = null; }
        });
        if (cur) spans.push(cur);
      }
      onProgress((si + 1) / sents.length);
    }
    for (const s of spans) s.text = detok(sents[s.sentence].words.slice(s.start, s.end));
    return spans;
  }
}

export function viterbi(em, T, S, E) {
  const n = S.length;
  let score = S.map((v, j) => v + em[0][j]);
  const back = [];
  for (let t = 1; t < em.length; t++) {
    const nxt = new Array(n), arg = new Array(n);
    for (let j = 0; j < n; j++) {
      let best = -Infinity, bi = 0;
      for (let i = 0; i < n; i++) { const c = score[i] + T[i][j]; if (c > best) { best = c; bi = i; } }
      nxt[j] = best + em[t][j]; arg[j] = bi;
    }
    back.push(arg); score = nxt;
  }
  score = score.map((v, j) => v + E[j]);
  let last = score.indexOf(Math.max(...score));
  const path = [last];
  for (let t = back.length - 1; t >= 0; t--) { last = back[t][last]; path.push(last); }
  return path.reverse();
}

export function detok(words) {
  return words.join(" ").replace(/\s+([,.;:!?%)\]])/g, "$1").replace(/([(\[])\s+/g, "$1").replace(/\s*([\/\-])\s*/g, "$1");
}

// ------------------------------------------------------------------ sentence embeddings + ESCO
export class Embedder {
  constructor(ort, session, vocabText) {
    this.ort = ort;
    this.session = session;
    this.tok = new WordPiece(vocabText, { lower: true });
    this.needsTypes = session.inputNames.includes("token_type_ids");
  }

  async embed(text) {
    const ids = this.tok.encode(text, 64), L = ids.length;
    const feeds = {
      input_ids: new this.ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, L]),
      attention_mask: new this.ort.Tensor("int64", new BigInt64Array(L).fill(1n), [1, L]),
    };
    if (this.needsTypes) feeds.token_type_ids = new this.ort.Tensor("int64", new BigInt64Array(L), [1, L]);
    const out = await this.session.run(feeds);
    const hid = out.last_hidden_state || Object.values(out)[0];
    const H = hid.dims[2], v = new Float32Array(H);
    for (let t = 0; t < L; t++) for (let d = 0; d < H; d++) v[d] += hid.data[t * H + d];
    let norm = 0;
    for (let d = 0; d < H; d++) { v[d] /= L; norm += v[d] * v[d]; }
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < H; d++) v[d] /= norm;
    return v;
  }
}

export function f16ToF32(buf) {
  const u = new Uint16Array(buf), out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return out;
}

export class Esco {
  constructor(concepts, matrix) { this.c = concepts; this.m = matrix; this.dim = matrix.length / concepts.length; }

  // top-k ESCO concepts by cosine (rows are L2-normalised)
  nearest(v, k = 3) {
    const { m, dim } = this, n = this.c.length, top = [];
    for (let r = 0; r < n; r++) {
      let s = 0;
      const o = r * dim;
      for (let d = 0; d < dim; d++) s += m[o + d] * v[d];
      if (top.length < k || s > top[top.length - 1].sim) {
        top.push({ ...this.c[r], sim: s });
        top.sort((a, b) => b.sim - a.sim);
        if (top.length > k) top.pop();
      }
    }
    return top;
  }
}

export const cosine = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// ------------------------------------------------------------------ analysis
export const THRESH = { strong: 0.62, possible: 0.48, covered: 0.72 };

export function dedupe(spans) {
  const seen = new Map();
  for (const s of spans) {
    const key = s.text.toLowerCase().replace(/[^\p{L}\p{N}+#]+/gu, " ").trim();
    if (!key) continue;
    if (seen.has(key)) seen.get(key).count++;
    else seen.set(key, { ...s, key, count: 1 });
  }
  return [...seen.values()];
}

// Short comma/line separated items in a profile are taken as skills as written
export function listedSkills(text) {
  return text.split(/[\n,;•·|]+/).map(s => s.replace(/^[\s\-–*]+|[\s.]+$/g, "").trim())
    .filter(s => s && s.split(/\s+/).length <= 5 && s.length <= 60);
}

const SAP_RE = /\b(sap|successfactors|s\/4\s?hana|hana|abap|fiori|ariba|concur|hcm|sac|btp|bw\/4)\b/i;

export function learningLinks(skill, escoUri) {
  const q = encodeURIComponent(skill);
  const links = [];
  if (escoUri) links.push({ label: "ESCO definition", url: escoUri });
  if (SAP_RE.test(skill)) links.push({ label: "SAP Learning", url: `https://learning.sap.com/search?query=${q}` });
  links.push({ label: "Coursera", url: `https://www.coursera.org/search?query=${q}` });
  links.push({ label: "edX", url: `https://www.edx.org/search?q=${q}` });
  links.push({ label: "YouTube", url: `https://www.youtube.com/results?search_query=${q}+tutorial` });
  return links;
}
