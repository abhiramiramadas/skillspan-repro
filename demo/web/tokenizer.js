// BERT WordPiece tokenisation, matching Hugging Face's BertTokenizer (basic + wordpiece).
// Used for both models: JobBERT (cased) and all-MiniLM-L6-v2 (uncased, accents stripped).

// HF's _is_punctuation: any Unicode P* category, plus every non-alphanumeric ASCII symbol
const PUNCT = /[\p{P}!-\/:-@\[-`{-~]/u;
const CJK = /[一-鿿㐀-䶿\u{20000}-\u{2A6DF}\u{2A700}-\u{2B73F}\u{2B740}-\u{2B81F}\u{2B820}-\u{2CEAF}豈-﫿\u{2F800}-\u{2FA1F}]/u;

export class WordPiece {
  constructor(vocabText, { lower }) {
    this.lower = lower;
    this.vocab = new Map();
    vocabText.split("\n").forEach((t, i) => { if (t !== "" || i === 0) this.vocab.set(t.replace(/\r$/, ""), i); });
    this.unk = this.vocab.get("[UNK]");
    this.cls = this.vocab.get("[CLS]");
    this.sep = this.vocab.get("[SEP]");
  }

  basic(text) {
    let t = "";
    for (const ch of text) {
      const c = ch.codePointAt(0);
      if (c === 0 || c === 0xfffd || /\p{Cc}|\p{Cf}/u.test(ch) && !/[\t\n\r]/.test(ch)) continue;
      t += CJK.test(ch) ? ` ${ch} ` : (/\s/.test(ch) ? " " : ch);
    }
    const out = [];
    for (let w of t.trim().split(/\s+/)) {
      if (!w) continue;
      if (this.lower) w = w.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "");
      let cur = "";
      for (const ch of w) {
        if (PUNCT.test(ch)) { if (cur) out.push(cur); out.push(ch); cur = ""; }
        else cur += ch;
      }
      if (cur) out.push(cur);
    }
    return out;
  }

  wordpiece(token) {
    const chars = [...token];
    if (chars.length > 100) return [this.unk];
    const ids = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length, found = null;
      while (start < end) {
        const sub = (start > 0 ? "##" : "") + chars.slice(start, end).join("");
        if (this.vocab.has(sub)) { found = this.vocab.get(sub); break; }
        end--;
      }
      if (found === null) return [this.unk];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  // sub-word ids for one word (no special tokens), like tok(word, add_special_tokens=False)
  encodeWord(word) {
    const ids = this.basic(word).flatMap(t => this.wordpiece(t));
    return ids.length ? ids : [this.unk];
  }

  // [CLS] text [SEP], truncated
  encode(text, maxLen = 64) {
    const ids = this.basic(text).flatMap(t => this.wordpiece(t)).slice(0, maxLen - 2);
    return [this.cls, ...ids, this.sep];
  }
}

// Split free text into sentences and words, roughly the way SkillSpan's job ads were tokenised.
export function sentences(text) {
  return text
    .split(/\n+|(?<=[.!?;])\s+(?=[A-Z0-9•\-–*])/)
    .map(s => s.replace(/^[\s•\-–*·▪●]+/, "").trim())
    .filter(s => s.length > 1)
    .map(s => ({ text: s, words: words(s) }))
    .filter(s => s.words.length);
}

export function words(s) {
  // keeps C++, C#, Node.js, S/4HANA, e-mail, 5+ together; splits other punctuation off
  return s.match(/[\p{L}\p{N}]+(?:[.\/'’\-][\p{L}\p{N}]+)*[+#]*|[^\s\p{L}\p{N}]/gu) || [];
}
