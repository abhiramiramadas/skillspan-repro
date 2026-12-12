import { sentences } from "./tokenizer.js";
import { Extractor, Embedder, Esco, f16ToF32, cosine, dedupe, listedSkills, learningLinks, THRESH } from "./core.js";

const ort = window.ort;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const A = "assets/";
let engine = null;

// ------------------------------------------------------------------ loading (cached after the first visit)
async function cachedFetch(url, onBytes) {
  let cache = null;
  try { cache = await caches.open("skills-intel-v1"); const hit = await cache.match(url); if (hit) return hit.arrayBuffer(); } catch {}
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; onBytes(value.length); }
  const buf = new Uint8Array(got);
  let o = 0; for (const c of chunks) { buf.set(c, o); o += c.length; }
  try { await cache?.put(url, new Response(buf)); } catch {}
  return buf.buffer;
}

async function load() {
  if (engine) return engine;
  const status = $("#status"), bar = $("#bar");
  const manifest = await (await fetch(A + "model/manifest.json")).json();
  const total = manifest.encoder_bytes + 40e6;
  let got = 0;
  const tick = n => { got += n; bar.style.width = `${Math.min(99, (got / total) * 100).toFixed(1)}%`; status.textContent = `Downloading the models once (${(got / 2 ** 20).toFixed(0)} of ~${(total / 2 ** 20).toFixed(0)} MB). Next time they load from your browser's cache.`; };
  const parts = await Promise.all([...Array(manifest.encoder_parts).keys()].map(i => cachedFetch(`${A}model/encoder.int8.onnx.part${i}`, tick)));
  const model = new Uint8Array(manifest.encoder_bytes);
  let o = 0; for (const p of parts) { model.set(new Uint8Array(p), o); o += p.byteLength; }
  const [vocab, heads, minilm, mvocab, concepts, matrix] = await Promise.all([
    fetch(A + "model/vocab.txt").then(r => r.text()),
    fetch(A + "model/heads.json").then(r => r.json()),
    cachedFetch(A + "esco/minilm.int8.onnx", tick),
    fetch(A + "esco/minilm.vocab.txt").then(r => r.text()),
    fetch(A + "esco/esco.json").then(r => r.json()),
    cachedFetch(A + "esco/esco.f16", tick),
  ]);
  status.textContent = "Starting the models…";
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const [s1, s2] = [await ort.InferenceSession.create(model, opts), await ort.InferenceSession.create(new Uint8Array(minilm), opts)];
  engine = { ex: new Extractor(ort, s1, vocab, heads), emb: new Embedder(ort, s2, mvocab), esco: new Esco(concepts, f16ToF32(matrix)) };
  bar.style.width = "100%";
  return engine;
}

// ------------------------------------------------------------------ analysis
async function analyse() {
  const jd = $("#jd").value.trim(), profile = $("#profile").value.trim();
  if (!jd) { $("#status").textContent = "Paste a job description first."; return; }
  $("#run").disabled = true;
  $("#results").hidden = true;
  try {
    const { ex, emb, esco } = await load();
    const status = $("#status"), bar = $("#bar");
    const t0 = performance.now();

    const jdSents = sentences(jd);
    status.textContent = "Reading the job description…";
    const jdRaw = await ex.extract(jdSents, p => { bar.style.width = `${(p * 60).toFixed(0)}%`; });
    const jdSpans = dedupe(jdRaw);

    let profSkills = [];
    if (profile) {
      status.textContent = "Reading the profile…";
      const pSents = sentences(profile);
      const found = await ex.extract(pSents, p => { bar.style.width = `${60 + p * 20}%`; });
      const listed = listedSkills(profile).map(text => ({ text, type: "listed" }));
      profSkills = dedupe([...found, ...listed]);
    }

    status.textContent = "Matching to ESCO…";
    for (const s of [...jdSpans, ...profSkills]) s.vec = await emb.embed(s.text);
    for (const s of jdSpans) s.esco = esco.nearest(s.vec, 3);
    for (const s of profSkills) s.esco = esco.nearest(s.vec, 1);

    if (profile) {
      for (const s of jdSpans) {
        let best = null;
        for (const p of profSkills) {
          const sim = cosine(s.vec, p.vec);
          const sameConcept = s.esco[0]?.sim >= THRESH.strong && p.esco[0]?.sim >= THRESH.strong && s.esco[0].uri === p.esco[0].uri;
          const score = sameConcept ? Math.max(sim, THRESH.covered) : sim;
          if (!best || score > best.score) best = { p, score, sameConcept };
        }
        s.match = best && best.score >= THRESH.covered ? best : null;
        s.near = best;
      }
    }
    bar.style.width = "100%";
    render(jdSents, jdRaw, jdSpans, profSkills, !!profile, ((performance.now() - t0) / 1000).toFixed(1));
    status.textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s. Nothing left your browser.`;
  } catch (e) {
    console.error(e);
    $("#status").textContent = `Something went wrong: ${e.message}`;
  } finally {
    $("#run").disabled = false;
  }
}

// ------------------------------------------------------------------ rendering
function escoCell(s) {
  const top = s.esco?.[0];
  if (!top || top.sim < THRESH.possible) return `<span class="muted">no close ESCO concept</span>`;
  const tag = top.sim >= THRESH.strong ? "strong" : "possible";
  return `<a href="${esc(top.uri)}" target="_blank" rel="noopener">${esc(top.label)}</a> <span class="sim ${tag}" title="cosine similarity">${top.sim.toFixed(2)}</span>`;
}

function render(sents, raw, spans, prof, hasProfile, secs) {
  const skills = spans.filter(s => s.type === "skill"), know = spans.filter(s => s.type === "knowledge");
  const gaps = hasProfile ? spans.filter(s => !s.match) : [];
  const covered = hasProfile ? spans.length - gaps.length : 0;
  const pct = spans.length ? Math.round((covered / spans.length) * 100) : 0;

  $("#summary").innerHTML = `
    <div class="stat"><b>${skills.length}</b><span>skills</span></div>
    <div class="stat"><b>${know.length}</b><span>knowledge areas</span></div>
    <div class="stat"><b>${spans.filter(s => s.esco?.[0]?.sim >= THRESH.strong).length}</b><span>strong ESCO matches</span></div>
    ${hasProfile ? `<div class="stat ${pct >= 70 ? "good" : pct >= 40 ? "mid" : "low"}"><b>${pct}%</b><span>covered by the profile</span></div>` : ""}`;

  // the job description with every extracted span highlighted (skills and knowledge can overlap)
  $("#highlight").innerHTML = sents.map((s, si) => {
    const mark = s.words.map(() => new Set());
    raw.filter(r => r.sentence === si).forEach(r => { for (let i = r.start; i < r.end; i++) mark[i].add(r.type); });
    return s.words.map((w, i) => {
      const gap = i === 0 || /^[,.;:!?%)\]]$/.test(w) || /^[(\[\/-]$/.test(s.words[i - 1]) || w === "/" || w === "-" ? "" : " ";
      return gap + (mark[i].size ? `<mark class="${[...mark[i]].join(" ")}">${esc(w)}</mark>` : esc(w));
    }).join("");
  }).join("<br>");

  const row = s => `<tr>
      <td><b>${esc(s.text)}</b>${s.count > 1 ? ` <span class="muted">×${s.count}</span>` : ""}</td>
      <td><span class="pill ${s.type}">${s.type}</span></td>
      <td>${escoCell(s)}</td>
      ${hasProfile ? `<td>${s.match ? `<span class="ok">✓</span> ${esc(s.match.p.text)}` : `<span class="gap">gap</span>${s.near ? ` <span class="muted">closest: ${esc(s.near.p.text)} (${s.near.score.toFixed(2)})</span>` : ""}`}</td>` : ""}
    </tr>`;
  $("#table").innerHTML = `<thead><tr><th>Extracted</th><th>Type</th><th>Closest ESCO concept</th>${hasProfile ? "<th>In the profile?</th>" : ""}</tr></thead>
    <tbody>${[...skills, ...know].map(row).join("")}</tbody>`;

  $("#gaps").innerHTML = !hasProfile
    ? `<p class="muted">Add an employee profile to see gaps and a learning path.</p>`
    : gaps.length === 0
      ? `<p>No gaps found: every extracted skill has a close match in the profile.</p>`
      : `<ol class="path">${gaps.sort((a, b) => (b.count - a.count) || (a.type === "knowledge" ? -1 : 1)).map(g => {
          const top = g.esco?.[0];
          const uri = top && top.sim >= THRESH.possible ? top.uri : null;
          return `<li><b>${esc(g.text)}</b> <span class="pill ${g.type}">${g.type}</span>
            ${uri ? `<div class="muted">ESCO: ${esc(top.label)}</div>` : ""}
            <div class="links">${learningLinks(g.text, uri).map(l => `<a href="${esc(l.url)}" target="_blank" rel="noopener">${esc(l.label)}</a>`).join(" · ")}</div></li>`;
        }).join("")}</ol>
        <p class="muted small">These are search links to start from, not vetted course recommendations. Gaps are ordered by how often the job description mentions them.</p>`;

  window.__report = { spans, prof, hasProfile, pct, secs };
  $("#results").hidden = false;
  $("#results").scrollIntoView({ behavior: "smooth" });
}

function markdownReport() {
  const r = window.__report;
  if (!r) return "";
  const L = ["# Skills report", "", `Generated in the browser by the SkillSpan skills demo (JobBERT trained on SkillSpan, ESCO matching).`, ""];
  if (r.hasProfile) L.push(`**Profile coverage:** ${r.pct}% of the skills and knowledge in the job description have a close match in the profile.`, "");
  L.push("| Extracted | Type | Closest ESCO concept | Similarity |" + (r.hasProfile ? " In profile |" : ""), "|---|---|---|---:|" + (r.hasProfile ? "---|" : ""));
  for (const s of r.spans) {
    const t = s.esco?.[0];
    L.push(`| ${s.text} | ${s.type} | ${t && t.sim >= THRESH.possible ? `[${t.label}](${t.uri})` : "–"} | ${t ? t.sim.toFixed(2) : ""} |` + (r.hasProfile ? ` ${s.match ? "yes (" + s.match.p.text + ")" : "**gap**"} |` : ""));
  }
  L.push("", "## How this was produced", "",
    "- Skills and knowledge are tagged word by word by a JobBERT model fine-tuned on the SkillSpan dataset (span-F1 about 59–66 on its dev sets), so expect misses and partial spans.",
    "- Each phrase is matched to the nearest ESCO concept by sentence-embedding similarity (all-MiniLM-L6-v2). Similarity below 0.48 is shown as no match.",
    "- A skill counts as covered when a profile skill is at least 0.72 similar, or both map to the same ESCO concept.",
    "- This is a demo, not an SAP product, and it is not suitable for automated hiring decisions.");
  return L.join("\n");
}

// ------------------------------------------------------------------ wiring
$("#run").addEventListener("click", analyse);
$("#sample").addEventListener("click", () => { $("#jd").value = SAMPLE_JD; $("#profile").value = SAMPLE_PROFILE; });
$("#copy").addEventListener("click", async () => { await navigator.clipboard.writeText(markdownReport()); $("#copy").textContent = "Copied"; setTimeout(() => ($("#copy").textContent = "Copy report (Markdown)"), 1500); });
$("#print").addEventListener("click", () => window.print());

const SAMPLE_JD = `SAP SuccessFactors Consultant (Employee Central)

We are looking for a consultant to lead SuccessFactors implementations for mid-sized clients.

Responsibilities
- Gather HR process requirements from stakeholders and translate them into system configuration.
- Configure Employee Central, Time Off and Position Management.
- Design integrations between SuccessFactors and SAP HCM using Integration Center and Boomi.
- Run data migration and validation workshops.
- Prepare test scripts and support user acceptance testing.

Requirements
- 3+ years of experience with SAP HCM or SuccessFactors.
- Knowledge of payroll processes and labour law.
- Strong communication skills and the ability to explain technical topics to HR teams.
- Experience with SQL and Excel reporting.
- SuccessFactors Employee Central certification is a plus.`;

const SAMPLE_PROFILE = `SAP HCM consultant, 1 year.
Worked on organizational management and personnel administration configuration, infotypes, and test case preparation.
Skills: SAP HCM, OM/PA, Excel, SQL, stakeholder communication, Python`;
