"use strict";
// ---------------------------------------------------------------- basics (same helpers as the other B2 pages)
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const pct = (v, d = 2) => (100 * v).toFixed(d) + "%";
const sgn = (v, d = 2) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d);
const median = a => { const s = [...a].sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SVGNS = "http://www.w3.org/2000/svg";
const M = DATA.m, HO = DATA.holdout, CL = M.classes;
const S19 = M.seeds["19"];

(function theme() {
  const standalone = !getComputedStyle(root).getPropertyValue("--foreground").trim();
  root.classList.toggle("standalone", standalone);
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  function detect() {
    let dark;
    if (standalone) dark = matchMedia("(prefers-color-scheme: dark)").matches;
    else {
      probe.clearRect(0, 0, 1, 1); probe.fillStyle = "#000"; probe.fillStyle = getComputedStyle(document.body).color;
      probe.fillRect(0, 0, 1, 1);
      const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
      dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 128;
    }
    const want = dark ? "dark" : "light";
    if (root.dataset.theme !== want) root.dataset.theme = want;
  }
  detect();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", detect);
  new MutationObserver(detect).observe(root, { attributes: true, attributeFilter: ["class", "style", "data-appearance", "data-mode"] });
})();

const tipEl = $("#tip");
function showTip(html, e) {
  tipEl.innerHTML = html; tipEl.style.display = "block";
  const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  tipEl.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - w - 4)) + "px";
  tipEl.style.top = Math.max(4, e.clientY - h - 12) + "px";
}
const hideTip = () => { tipEl.style.display = "none"; };
function tipOn(el, html) { el.addEventListener("mousemove", e => showTip(typeof html === "function" ? html() : html, e)); el.addEventListener("mouseleave", hideTip); }
function seg(el, onChange) {
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset.v);
  });
}
function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(SVGNS, tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(el);
  return el;
}
const svgText = (parent, x, y, text, attrs = {}) => { const t = svgEl("text", { x, y, ...attrs }, parent); t.textContent = text; return t; };
const later = fn => setTimeout(fn, reduced ? 0 : 60);
function table(el, head, rows, opts = {}) {
  const th = head.map((h, i) => `<th class="${(opts.hcls || [])[i] || ""}">${h}</th>`).join("");
  el.innerHTML = `<thead><tr>${th}</tr></thead><tbody>` + rows.map(r => {
    const cls = r.cls ? ` class="${r.cls}"` : "";
    return `<tr${cls}>` + r.cells.map((c, i) => `<td class="${(opts.ccls || [])[i] || ""}">${c}</td>`).join("") + "</tr>";
  }).join("") + "</tbody>";
}

// ---------------------------------------------------------------- derived numbers
const gpuB2 = median(M.speed_gpu_b2.full_pass_s.slice(1)), gpuCnn = median(M.speed_gpu_cnn.full_pass_s.slice(1));
const cpuB2 = median(M.cpu.b2.speed.full_pass_s), cpuCnn = median(M.cpu.cnn.speed.full_pass_s);
const oneB2 = median(M.speed_gpu_b2.one_image_s), oneCnn = median(M.speed_gpu_cnn.one_image_s);
const PARTS = [
  { k: "guesser", name: "Guesser", color: "var(--k-plain)", stage: "Stage 1 · frozen in the fine-tune" },
  { k: "fixer", name: "Fixer (HIO + ER)", color: "var(--fg2)", stage: "Stage 2 · no weights" },
  { k: "draw", name: "Drawing encoder", color: "var(--k-conv)", stage: "Reader · fine-tuned" },
  { k: "spec", name: "Spectrum encoder", color: "var(--k-bn)", stage: "Reader · fine-tuned" },
  { k: "gates", name: "Fit-score gates", color: "var(--k-pool)", stage: "Reader · fine-tuned" },
  { k: "out", name: "Final softmax", color: "var(--k-dense)", stage: "Reader · fine-tuned" },
];
const flat = M.layers.filter(r => !r.nested);
const partSum = k => flat.filter(r => r.part === k).reduce((s, r) => s + r.tr, 0);
const partNt = k => flat.filter(r => r.part === k).reduce((s, r) => s + r.nt, 0);
PARTS.forEach(p => { p.tr = partSum(p.k); p.nt = partNt(p.k); });

// ---------------------------------------------------------------- tiles
$("#tiles").innerHTML = [
  [pct(S19.correct / S19.n), `validation, seed 19<br>${fmt(S19.correct)} / ${fmt(S19.n)} · CNN ${pct(M.cnn.correct / M.cnn.n)}`],
  [pct(HO.primary.acc_all), `hold-out test (scored once)<br>${fmt(HO.primary.correct)} / ${fmt(HO.primary.n)} · CNN ${pct(DATA.cnn_holdout.primary.acc_all)}`],
  [fmt(M.params_trainable), `trainable weights<br>CNN ${fmt(M.cnn_params_trainable)} (${sgn(100 * (M.params_trainable / M.cnn_params_trainable - 1), 1)}%)`],
  [(1000 * gpuB2 / M.n).toFixed(2) + " ms", `per image on the GPU (batch 1,024)<br>${Math.round(gpuB2 / gpuCnn)}× the CNN's ${(1000 * gpuCnn / M.n).toFixed(3)} ms`],
].map(([v, l]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

// ---------------------------------------------------------------- 1 model card
(function card() {
  const e = DATA.export.models[0], h = M.hio_config;
  const iters = 3 * (h.n_hio1 + h.n_er1) + h.r2 * (h.n_hio2 + h.n_er2);
  const rows = [
    ["Name", "NeuroHIO B2, preset <code>v3_153k_pro</code>, Reader fine-tuned (adopted 2026-11-30)"],
    ["File", `<code>exports/second_proposal_model/${e.file}</code> · ${(DATA.sizes.b2 / 1e6).toFixed(2)} MB (CNN ${(DATA.sizes.cnn / 1e6).toFixed(2)} MB)`],
    ["SHA-256", `<code>${e.sha256}</code>`],
    ["Replaces", `<code>${e.replaces_sha256.slice(0, 16)}…</code> (same architecture, Reader weights before the fine-tune)`],
    ["Input → output", `${M.io.input} log-magnitude spectra → ${M.io.output} softmax over <b>${CL.join(" ")}</b>`],
    ["Weights", `${fmt(M.params_trainable)} trainable · ${fmt(M.params_total - M.params_trainable)} non-trainable (BatchNorm statistics and fixed physics kernels) · ${fmt(M.params_total)} total`],
    ["Pipeline", "Guesser CNN → Fixer (HIO + ER phase retrieval, 0 weights) → Reader (drawing encoder + spectrum encoder, two fit-score gates, softmax)"],
    ["Fixer settings", `round 1: 3 starts (M̂ and M̂ ± ${h.dm1}) × (${h.n_hio1} HIO + ${h.n_er1} ER); round 2: ${h.r2} starts (best + ${h.r2 - 1} fixed-seed random, M spread ±${h.dm2}) × (${h.n_hio2} HIO + ${h.n_er2} ER); β ${h.beta}, support box ${h.box}×${h.box} → <b>${fmt(iters)} iterations per image</b>`],
    ["Loading", "<code>import second_proposal_hio</code> (registers the Fixer layer), then <code>keras.models.load_model(path, compile=False)</code>"],
    ["Prediction path", "<code>predict_on_batch</code> at batch 1,024 (the reported numbers); <code>second_proposal_hio.predict_fn</code> wraps it"],
    ["Framework", `TensorFlow ${M.tf}, Keras ${M.keras}; measured on ${M.gpu}`],
    ["Seeds exported", DATA.export.models.map(r => `${r.seed}: <code>${r.file}</code>`).join("<br>")],
  ];
  $("#card").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
})();

// ---------------------------------------------------------------- 2 parameter budget
(function params() {
  const total = M.params_trainable, scale = Math.max(total, M.cnn_params_trainable);
  const bar = $("#pbar");
  PARTS.filter(p => p.tr > 0).forEach(p => {
    const d = document.createElement("div");
    d.style.background = p.color; d.style.flex = `0 0 ${100 * p.tr / scale}%`;
    tipOn(d, `<b>${p.name}</b><br>${fmt(p.tr)} weights (${pct(p.tr / total, 1)})<br><span class="n">${p.stage}</span>`);
    bar.appendChild(d);
  });
  $("#pbar-v").textContent = fmt(total);
  const c = document.createElement("div");
  c.style.background = "var(--s2)"; c.style.flex = `0 0 ${100 * M.cnn_params_trainable / scale}%`;
  tipOn(c, `<b>Submitted CNN</b><br>${fmt(M.cnn_params_trainable)} weights`);
  $("#cbar").appendChild(c); $("#cbar-v").textContent = fmt(M.cnn_params_trainable);
  $("#plegend").innerHTML = PARTS.filter(p => p.tr > 0).map(p => `<span><i style="background:${p.color}"></i>${p.name}</span>`).join("") +
    `<span><i style="background:var(--s2)"></i>CNN</span>`;
  const rows = PARTS.map(p => ({ cells: [`<span class="dot" style="background:${p.color}"></span>${p.name}`, p.stage, fmt(p.tr), p.tr ? pct(p.tr / total, 1) : "0%", fmt(p.nt)] }));
  rows.push({ cls: "hl", cells: ["<b>Total</b>", "", `<b>${fmt(total)}</b>`, "100%", fmt(M.params_total - total)] });
  table($("#ptable"), ["Part", "Role", "Trainable", "Share", "Non-trainable"], rows, { hcls: ["l", "l"], ccls: ["", "l mut"] });
  const reader = ["draw", "spec", "gates", "out"].reduce((s, k) => s + PARTS.find(p => p.k === k).tr, 0);
  $("#pnote").innerHTML = `The fine-tune retrained all ${fmt(reader)} Reader weights (${pct(reader / total, 0)} of the model) and added none. ` +
    `B2 has ${fmt(total - M.cnn_params_trainable)} more trainable weights than the CNN (${sgn(100 * (total / M.cnn_params_trainable - 1), 1)}%). ` +
    `The two teacher CNNs used in training (672,249 and 1,125,725 weights) are not part of the file.`;
})();

// ---------------------------------------------------------------- 3 layers
(function layers() {
  const el = $("#layers");
  const readerParts = new Set(["draw", "spec", "gates", "out"]);
  const partOf = k => PARTS.find(p => p.k === k);
  const maxChg = Math.max(...flat.map(r => headChange(r) || 0));
  function headChange(r) {
    if (!r.chg) return null;
    const v = [r.chg.kernel, r.chg.gamma, ...Object.values(r.chg)].find(x => x && x.tr);
    return v ? v.rel : null;
  }
  function render(filter, hideZero) {
    let html = `<thead><tr><th class="l">Layer</th><th class="l">Type</th><th class="l">Output</th><th>Trainable</th><th>Non-tr.</th><th>Fine-tune change</th></tr></thead><tbody>`;
    let lastStage = null, shown = 0, shownTr = 0, hidden = 0;
    M.layers.forEach((r, i) => {
      const stage = r.part === "guesser" ? "guesser" : r.part === "fixer" ? "fixer" : "reader";
      if (filter !== "all" && filter !== stage) return;
      if (stage !== lastStage) {
        const label = { guesser: "Stage 1 · Guesser (frozen during the fine-tune)", fixer: "Stage 2 · Fixer (HIO + ER, no weights)", reader: "Stage 3 · Reader (all weights fine-tuned)" }[stage];
        html += `<tr class="stagehead"><td colspan="6">${label}</td></tr>`; lastStage = stage;
      }
      if (r.depth === 0 && r.nested) return;  // the sub-model wrapper rows duplicate the stage header
      if (hideZero && !r.tr && !r.nested && r.part !== "fixer") { hidden++; return; }
      const p = partOf(r.part);
      const pad = 8 + 14 * Math.max(0, r.depth - 1);
      let chg = `<span class="mut">–</span>`;
      const hc = headChange(r);
      if (r.nested) chg = "";
      else if (r.part === "guesser" && (r.tr || r.nt)) chg = `<span class="chg frozen" data-i="${i}"><span class="v">0</span><span class="mut small">frozen</span></span>`;
      else if (hc !== null) chg = `<span class="chg" data-i="${i}"><span class="trk"><i style="width:0" data-w="${100 * hc / maxChg}"></i></span><span class="v">${(100 * hc).toFixed(1)}%</span></span>`;
      html += `<tr class="${r.nested ? "nested" : ""}"><td class="nm" style="padding-left:${pad}px"><span class="dot" style="background:${p ? p.color : "var(--line)"}"></span>${r.name}</td>` +
        `<td class="l">${r.type}</td><td class="l mono small">${r.shape === "?" ? "(32, 32)" : r.shape}</td><td>${r.tr ? fmt(r.tr) : "0"}</td><td>${r.nt ? fmt(r.nt) : "0"}</td><td>${chg}</td></tr>`;
      if (!r.nested) { shown++; shownTr += r.tr; }
    });
    el.innerHTML = html + "</tbody>";
    $$(".chg", el).forEach(c => {
      const r = M.layers[+c.dataset.i];
      tipOn(c, () => `<b>${r.name}</b> (${r.type})<br>` + (r.chg ? Object.entries(r.chg).map(([k, v]) => `${k}: ${(100 * v.rel).toFixed(2)}%${v.tr ? "" : " <span class='n'>(statistic)</span>"}`).join("<br>") : "") +
        (r.part === "guesser" ? "<br><span class='n'>Guesser weights are byte-identical to the pre-fine-tune file.</span>" : ""));
    });
    later(() => $$(".chg .trk i", el).forEach(i => { i.style.width = i.dataset.w + "%"; }));
    $("#lnote").innerHTML = `${shown} layers shown, ${fmt(shownTr)} trainable weights` + (hidden ? ` (${hidden} hidden: concatenations, pooling, flatten, and the fixed physics kernels such as <code>cep_c1</code> and <code>cls_rot180_c</code>, 1,024 constants each)` : "") + `. ` +
      `Largest change: the last layers of the Reader (dense_10 ${(100 * headChange(flat.find(r => r.name === "dense_10"))).toFixed(1)}%, probs ${(100 * headChange(flat.find(r => r.name === "probs"))).toFixed(1)}%). ` +
      `Small relative changes (2–8%) are typical for a short, low-learning-rate fine-tune: the Reader adjusts rather than relearns.`;
  }
  let f = "all";
  seg($("#lfilter"), v => { f = v; render(f, $("#lzero").checked); });
  $("#lzero").addEventListener("change", () => render(f, $("#lzero").checked));
  render(f, true);
})();

// ---------------------------------------------------------------- 4 recipe
(function recipe() {
  const t = DATA.seeds.map(r => r.train_seconds);
  const rows = [
    ["Trains", "Guesser (51,582)", "Reader (107,727)", "Reader (107,727)"],
    ["Frozen", "–", "Guesser; Fixer has no weights", "Guesser and Fixer"],
    ["Epochs", "100", "100", "<b>12</b>"],
    ["Optimizer", "AdamW, batch 128, EMA 0.995", "AdamW, batch 128, EMA 0.995", "AdamW, batch 128, EMA 0.995"],
    ["Learning rate", "peak 0.002; 5-epoch warm-up, cosine to 0", "peak 0.001; 5-epoch warm-up, cosine to 0", "cosine from 0.00015 (no warm-up)"],
    ["Weight decay", "0.0001", "0.0002", "0.0002 (not on bias, γ, β)"],
    ["Input drawings", "–", "75% clean redraws + fake fit score 0.002–0.006; 25% real Fixer output", "<b>real Fixer rebuilds + measured fit score</b>: 2 redraws per trusted training digit + 25% originals"],
    ["Target", "starting drawing and M", "0.55 × true label (smoothed 3%) + 0.45 × two teachers", "same as stage 2"],
    ["Training data", "trusted recovered digits", "non-junk, non-thin training images", "same as stage 2"],
    ["GPU time per seed", `${Math.round(Math.min(...t) / 60)}–${Math.round(Math.max(...t) / 60)} min for stages 1 + 2 together`, "", "not logged separately (short)"],
  ];
  table($("#recipe"), ["", "Stage 1 · Guesser", "Stage 2 · Reader", "Reader fine-tune (adopted)"],
    rows.map(r => ({ cells: r })), { hcls: ["l", "l", "l", "l"], ccls: ["l mut", "l", "l", "l"] });
})();

// ---------------------------------------------------------------- 5 validation
(function validation() {
  $("#v-nj").textContent = fmt(M.n_nj);
  const exp = Object.fromEntries(DATA.export.models.map(r => [r.seed, r]));
  const rows = [19, 20, 21].map((s, i) => {
    const m = M.seeds[String(s)], o = DATA.seeds_orig[i], c = DATA.cnn_seeds;
    return { cls: s === 19 ? "hl" : "", cells: [
      `seed ${s}${s === 19 ? " ★" : ""}`,
      `<b>${pct(m.correct / m.n)}</b> <span class="mut small">${fmt(m.correct)}</span>`, pct(m.correct_nj / m.n_nj),
      `${m.correct_junk}/${m.n_junk}`, m.fk_errors,
      `${fmt(exp[s].check_cpu.correct)}`,
      pct(o.acc_all), pct(c.acc_all[i]),
      `<span class="${m.correct / m.n > c.acc_all[i] ? "good" : "bad"}">${sgn(100 * (m.correct / m.n - c.acc_all[i]))}</span>`] };
  });
  const ms = [19, 20, 21].map(s => M.seeds[String(s)]);
  rows.push({ cls: "sub", cells: ["<b>mean</b>", `<b>${pct(mean(ms.map(m => m.correct / m.n)))}</b>`, pct(mean(ms.map(m => m.correct_nj / m.n_nj))),
    "", mean(ms.map(m => m.fk_errors)).toFixed(1), "", pct(mean(DATA.seeds_orig.map(o => o.acc_all))), pct(mean(DATA.cnn_seeds.acc_all)),
    `<b class="good">${sgn(DATA.delta_all.mean_pp)}</b>`] });
  table($("#valtab"), ["", "All (GPU)", "Non-junk", "Junk right", "f↔k", "CPU correct", "Before FT", "CNN", "B2 − CNN"], rows,
    { hcls: ["l", "b", "", "", "", "sep", "sep", "", ""], ccls: ["l", "", "", "", "", "sep", "sep", "", ""] });
  $("#valtab").classList.add("nw");

  // paired seed intervals
  const ci = $("#ci"), lo = -0.5, hi = 2.0, X = v => 100 * (v - lo) / (hi - lo);
  const line = (label, d, seedsB, seedsC) => {
    const seedD = seedsB.map((v, i) => 100 * (v - seedsC[i]));
    return `<div class="cirow"><span>${label}</span><div class="citrk"><div class="zero" style="left:${X(0)}%"></div>` +
      `<div class="rng" style="left:${X(d.lo_pp)}%;width:${X(d.hi_pp) - X(d.lo_pp)}%"></div>` +
      seedD.map((v, i) => `<div class="sd" style="left:${X(v)}%" data-t="seed ${19 + i}: ${sgn(v)} pt"></div>`).join("") +
      `<div class="pt" style="left:${X(d.mean_pp)}%"></div></div><span class="small"><b>${sgn(d.mean_pp)}</b> [${sgn(d.lo_pp)}, ${sgn(d.hi_pp)}]</span></div>`;
  };
  ci.innerHTML = line("all", DATA.delta_all, DATA.seeds.map(r => r.acc_all), DATA.cnn_seeds.acc_all) +
    line("non-junk", DATA.delta_nj, DATA.seeds.map(r => r.acc_nonjunk), DATA.cnn_seeds.acc_nonjunk) +
    `<div class="ciax"><span></span><div>${[-0.5, 0, 0.5, 1, 1.5].map(v => `<span style="left:${X(v)}%">${v === 0 ? "0" : sgn(v, 1)}</span>`).join("")}</div><span>points, 95% t interval</span></div>`;
  $$(".sd", ci).forEach(d => tipOn(d, d.dataset.t));
  const h = M.h2h_cnn;
  $("#h2h").innerHTML = `<div><b>${fmt(h.both_right)}</b>both right</div><div class="w"><b>${fmt(h.new_only)}</b>only B2 right</div>` +
    `<div class="l"><b>${fmt(h.other_only)}</b>only CNN right</div><div><b>${fmt(h.both_wrong)}</b>both wrong</div>`;
  const o = M.h2h_old;
  $("#valnote").innerHTML = `Against its own pre-fine-tune file (seed 19), the fine-tuned B2 changed ${o.labels_differ} labels: ${o.new_only} became right and ${o.other_only} became wrong ` +
    `(${fmt(M.old19.correct)} → ${fmt(S19.correct)}). On the three seeds together the fine-tune is a tie on ordinary validation images (88.04% → 88.01%); its gain is under shifted inputs (section 10). ` +
    `Junk images (about 10%) carry no learnable class, so the ceiling for any model is near 90%.`;
})();

// ---------------------------------------------------------------- 6 hold-out
(function holdout() {
  const p = HO.paired_vs_cnn, cpu = HO.device_runs.cpu, rep = HO.device_runs.gpu_repeat, c = DATA.cnn_holdout;
  const ci = a => `${(100 * a[0]).toFixed(2)}–${pct(a[1])}`;
  const rows = [
    { cls: "hl", cells: ["<b>B2, GPU batch 1,024 (primary)</b>", `<b>${fmt(HO.primary.correct)}</b>`, `<b>${pct(HO.primary.acc_all)}</b>`, ci(HO.primary.ci95_wilson),
      `<b>${pct(HO.secondary.nonjunk.acc_nonjunk)}</b>`, "–"] },
    { cells: ["B2, GPU repeat", fmt(rep.correct), pct(rep.acc_all), ci(rep.ci95_wilson), pct(rep.acc_nonjunk), rep.labels_differing_from_primary] },
    { cells: ["B2, CPU", fmt(cpu.correct), pct(cpu.acc_all), ci(cpu.ci95_wilson), pct(cpu.acc_nonjunk), cpu.labels_differing_from_primary] },
    { cells: ["CNN (scored 2026-11-22)", fmt(c.primary.correct), pct(c.primary.acc_all), ci(c.primary.ci95_wilson), pct(c.nonjunk.acc_nonjunk), ""] },
  ];
  table($("#hotab"), ["", "Correct", "Accuracy", "95% Wilson", "Non-junk", "Labels ≠ primary"], rows, { hcls: ["l"], ccls: ["l"] });
  $("#hotab").classList.add("nw");
  const d = HO.descriptive_only;
  $("#honote").innerHTML = `Paired with the CNN on the same images: B2 − CNN <b>${sgn(100 * p.all.b2_minus_cnn)} pt</b> [${sgn(100 * p.all.ci95_paired[0])}, ${sgn(100 * p.all.ci95_paired[1])}], ` +
    `exact McNemar p = ${p.all.mcnemar_exact_p.toFixed(3)} (${p.all.b2_only_correct} images only B2 right, ${p.all.cnn_only_correct} only the CNN). ` +
    `Non-junk: ${sgn(100 * p.nonjunk.b2_minus_cnn)} pt [${sgn(100 * p.nonjunk.ci95_paired[0])}, ${sgn(100 * p.nonjunk.ci95_paired[1])}], p = ${p.nonjunk.mcnemar_exact_p.toFixed(4)}. ` +
    `Test minus validation: ${sgn(100 * d.test_minus_validation_acc_all)} pt (all), ${sgn(100 * d.test_minus_validation_acc_nonjunk)} pt (non-junk). ` +
    `Junk share on the test part: ${pct(HO.secondary.junk_share, 1)}; B2 gets ${HO.secondary.junk.correct} of ${HO.secondary.junk.n} junk images right.`;
})();

// ---------------------------------------------------------------- 7 per class + confusion
(function perClass() {
  const lo = 0.8, X = v => 100 * Math.max(0, v - lo) / (1 - lo);
  function render(which) {
    const b = which === "val" ? S19.recall_nj : CL.map(c => HO.secondary.recall_nonjunk[c]);
    const c = which === "val" ? M.cnn.recall_nj : CL.map(k => DATA.cnn_holdout.recall_nonjunk[k]);
    $("#recall").innerHTML = CL.map((k, i) => `<div class="rc" data-i="${i}"><span class="cls">${k}</span><div class="trks">` +
      `<div class="trk"><i style="background:var(--s1);width:0" data-w="${X(b[i])}"></i></div><div class="trk"><i style="background:var(--s2);width:0" data-w="${X(c[i])}"></i></div></div>` +
      `<span class="vv"><b>${pct(b[i], 1)}</b> · ${pct(c[i], 1)}</span></div>`).join("") +
      `<div class="rcax"><span></span><div>${[0.8, 0.85, 0.9, 0.95].map(v => `<span style="left:${X(v)}%">${Math.round(100 * v)}%</span>`).join("")}</div><span>B2 · CNN</span></div>`;
    $$(".rc", $("#recall")).forEach(r => { const i = +r.dataset.i; tipOn(r, `<b>${CL[i]}</b><br>B2 ${pct(b[i])}<br>CNN ${pct(c[i])}<br>difference ${sgn(100 * (b[i] - c[i]))} pt`); });
    later(() => $$("#recall .trk i").forEach(i => { i.style.width = i.dataset.w + "%"; }));
  }
  seg($("#cset"), render); render("val");

  function cm(which) {
    const A = S19.confusion_nj, B = M.cnn.confusion_nj;
    const get = (t, p) => which === "b2" ? A[t][p] : which === "cnn" ? B[t][p] : A[t][p] - B[t][p];
    let max = 1;
    for (let t = 0; t < 9; t++) for (let p = 0; p < 9; p++) if (t !== p) max = Math.max(max, Math.abs(get(t, p)));
    let html = `<span class="h"></span>` + CL.map(k => `<span class="h">${k}</span>`).join("");
    for (let t = 0; t < 9; t++) {
      html += `<span class="h">${CL[t]}</span>`;
      for (let p = 0; p < 9; p++) {
        const v = get(t, p);
        if (t === p) { html += `<span class="c diag" data-t="${t}" data-p="${p}">${which === "diff" ? sgn(v, 0) : v}</span>`; continue; }
        const a = Math.abs(v) / max;
        const col = which === "diff" ? (v > 0 ? "var(--bad)" : "var(--good)") : "var(--seq1)";
        const bg = v === 0 ? "transparent" : `color-mix(in srgb, ${col} ${Math.round(12 + 70 * a)}%, transparent)`;
        const fg = a > 0.55 ? "var(--pagebg)" : "var(--fg)";
        html += `<span class="c" style="background:${bg};color:${v === 0 ? "var(--fg2)" : fg}" data-t="${t}" data-p="${p}">${v === 0 ? "·" : which === "diff" ? sgn(v, 0) : v}</span>`;
      }
    }
    $("#cm").innerHTML = html;
    $$("#cm span.c").forEach(s => {
      const t = +s.dataset.t, p = +s.dataset.p;
      tipOn(s, `true <b>${CL[t]}</b> → predicted <b>${CL[p]}</b><br>B2 ${A[t][p]} · CNN ${B[t][p]}`);
    });
    const offB = S19.n_nj - S19.correct_nj, offC = M.cnn.n_nj - M.cnn.correct_nj;
    $("#cmnote").innerHTML = which === "diff"
      ? "Red cells: B2 makes more of this mistake than the CNN; green: fewer. The diagonal shows the change in correct counts."
      : `Rows are the true letter, columns the prediction. ${which === "b2" ? `B2 makes ${offB} non-junk errors; ${S19.fk_errors} are f↔k (${pct(S19.fk_errors / offB, 0)})` : `The CNN makes ${offC} non-junk errors; ${M.cnn.fk_errors} are f↔k`}.`;
  }
  seg($("#cmset"), cm); cm("b2");
})();

// ---------------------------------------------------------------- 8 calibration
(function calib() {
  const W = 300, H = 260, L = 50, B = 30, T = 8, R = 8, lo = 0.3;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Reliability diagram" }, $("#rel"));
  const x = v => L + (W - L - R) * (v - lo) / (1 - lo), y = v => H - B - (H - B - T) * (v - lo) / (1 - lo);
  [0.4, 0.6, 0.8, 1].forEach(v => {
    svgEl("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "gridl" }, svg);
    svgText(svg, L - 6, y(v) + 4, Math.round(100 * v) + "%", { "text-anchor": "end" });
    svgText(svg, x(v), H - B + 16, Math.round(100 * v) + "%", { "text-anchor": "middle" });
  });
  svgText(svg, (L + W - R) / 2, H - 2, "confidence (top probability)", { "text-anchor": "middle" });
  svgText(svg, 9, (T + H - B) / 2, "accuracy", { "text-anchor": "middle", transform: `rotate(-90 9 ${(T + H - B) / 2})` });
  svgEl("line", { x1: x(lo), y1: y(lo), x2: x(1), y2: y(1), stroke: "var(--fg2)", "stroke-dasharray": "3 3", "stroke-width": 1 }, svg);
  [[M.cnn.reliability_nj, "var(--s2)", "CNN"], [S19.reliability_nj, "var(--s1)", "B2"]].forEach(([rows, col, name]) => {
    const pts = rows.filter(r => r.n >= 10 && r.conf >= lo);
    svgEl("path", { d: pts.map((r, i) => `${i ? "L" : "M"}${x(r.conf)},${y(Math.max(lo, r.acc))}`).join(""), class: "ln", stroke: col, fill: "none", "stroke-width": 2 }, svg);
    pts.forEach(r => {
      const g = svgEl("g", {}, svg);
      svgEl("circle", { cx: x(r.conf), cy: y(Math.max(lo, r.acc)), r: 9, fill: "transparent" }, g);
      svgEl("circle", { cx: x(r.conf), cy: y(Math.max(lo, r.acc)), r: 3.5, fill: col, stroke: "var(--cardc)", "stroke-width": 1.5 }, g);
      tipOn(g, `<b>${name}</b> · confidence ${pct(r.lo, 0)}–${pct(r.hi, 0)}<br>${fmt(r.n)} images<br>mean confidence ${pct(r.conf, 1)}<br>accuracy ${pct(r.acc, 1)}`);
    });
  });
  const k = $("#rel"); const key = document.createElement("div"); key.className = "key";
  key.innerHTML = `<span><i style="border-color:var(--s1)"></i>B2 fine-tuned</span><span><i style="border-color:var(--s2)"></i>CNN</span><span><i style="border-color:var(--fg2);border-top-style:dashed"></i>perfect calibration</span>`;
  k.appendChild(key);
  const rows = [
    ["ECE, non-junk", S19.ece_nj, M.cnn.ece_nj, M.old19.ece_nj, v => pct(v), true],
    ["ECE, all images", S19.ece_all, M.cnn.ece_all, M.old19.ece_all, v => pct(v), true],
    ["NLL, non-junk", S19.nll_nj, M.cnn.nll_nj, M.old19.nll_nj, v => v.toFixed(3), true],
    ["Top-2 accuracy, non-junk", S19.top2_nj, M.cnn.top2_nj, M.old19.top2_nj, v => pct(v), false],
    ["Mean confidence when right", S19.conf_right_nj, M.cnn.conf_right_nj, M.old19.conf_right_nj, v => pct(v, 1), null],
    ["Mean confidence when wrong", S19.conf_wrong_nj, M.cnn.conf_wrong_nj, M.old19.conf_wrong_nj, v => pct(v, 1), null],
    ["Mean confidence on junk", S19.conf_junk, M.cnn.conf_junk, M.old19.conf_junk, v => pct(v, 1), null],
  ];
  table($("#caltab"), ["", "B2", "CNN", "B2 before"], rows.map(([n, b, c, o, f, low]) => ({ cells: [n,
    `<b class="${low === null ? "" : (low ? b < c : b > c) ? "good" : "bad"}">${f(b)}</b>`, f(c), `<span class="mut">${f(o)}</span>`] })), { hcls: ["l"], ccls: ["l"] });
})();

// ---------------------------------------------------------------- 9 stress test
(function stress() {
  $("#st-n").textContent = fmt(DATA.shift_n);
  const lo = 0.6, X = v => 100 * (v - lo) / (1 - lo);
  let html = "", fam = null, wins = 0, winsOld = 0;
  DATA.shift.forEach((c, i) => {
    if (c.family !== fam) { fam = c.family; html += `<div class="fam">${fam}</div>`; }
    const vals = [c.cnn, c.b2_orig, c.b2];
    if (c.b2 > c.cnn) wins++;
    if (c.b2_orig > c.cnn) winsOld++;
    const a = Math.min(...vals), b = Math.max(...vals);
    html += `<div class="sr" data-i="${i}"><span class="nm">${c.name}</span><div class="trk"><div class="ln" style="left:${X(a)}%;width:${X(b) - X(a)}%"></div>` +
      `<div class="d" style="left:${X(c.cnn)}%;background:var(--s2)"></div><div class="d o" style="left:${X(c.b2_orig)}%"></div>` +
      `<div class="d" style="left:${X(c.b2)}%;background:var(--s1)"></div></div>` +
      `<span class="vv"><b>${pct(c.b2, 1)}</b> · ${pct(c.cnn, 1)}</span></div>`;
  });
  html += `<div class="srax"><span></span><div>${[0.6, 0.7, 0.8, 0.9].map(v => `<span style="left:${X(v)}%">${Math.round(100 * v)}%</span>`).join("")}</div><span>B2 · CNN</span></div>`;
  $("#stress").innerHTML = html;
  $$(".sr").forEach(r => {
    const c = DATA.shift[+r.dataset.i];
    tipOn(r, `<b>${c.name}</b><br>B2 fine-tuned ${pct(c.b2)}<br>B2 before ${pct(c.b2_orig)} <span class="n">(${sgn(100 * (c.b2 - c.b2_orig))} pt)</span><br>CNN ${pct(c.cnn)}<br>B2 − CNN ${sgn(100 * (c.b2 - c.cnn))} pt`);
  });
  const n05 = DATA.shift.find(c => /0\.05/.test(c.name));
  $("#stnote").innerHTML = `The fine-tuned B2 beats the CNN on <b>${wins} of ${DATA.shift.length}</b> conditions (${winsOld} before the fine-tune). ` +
    `Its one clear weakness is strong noise: σ 0.05 gives ${pct(n05.b2, 1)} against the CNN's ${pct(n05.cnn, 1)}, up from ${pct(n05.b2_orig, 1)} before the fine-tune. ` +
    `Noise corrupts the spectrum the Fixer must match, so the rebuild degrades; the CNN reads the spectrum directly.`;
})();

// ---------------------------------------------------------------- 10 speed
(function speed() {
  $("#sp-gpu").textContent = M.gpu; $("#sp-thr").textContent = M.cpu.threads;
  const gb = M.speed_gpu_b2, gc = M.speed_gpu_cnn, cb = M.cpu.b2.speed, cc = M.cpu.cnn.speed;
  const s = v => v >= 1 ? v.toFixed(2) + " s" : (1000 * v).toFixed(v < 1e-4 ? 3 : v < 0.01 ? 2 : 1) + " ms";
  const r = (a, b) => `${(a / b).toFixed(a / b >= 10 ? 0 : 1)}×`;
  const rows = [
    ["Load the file", s(gb.load_s), s(gc.load_s), r(gb.load_s, gc.load_s), s(cb.load_s), s(cc.load_s), r(cb.load_s, cc.load_s)],
    ["First call (graph build)", s(gb.first_call_s), s(gc.first_call_s), r(gb.first_call_s, gc.first_call_s), "", "", ""],
    ["Full pass, 4,500 images", s(gpuB2), s(gpuCnn), r(gpuB2, gpuCnn), s(cpuB2), s(cpuCnn), r(cpuB2, cpuCnn)],
    ["Per image in that pass", s(gpuB2 / M.n), s(gpuCnn / M.n), "", s(cpuB2 / M.n), s(cpuCnn / M.n), ""],
    ["Images per second", fmt(M.n / gpuB2), fmt(M.n / gpuCnn), "", fmt(M.n / cpuB2), fmt(M.n / cpuCnn), ""],
    ["One image alone (latency)", s(oneB2), s(oneCnn), r(oneB2, oneCnn), s(median(cb.one_image_s)), s(median(cc.one_image_s)), r(median(cb.one_image_s), median(cc.one_image_s))],
    ["File size", (DATA.sizes.b2 / 1e6).toFixed(2) + " MB", (DATA.sizes.cnn / 1e6).toFixed(2) + " MB", r(DATA.sizes.b2, DATA.sizes.cnn), "", "", ""],
  ];
  table($("#speed"), ["", "B2 GPU", "CNN GPU", "ratio", "B2 CPU", "CNN CPU", "ratio"], rows.map(c => ({ cells: c })),
    { hcls: ["l", "sep b", "", "", "sep b", "", ""], ccls: ["l", "sep b", "", "mut", "sep b", "", "mut"] });
  $("#spnote").innerHTML = `Almost all of B2's time is the Fixer: ${fmt(3 * (M.hio_config.n_hio1 + M.hio_config.n_er1) + M.hio_config.r2 * (M.hio_config.n_hio2 + M.hio_config.n_er2))} FFT round trips per image, each one a 32×32 FFT and its inverse. ` +
    `The fine-tune did not change speed: it changed weight values only. The rubric ranks efficiency mainly by trainable weights, where B2 is within 1.1% of the CNN.`;
})();

// ---------------------------------------------------------------- 11 repeatability
(function repeat() {
  const rows = M.repeat.map(r => ({ cls: /reference/.test(r.mode) ? "hl" : "", cells: [r.mode, fmt(r.correct), pct(r.correct / M.n), r.differ] }));
  rows.push({ cells: [`CPU, batch 1,024 (${M.cpu.threads} threads)`, fmt(M.cpu.b2.correct), pct(M.cpu.b2.correct / M.n), M.cpu.b2.differ_from_gpu] });
  rows.push({ cls: "sub", cells: ["CNN on CPU (for contrast)", fmt(M.cpu.cnn.correct), pct(M.cpu.cnn.correct / M.n), M.cpu.cnn.differ_from_gpu] });
  table($("#reptab"), ["Seed 19, validation", "Correct", "Accuracy", "Labels differ from reference"], rows, { hcls: ["l"], ccls: ["l"] });
})();

// ---------------------------------------------------------------- 12 options
(function options() {
  $("#op-n").textContent = fmt(DATA.stress_n);
  const names = {
    baseline: "Original B2 (no fine-tune)", control: "Control: 12 more epochs, original inputs", output: "Final softmax only",
    gates_output: "Softmax + two gates", branch: "New 177-weight reliability gate", measured_error_only: "Full Reader, measured error only",
    measured_image_only: "Full Reader, reconstruction only", measured: "Full Reader, reconstruction + measured error", half: "Halfway weight average",
  };
  const order = ["baseline", "control", "output", "gates_output", "branch", "half", "measured_error_only", "measured_image_only", "measured"];
  const O = DATA.options;
  const cell = (v, d) => `${v.toFixed(2)}%${d ? ` <span class="small ${d > 0.3 ? "good" : d < -0.3 ? "bad" : "mut"}">${sgn(d)}</span>` : ""}`;
  table($("#opttab"), ["Option", "Validation", "Non-junk", "f↔k (mean)", "Noise σ 0.05", "Geometry ×2"], order.map(k => ({
    cls: k === "measured" ? "hl" : "",
    cells: [k === "measured" ? `<b>${names[k]}</b> <span class="small mut">adopted</span>` : names[k], cell(O[k].val, O[k].val_d), O[k].nj.toFixed(2) + "%",
      mean(O[k].fk).toFixed(1), cell(O[k].n05, O[k].n05_d), cell(O[k].geo, O[k].geo_d)] })), { hcls: ["l"], ccls: ["l"] });
  $$("#opttab td:not(:first-child)").forEach(td => { td.style.whiteSpace = "nowrap"; });
})();
