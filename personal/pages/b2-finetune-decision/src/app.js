"use strict";
// ---------------------------------------------------------------- basics
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const sgn = (v, d = 2) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SVGNS = "http://www.w3.org/2000/svg";
const A = DATA.options.arms, P = DATA.parts, mean = a => a.reduce((s, v) => s + v, 0) / a.length;

// Theme: inside T3 the frame provides --foreground etc.; opened as a file the page styles itself.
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
function tween(el, from, to, ms = 650) {
  if (reduced || from === to) { el.textContent = fmt(to); return; }
  const t0 = performance.now();
  const step = t => { const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(from + (to - from) * e); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}
function onVisible(el, fn) {
  if (!("IntersectionObserver" in window)) { fn(); return; }
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); } }, { threshold: .3 });
  io.observe(el);
}

// ---------------------------------------------------------------- options and parts
const READER = ["draw", "spec", "gates", "out"];
const OPTS = [
  { k: "baseline", name: "Original B2", short: "Original", group: "Reference", trained: [], img: "na", err: "na",
    what: "The exported checkpoint, with no fine-tune." },
  { k: "control", name: "Control fine-tune", short: "Control", group: "Reference", trained: READER, img: "redraw", err: "sim",
    what: "Same 12-epoch recipe as the adopted option, but with the original inputs: a clean redraw and a random error. It shows what extra epochs alone do." },
  { k: "output", name: "Final softmax only", short: "Softmax only", group: "Last layer only", trained: ["out"], img: "hio", err: "meas",
    what: "Retrains only the last Dense(3,330→9) layer on real reconstructions and measured errors." },
  { k: "gates_output", name: "Softmax + two gates", short: "Softmax + gates", group: "Last layer only", trained: ["gates", "out"], img: "hio", err: "meas",
    what: "Retrains the last layer and the two error gates (6 extra weights) on real reconstructions and measured errors." },
  { k: "branch", name: "New reliability gate", short: "New gate", group: "Last layer only", trained: [], added: ["rel"], img: "hio", err: "meas",
    what: "Keeps every existing layer frozen and adds a 177-weight gate that learns when to trust the drawing branch over the spectrum branch." },
  { k: "measured_error_only", name: "Full Reader, measured error only", short: "Measured error", group: "Full Reader", trained: READER, img: "redraw", err: "meas",
    what: "Retrains the whole Reader with clean redraws, paired with the error HIO actually measures." },
  { k: "measured_image_only", name: "Full Reader, reconstruction only", short: "Reconstruction", group: "Full Reader", trained: READER, img: "hio", err: "sim",
    what: "Retrains the whole Reader on real HIO reconstructions, paired with a random error." },
  { k: "measured", name: "Full Reader, reconstruction + measured error", short: "Recommended", group: "Full Reader", trained: READER, img: "hio", err: "meas", rec: true,
    what: "Retrains the whole Reader on exactly what it sees at test time: the HIO reconstruction and its measured error. <b>Recommended.</b>" },
  { k: "half", name: "Halfway weight average", short: "Halfway", group: "Other", trained: [], avg: READER, img: "avg", err: "avg",
    what: "No training: every Reader weight is set halfway between the original and the recommended fine-tune." },
];
const OPT = Object.fromEntries(OPTS.map(o => [o.k, o]));
const PARTS = {
  guess: { name: "Guesser (stage 1)", w: P.guesser, role: "A small CNN that draws a rough first guess <code>s0</code> of the digit and estimates the lost brightness M from the spectrum and six physics maps." },
  hio: { name: "HIO Fixer (stage 2)", w: 0, role: "Fienup's hybrid input-output loop (1,290 iterations over several starts) sharpens the guess until its spectrum matches the input. It outputs the reconstruction and its fit error <i>e</i>." },
  draw: { name: "Drawing encoder", w: P.draw, role: "A Conv–BN–swish stack with squeeze-excite. It reads the reconstruction and its 180° turn and combines both (mean and |difference|), so the turn does not matter. It outputs 2,560 features." },
  spec: { name: "Spectrum encoder", w: P.spec, role: "A Conv–BN–swish stack on the spectrum plus its physics maps. It outputs 768 features." },
  errf: { name: "Error features", w: 0, role: "softsign(50·e) and softsign(150·e): two fixed squashings of the HIO fit error. Nothing here is learned." },
  gates: { name: "Two gates", w: P.gates, role: "Each gate is a Dense(2→1, sigmoid) on the error features. One scales the 2,560 drawing features and the other scales the 768 spectrum features." },
  out: { name: "Final softmax", w: P.out, role: "Dense(3,330→9) plus softmax over the gated drawing features, the gated spectrum features and the two error features. It outputs the nine class probabilities." },
  rel: { name: "Reliability gate (new)", w: 177, role: "Splits the softmax into drawing and spectrum votes, then a small Dense(20→8→1, tanh) learns how far to shift between them. It starts at zero, so before training it reproduces B2 exactly." },
};
function partState(o, p) {
  if (p === "rel") return (o.added || []).includes("rel") ? "new" : "hidden";
  if ((o.avg || []).includes(p)) return "avg";
  if (o.trained.includes(p)) return "trained";
  return "frozen";
}
const stateWord = { trained: "retrained", frozen: "frozen", avg: "averaged", new: "new · trained", hidden: "" };
const retrained = o => o.trained.reduce((s, p) => s + PARTS[p].w, 0) + (o.added ? 177 : 0) + (o.avg ? o.avg.reduce((s, p) => s + PARTS[p].w, 0) : 0);

const state = { opt: "measured", part: "draw" };
const listeners = [];
function setOpt(k) { state.opt = k; listeners.forEach(f => f()); }

// ---------------------------------------------------------------- tile count-up
$$(".cu").forEach(el => onVisible(el, () => tween(el, 0, +el.dataset.to, 1100)));

// ---------------------------------------------------------------- architecture
(function arch() {
  const svg = $("#arch");
  const defs = svgEl("defs", {}, svg);
  const mk = svgEl("marker", { id: "ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
  svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--fg2)" }, mk);

  svgEl("rect", { class: "frame", x: 352, y: 4, width: 402, height: 320, rx: 10 }, svg);
  svgText(svg, 364, 18, "Stage 3 · Reader", { class: "frame-t" });
  svgText(svg, 104, 18, "Stages 1–2", { class: "frame-t" });

  const edges = [
    ["M84,152 H94 V61 H104", 1], ["M214,61 H232", 1], ["M338,52 H372", 1], ["M296,94 V272 H372", 1], ["M84,165 H372", 1],
    ["M520,61 H620 V120 H646", 0], ["M520,165 H646", 0], ["M520,272 H548", 0], ["M587,242 V67", 0], ["M446,302 V316 H636 V196 H646", 0],
  ];
  const eg = svgEl("g", {}, svg);
  edges.forEach(([d, input]) => svgEl("path", { d, class: "edge" + (input ? " flow in" : " flow"), "marker-end": "url(#ah)" }, eg));
  const relEdge = svgEl("path", { d: "M695,208 V242", class: "edge flow", "stroke-dasharray": "3 3", "marker-end": "url(#ah)" }, eg);
  [[587, 165], [587, 61]].forEach(([x, y]) => { svgEl("circle", { cx: x, cy: y, r: 7, class: "mul" }, svg); svgText(svg, x, y + 4, "×", { "text-anchor": "middle", style: "font-size:12px;font-weight:700" }); });
  svgText(svg, 695, 84, "9 class probabilities", { "text-anchor": "middle", class: "w" });
  svgText(svg, 289, 120, "drawing + error", { "text-anchor": "end", class: "w" });
  svgText(svg, 230, 158, "spectrum", { "text-anchor": "middle", class: "w" });
  const labImg = svgText(svg, 372, 113, "", { class: "elab" });
  const labErr = svgText(svg, 372, 232, "", { class: "elab" });

  const B = {
    spec_in: [8, 139, 76, 52, "Spectrum", "input 32×32", null],
    guess: [104, 28, 110, 66], hio: [232, 28, 106, 66], draw: [372, 28, 148, 66], spec: [372, 132, 148, 66],
    errf: [372, 242, 148, 60], gates: [548, 242, 78, 60], out: [646, 92, 98, 116], rel: [646, 242, 98, 60],
  };
  const blocks = {};
  for (const [k, [x, y, w, h, t1, t2]] of Object.entries(B)) {
    const g = svgEl("g", { class: "blk", tabindex: k === "spec_in" ? -1 : 0, role: "button" }, svg);
    svgEl("rect", { class: "bx", x, y, width: w, height: h, rx: 7 }, g);
    if (k === "spec_in") { svgText(g, x + 8, y + 21, t1, { class: "t" }); svgText(g, x + 8, y + 37, t2, { class: "w" }); g.style.cursor = "default"; continue; }
    const pinfo = PARTS[k];
    const title = { guess: "Guesser", hio: "HIO Fixer", draw: "Drawing encoder", spec: "Spectrum encoder", errf: "Error features", gates: "Two gates", out: "Final softmax", rel: "New gate" }[k];
    svgText(g, x + 9, y + 20, title, { class: "t" });
    svgText(g, x + 9, y + 35, fmt(pinfo.w) + " w", { class: "w" });
    const st = svgText(g, x + 9, y + h - 9, "", { class: "st" });
    blocks[k] = { g, st };
    g.addEventListener("click", () => { state.part = k; render(); });
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); state.part = k; render(); } });
    tipOn(g, () => `<b>${pinfo.name}</b><br><span class="n">${fmt(pinfo.w)} weights · ${stateWord[partState(OPT[state.opt], k)] || "not in this option"}</span>`);
  }

  // option chips
  const chips = $("#opt-chips");
  chips.innerHTML = OPTS.map(o => `<button data-v="${o.k}" class="${o.rec ? "rec" : ""}" aria-pressed="false">${o.short}</button>`).join("");
  chips.addEventListener("click", e => { const b = e.target.closest("button"); if (b) setOpt(b.dataset.v); });

  // share bar
  const bar = $("#sharebar");
  const segs = ["guess", "draw", "spec", "gates", "out", "rel"].map(k => {
    const d = document.createElement("div"); d.dataset.k = k; d.style.flexGrow = PARTS[k].w; bar.appendChild(d);
    tipOn(d, () => `<b>${PARTS[k].name}</b><br><span class="n">${fmt(PARTS[k].w)} weights, ${(100 * PARTS[k].w / P.total).toFixed(1)}% of B2</span>`);
    return d;
  });
  const colorOf = s => ({ trained: "var(--tr)", avg: "var(--avg)", new: "var(--nw)", frozen: "var(--line)", hidden: "transparent" }[s]);

  const LAB = {
    img: { hio: ["trained on: HIO reconstruction ✓", "ok"], redraw: ["trained on: clean redraw ✗", "bad"], na: ["original training only", "na"], avg: ["weights averaged, no new data", "na"] },
    err: { meas: ["trained on: measured error ✓", "ok"], sim: ["trained on: random 0.002–0.006 ✗", "bad"], na: ["original training only", "na"], avg: ["weights averaged, no new data", "na"] },
  };
  let shown = retrained(OPT[state.opt]);
  function render() {
    const o = OPT[state.opt];
    $$("button", chips).forEach(b => b.setAttribute("aria-pressed", b.dataset.v === o.k));
    for (const [k, { g, st }] of Object.entries(blocks)) {
      const s = partState(o, k);
      g.setAttribute("class", `blk ${s}${state.part === k ? " sel" : ""}`);
      st.textContent = k === "errf" || k === "hio" ? "fixed rule" : stateWord[s];
    }
    relEdge.style.opacity = o.added ? 1 : 0;
    const [ti, ci] = LAB.img[o.img], [te, ce] = LAB.err[o.err];
    labImg.textContent = ti; labImg.setAttribute("class", "elab " + ci);
    labErr.textContent = te; labErr.setAttribute("class", "elab " + ce);
    const n = retrained(o);
    tween($("#w-count"), shown, n); shown = n;
    $("#w-share").textContent = n ? `${(100 * n / P.total).toFixed(1)}% of B2${o.added ? " (new)" : ""}` : "nothing changes";
    segs.forEach(d => { const s = partState(o, d.dataset.k); d.style.background = colorOf(s); d.style.flexGrow = s === "hidden" ? 0 : PARTS[d.dataset.k].w; });
    // detail card
    const p = PARTS[state.part], s = partState(o, state.part);
    const a = A[o.k];
    const doing = state.part === "hio" || state.part === "errf" ? "A fixed rule with no weights, so no option changes it."
      : state.part === "guess" ? "Frozen in every option. The fine-tunes only change what happens after HIO."
      : s === "trained" ? `Retrained in <b>${o.name}</b>.` : s === "avg" ? `Set halfway between the original and the recommended weights in <b>${o.name}</b>.`
      : s === "new" ? `Added and trained in <b>${o.name}</b>.` : s === "hidden" ? `Not part of <b>${o.name}</b>; only the "New gate" option adds it.` : `Frozen in <b>${o.name}</b>.`;
    const card = $("#arch-card");
    card.innerHTML = `<div class="h">${p.name} <span class="mut small">· ${fmt(p.w)} weights</span></div><div class="small">${p.role}</div>
      <div class="small" style="margin-top:4px">${doing}</div>
      <div class="kv"><span>Option: <b>${o.name}</b></span><span>noise σ .05 <b>${a.noise05.accuracy_pct.toFixed(2)}%</b> (${sgn(a.noise05.delta_pp)})</span>
      <span>ordinary <b>${a.val.accuracy_pct.toFixed(2)}%</b> (${sgn(a.val.delta_pp)})</span></div><div class="small mut" style="margin-top:4px">${o.what}</div>`;
    card.style.animation = "none"; void card.offsetWidth; card.style.animation = "";
  }
  listeners.push(render);
  render();
})();

// ---------------------------------------------------------------- gate clue chart
(function gates() {
  const svg = $("#gate-svg");
  const E = [0.002, 0.006, 0.02, 0.05, 0.10];
  const S = { 19: [.87, .89, .91, .92, .92], 20: [.88, .90, .92, .92, .92], 21: [.81, .79, .77, .76, .75] };
  const col = { 19: "#2a78d6", 20: "#e87ba4", 21: "#eb6834" };
  const x = e => 40 + (Math.log(e) - Math.log(0.002)) / (Math.log(0.1) - Math.log(0.002)) * 250, y = g => 108 - (g - .72) / (.95 - .72) * 96;
  [.75, .8, .85, .9, .95].forEach(g => { svgEl("line", { x1: 40, x2: 290, y1: y(g), y2: y(g), class: "gl" }, svg); svgText(svg, 34, y(g) + 3, g.toFixed(2), { "text-anchor": "end", style: "font-size:9.5px" }); });
  E.forEach(e => svgText(svg, x(e), 124, String(e), { "text-anchor": "middle", style: "font-size:9.5px" }));
  for (const [s, v] of Object.entries(S)) {
    const g = svgEl("g", { class: "seed" }, svg);
    const ln = svgEl("path", { class: "ln", stroke: col[s], d: v.map((gv, i) => (i ? "L" : "M") + x(E[i]) + "," + y(gv)).join(" ") }, g);
    if (!reduced) { const L = 300; ln.style.strokeDasharray = L; ln.style.strokeDashoffset = L; onVisible(svg, () => { ln.style.transition = "stroke-dashoffset 1.2s ease"; ln.style.strokeDashoffset = 0; }); }
    v.forEach((gv, i) => svgEl("circle", { cx: x(E[i]), cy: y(gv), r: 3, fill: col[s] }, g));
    svgText(g, 297, y(v[4]) + ({ 19: -4, 20: 9, 21: 3 })[s], "seed " + s, { style: `font-size:10px;fill:${col[s]};font-weight:600` });
    tipOn(g, `<b>Seed ${s}</b>, drawing gate<br>${v.map((gv, i) => `e = ${E[i]}: <b>${gv.toFixed(2)}</b>`).join("<br>")}`);
  }
})();

// ---------------------------------------------------------------- lanes: none needed beyond CSS

// ---------------------------------------------------------------- options chart
const METRICS = {
  val: { lab: "Ordinary validation", unit: "pt", n: 4500, desc: "All 4,500 validation images. Change in accuracy from original B2 (88.06%)." },
  nonjunk: { lab: "Non-junk", unit: "pt", n: 4031, desc: "The 4,031 non-junk validation images. Change in accuracy from original B2 (96.97%). No intervals were computed for this column." },
  noise02: { lab: "Noise σ .02", unit: "pt", n: 1024, desc: "1,024 training-domain digits with mild Gaussian noise added before the spectrum is computed. Original B2 scores 93.98%." },
  noise05: { lab: "Noise σ .05", unit: "pt", n: 1024, desc: "The same 1,024 digits with strong noise (σ 0.05). Original B2 scores 76.46%. Here the options differ most." },
  geometry: { lab: "Geometry ×2", unit: "pt", n: 1024, desc: "The same 1,024 digits with twice the usual rotation, shear, scale, aspect and elastic distortion. Original B2 scores 83.46%." },
  fk: { lab: "f↔k errors", unit: "", n: 4031, lower: true, desc: "Mean number of f/k mix-ups per seed on the 4,031 non-junk images (original 47.0). Lower is better. No intervals were computed for this column." },
};
function metric(k, m) {
  const a = A[k], b = A.baseline;
  if (m === "nonjunk") return { v: a.nonjunk_accuracy_pct, d: a.nonjunk_accuracy_pct - b.nonjunk_accuracy_pct, ci: null, seeds: a.nonjunk_correct, base: b.nonjunk_correct };
  if (m === "fk") return { v: mean(a.nonjunk_fk_errors), d: mean(a.nonjunk_fk_errors) - mean(b.nonjunk_fk_errors), ci: null, seeds: a.nonjunk_fk_errors, base: b.nonjunk_fk_errors };
  const r = a[m];
  return { v: r.accuracy_pct, d: r.delta_pp, ci: k === "baseline" ? null : r.interval_pp, seeds: r.correct, base: b[m].correct, gains: r.gains, losses: r.losses };
}
function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  const st = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p, out = [];
  for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) out.push(+t.toFixed(6));
  return out;
}
(function options() {
  const box = $("#opts");
  let html = "", group = "";
  for (const o of OPTS) {
    if (o.group !== group) { group = o.group; html += `<div class="og">${group}</div>`; }
    html += `<div class="orow" data-k="${o.k}" tabindex="0" role="button"><div class="nm">${o.rec ? '<span class="star">★ </span>' : ""}${o.name}<small>${fmt(retrained(o))} weights ${o.avg ? "averaged" : o.added ? "added" : "retrained"}</small></div>
      <div class="trk"><div class="zero"></div><div class="bar"></div><div class="wh"></div><div class="dot"></div></div><div class="vv"></div></div>`;
  }
  box.innerHTML = html;
  const rows = $$(".orow", box);
  let m = "noise05";
  rows.forEach(r => {
    r.addEventListener("click", () => { setOpt(r.dataset.k); });
    r.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setOpt(r.dataset.k); } });
    tipOn(r, () => {
      const k = r.dataset.k, x = metric(k, m), M = METRICS[m];
      const unit = m === "fk" ? " f↔k errors" : ` / ${fmt(M.n)} correct`;
      return `<b>${OPT[k].name}</b> · ${M.lab}<br>` + DATA.options.seeds.map((s, i) => {
        const dd = x.seeds[i] - x.base[i];
        const gl = x.gains && k !== "baseline" ? ` <span class="n">(fixed ${x.gains[i]}, broke ${x.losses[i]})</span>` : "";
        return `seed ${s}: <b>${fmt(x.seeds[i])}</b>${unit} ${k === "baseline" ? "" : `(${dd >= 0 ? "+" : "−"}${Math.abs(dd)})`}${gl}`;
      }).join("<br>");
    });
  });
  function draw() {
    const M = METRICS[m], vals = OPTS.map(o => metric(o.k, m));
    let lo = Math.min(0, ...vals.map(v => v.ci ? v.ci[0] : v.d)), hi = Math.max(0, ...vals.map(v => v.ci ? v.ci[1] : v.d));
    const pad = (hi - lo) * .08 || .5; lo -= pad; hi += pad;
    const X = v => (100 * (v - lo) / (hi - lo)) + "%";
    rows.forEach((r, i) => {
      const v = vals[i], good = M.lower ? v.d < 0 : v.d > 0;
      const sig = v.ci ? (v.ci[0] > 0 || v.ci[1] < 0) : false;
      const c = OPTS[i].k === "baseline" ? "var(--fg)" : sig ? (good ? "var(--good)" : "var(--bad)") : "var(--fz)";
      $(".zero", r).style.left = X(0);
      const bar = $(".bar", r); bar.style.left = X(Math.min(0, v.d)); bar.style.width = `calc(${X(Math.max(0, v.d))} - ${X(Math.min(0, v.d))})`; bar.style.background = c;
      const wh = $(".wh", r);
      if (v.ci) { wh.style.opacity = 1; wh.style.left = X(v.ci[0]); wh.style.width = `calc(${X(v.ci[1])} - ${X(v.ci[0])})`; } else { wh.style.opacity = 0; wh.style.width = 0; wh.style.left = X(v.d); }
      const dot = $(".dot", r); dot.style.left = X(v.d); dot.style.background = c;
      const main = m === "fk" ? v.v.toFixed(1) : v.v.toFixed(2) + "%";
      $(".vv", r).innerHTML = `${main}<small>${OPTS[i].k === "baseline" ? "reference" : (m === "fk" ? sgn(v.d, 1) : sgn(v.d) + " pt")}</small>`;
    });
    $("#m-desc").textContent = M.desc;
    $("#opts-axis").innerHTML = niceTicks(lo, hi).map(t => `<span style="left:${X(t)}">${t > 0 ? "+" : ""}${t}${m === "fk" ? "" : ""}</span>`).join("");
    $("#opts-unit").textContent = m === "fk" ? "change in errors" : "change, pt";
  }
  seg($("#m-seg"), v => { m = v; draw(); });
  listeners.push(() => rows.forEach(r => r.classList.toggle("sel", r.dataset.k === state.opt)));
  rows.forEach(r => r.classList.toggle("sel", r.dataset.k === state.opt));
  draw();
})();
$("#opts-axis").parentElement.style.marginTop = "6px";

// ---------------------------------------------------------------- 2x2 grid
(function grid() {
  const cells = { "redraw|sim": "control", "redraw|meas": "measured_error_only", "hio|sim": "measured_image_only", "hio|meas": "measured" };
  const el = $("#grid2");
  let m = "noise05";
  function draw() {
    const d = k => A[k][m].delta_pp, ci = k => A[k][m].interval_pp;
    const all = Object.values(cells).map(d), mx = Math.max(...all.map(Math.abs), .01);
    const best = Object.values(cells).reduce((a, b) => d(a) >= d(b) ? a : b);
    const cell = (img, err) => {
      const k = cells[img + "|" + err], v = d(k), f = Math.max(0, v) / mx;
      return `<div class="c${state.opt === k ? " sel" : ""}" data-k="${k}" role="button" tabindex="0" style="background:color-mix(in srgb, var(--tr) ${Math.round(6 + 44 * f)}%, var(--cardc))">
        <b>${sgn(v)} pt</b><small>${A[k][m].accuracy_pct.toFixed(2)}% · [${sgn(ci(k)[0])}, ${sgn(ci(k)[1])}]</small>${k === "measured" ? '<div class="rk">★ adopted</div>' : k === best ? '<div class="rk">highest</div>' : ""}</div>`;
    };
    el.innerHTML = `<div></div><div class="h">random error<br>0.002–0.006</div><div class="h">measured<br>HIO error</div>
      <div class="h">clean<br>redraw</div>${cell("redraw", "sim")}${cell("redraw", "meas")}
      <div class="h">HIO recon&shy;struction</div>${cell("hio", "sim")}${cell("hio", "meas")}`;
    $$(".c", el).forEach(c => { c.onclick = () => setOpt(c.dataset.k); c.onkeydown = e => { if (e.key === "Enter") setOpt(c.dataset.k); }; });
    const rowEff = (d(cells["hio|sim"]) + d(cells["hio|meas"]) - d(cells["redraw|sim"]) - d(cells["redraw|meas"])) / 2;
    const colEff = (d(cells["redraw|meas"]) + d(cells["hio|meas"]) - d(cells["redraw|sim"]) - d(cells["hio|sim"])) / 2;
    $("#grid2-note").innerHTML = `Switching the <b>drawing</b> from a clean redraw to the HIO reconstruction changes this score by <b>${sgn(rowEff)} pt</b> on average. Switching the <b>error</b> from random to measured changes it by <b>${sgn(colEff)} pt</b>. The reconstruction itself carries the gain.`;
  }
  seg($("#g-seg"), v => { m = v; draw(); });
  listeners.push(draw);
  draw();
})();

// ---------------------------------------------------------------- staircase
(function stairs() {
  const list = [["branch", "New gate only"], ["output", "Softmax only"], ["gates_output", "Softmax + gates"], ["measured", "Whole Reader"]];
  const mx = Math.max(...list.map(([k]) => A[k].noise05.delta_pp));
  const el = $("#stairs");
  el.innerHTML = list.map(([k, l]) => `<div class="st${k === "measured" ? " top" : ""}"><div class="lb">${l}<small>${fmt(retrained(OPT[k]))} w</small></div><div class="tk"><i data-w="${100 * A[k].noise05.delta_pp / mx}"></i></div><div class="vl">${sgn(A[k].noise05.delta_pp)}</div></div>`).join("");
  const go = () => $$("i", el).forEach((i, n) => setTimeout(() => { i.style.width = i.dataset.w + "%"; }, reduced ? 0 : n * 180));
  onVisible(el, go);
  $$(".st", el).forEach((r, i) => tipOn(r, () => { const a = A[list[i][0]].noise05; return `<b>${OPT[list[i][0]].name}</b><br>strong noise ${a.accuracy_pct.toFixed(2)}% (${sgn(a.delta_pp)} pt)<br><span class="n">95% interval ${sgn(a.interval_pp[0])} to ${sgn(a.interval_pp[1])}</span>`; }));
})();

// ---------------------------------------------------------------- fixed / broken per seed
(function seeds() {
  const el = $("#fb"), a = A.measured;
  let m = "noise05";
  const mxAll = Math.max(...["val", "noise02", "noise05", "geometry"].flatMap(k => [...a[k].gains, ...a[k].losses]));
  function draw() {
    const r = a[m];
    el.innerHTML = `<div class="fbh"><span>seed</span><span>broken</span><span>fixed</span><span>net</span></div>` + DATA.options.seeds.map((s, i) => {
      const net = r.gains[i] - r.losses[i];
      return `<div class="fbr"><span class="sd">seed ${s}</span><div class="l"><i style="width:0" data-w="${94 * r.losses[i] / mxAll}"><span>${r.losses[i]}</span></i></div>
        <div class="r"><i style="width:0" data-w="${94 * r.gains[i] / mxAll}"><span>${r.gains[i]}</span></i></div><span class="net" style="color:${net > 0 ? "var(--good)" : net < 0 ? "var(--bad)" : "var(--fg2)"}">${net > 0 ? "+" : net < 0 ? "−" : ""}${Math.abs(net)}</span></div>`;
    }).join("");
    setTimeout(() => $$("i[data-w]", el).forEach(i => { i.style.width = i.dataset.w + "%"; }), 40);
  }
  seg($("#s-seg"), v => { m = v; draw(); });
  onVisible(el, draw);
  // forest
  const fr = $("#forest"), ms = [["val", "Ordinary"], ["noise02", "Noise σ .02"], ["noise05", "Noise σ .05"], ["geometry", "Geometry ×2"]];
  const lo = Math.min(0, ...ms.map(([k]) => a[k].interval_pp[0])) - .4, hi = Math.max(...ms.map(([k]) => a[k].interval_pp[1])) + .4;
  const X = v => (100 * (v - lo) / (hi - lo)) + "%";
  fr.innerHTML = ms.map(([k, l]) => `<div class="fr"><span>${l}</span><div class="trk"><div class="zero" style="left:${X(0)}"></div><div class="wh" style="left:${X(a[k].interval_pp[0])};width:calc(${X(a[k].interval_pp[1])} - ${X(a[k].interval_pp[0])})"></div><div class="dot" style="left:${X(a[k].delta_pp)}"></div></div><span class="vv">${sgn(a[k].delta_pp)} [${sgn(a[k].interval_pp[0])}, ${sgn(a[k].interval_pp[1])}]</span></div>`).join("")
    + `<div class="fr"><span></span><div class="axis">${niceTicks(lo, hi, 4).map(t => `<span style="left:${X(t)}">${t > 0 ? "+" : ""}${t}</span>`).join("")}</div><span class="vv mut small">pt</span></div>`;
  const g = DATA.options.full_model_gpu_validation_correct;
  $("#gpu-note").innerHTML = `Check through the full exported model on GPU (all 4,500 spectra): original vs fine-tuned correct = ` +
    Object.entries(g).map(([s, v]) => `seed ${s} <b>${v.baseline}</b> vs <b>${v.measured}</b>`).join(", ") + ". Individual HIO labels can shift between runs, so these differ by a few images from the paired scoring above.";
})();

// ---------------------------------------------------------------- recipe latency
(function () {
  const L = DATA.latency;
  $("#lat").textContent = `unchanged: 159,309 weights; CPU batch of ${L.batch}: ${L.baseline_median_s.toFixed(2)} s original vs ${L.measured_median_s.toFixed(2)} s fine-tuned (median of 5)`;
})();

// ---------------------------------------------------------------- Q&A
(function qa() {
  const a = A;
  const Q = [
    ["Does the fine-tune make B2 bigger or slower?", "No. The same 159,309 weights, the same layers and the same speed.",
      `Only the values of the Reader's 107,727 existing weights change. On CPU, a batch of ${DATA.latency.batch} takes ${DATA.latency.baseline_median_s.toFixed(2)} s before and ${DATA.latency.measured_median_s.toFixed(2)} s after (median of 5). If efficiency is ranked by parameter count, nothing changes.`],
    ["Which layers does it change?", "All of stage 3, the Reader. The Guesser and HIO are untouched.",
      `Drawing encoder (${fmt(P.draw)}), spectrum encoder (${fmt(P.spec)}), the two error gates (${P.gates}) and the final softmax (${fmt(P.out)}), plus the BatchNorm statistics. The Guesser (${fmt(P.guesser)}) is frozen, and HIO has no weights.`],
    ["Why not retrain only the last layer? It is cheaper.", `It captures about a third of the gain: ${sgn(a.output.noise05.delta_pp)} pt under strong noise vs ${sgn(a.measured.noise05.delta_pp)} pt for the whole Reader.`,
      `The last layer can only reweight features the encoders already produce. The encoders were trained on clean redraws, so they never learned what HIO artifacts look like. Adding the gates gives ${sgn(a.gates_output.noise05.delta_pp)} pt, and the new 177-weight reliability gate gives ${sgn(a.branch.noise05.delta_pp)} pt.`],
    ["Is the gain just from 12 extra epochs?", `No. The control used the same 12 epochs with the old inputs and gained ${sgn(a.control.noise05.delta_pp)} pt under strong noise.`,
      `The control and the adopted option share the recipe, seeds, augmentation draws and batch order. They differ only in what the Reader sees. The difference comes from the input, not from the extra training.`],
    ["Reconstruction-only scored a little higher under noise. Why adopt reconstruction + measured error?", `The gap is small: ${a.measured_image_only.noise05.accuracy_pct.toFixed(2)}% vs ${a.measured.noise05.accuracy_pct.toFixed(2)}%, a paired interval of +0.00 to +0.62 pt.`,
      `Ordinary validation and geometry are equal (within 0.01 pt). HIO computes the error anyway, so training on the measured error makes training match deployment exactly. The gates are then trained on the same signal they receive at test time.`],
    ["Why does ordinary validation accuracy not improve?", "Most ordinary images reconstruct well, so the Reader already sees nearly clean drawings.",
      `The fine-tune helps where reconstructions are worse: under source noise and stronger handwriting changes. On ordinary images it fixed 50 and broke 54 across three seeds, a tie (${sgn(a.measured.val.delta_pp)} pt, interval ${sgn(a.measured.val.interval_pp[0])} to ${sgn(a.measured.val.interval_pp[1])}). This explanation is our reading of the results, not a separate test.`],
    ["Should it replace the current B2 checkpoint?", "Yes, if robustness counts. If only ordinary validation accuracy counts, it is a tie.",
      `It costs nothing at inference and wins both stress tests on every seed. The adopted checkpoint per seed is <code>runs/b2_measured_reader/&lt;seed&gt;/measured.keras</code>.`],
  ];
  $("#qa").innerHTML = Q.map(([q, s, d]) => `<details class="qa"><summary><span class="q">${q}</span></summary><div class="a"><p class="short">${s}</p><p>${d}</p></div></details>`).join("");
})();
