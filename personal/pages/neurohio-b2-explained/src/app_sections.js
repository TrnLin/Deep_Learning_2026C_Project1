// ================================================================ tiles
const P = DATA.parts, TIM = DATA.timing, R = DATA.results;
const median = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
const warm = t => median(t.calls_s.slice(1));
$("#t-params-cnn").textContent = "submitted CNN: 157,609";
$("#t-acc").textContent = pct(DATA.b2_correct / DATA.n_val, 2);
$("#t-acc-cnn").textContent = `submitted CNN: ${pct(DATA.cnn_correct / DATA.n_val, 2)}`;
$("#t-ms").textContent = warm(TIM[0]).toFixed(2) + " s";
$("#t-ms-cnn").textContent = `submitted CNN: ${warm(TIM[1]).toFixed(3)} s`;
$("#c-w1").textContent = fmt(P.init) + " weights";
$("#c-w3").textContent = fmt(P.total - P.init) + " weights";
$("#g-w").textContent = fmt(P.init) + " weights";
$("#r-w").textContent = fmt(P.total - P.init) + " weights";

// ================================================================ 1 · flow
onExample(e => {
  drawSpec($("#f-x"), e.x); drawPic($("#f-s0"), e.s0); drawPic($("#f-srec"), e.srec);
  $("#f-err").textContent = e.rt_err.toFixed(4);
  const k = argmax(e.p), ok = k === e.label, a = $("#f-ans");
  a.innerHTML = `${CL[k]}<small>digit ${DG[CL[k]]}</small>`;
  a.style.color = e.junk ? "" : ok ? "var(--good)" : "var(--bad)";
  $("#f-conf").textContent = `${pct(e.p[k], 0)} sure · ${e.junk ? "junk: no right answer" : ok ? "correct" : "wrong, truth " + CL[e.label]}`;
});

// ================================================================ 2 · what the spectrum hides
let phaseMode = "true";
function drawPhase(e) {
  const M = e.m_true;
  let ph;
  if (phaseMode === "true") ph = HIO.phaseOf(e.src);
  else if (phaseMode === "b2") ph = HIO.phaseOf(e.srec);
  else if (phaseMode === "zero") ph = new Float64Array(1024);
  else { const u = HIO.rng(1234 + e.idx); const r = new Float64Array(1024); for (let i = 0; i < 1024; i++) r[i] = (u() * 2 - 1) * Math.PI; ph = r; }
  const out = HIO.invertWithPhase(e.x, M, i => ph[i]);
  drawPic($("#ph-src"), e.src); drawSpec($("#ph-x"), e.x); drawPic($("#ph-out"), out);
  const lab = { true: "the true phase", zero: "phase = 0", random: "a random phase", b2: "B2's phase" }[phaseMode];
  $("#ph-lab").textContent = lab;
  const note = {
    true: "With the true phase, the inverse Fourier transform returns the digit exactly. At test time this phase is unknown.",
    zero: "With all phases set to 0, the ink collapses into a symmetric blob at the corners (pixel 0, 0). The magnitudes alone carry no information about position.",
    random: "With random phases, the ink is spread over the whole image as noise. Almost any phase is wrong.",
    b2: "Using the phase of B2's rebuilt digit gives the digit back (possibly turned 180° or shifted, which does not matter). The Guesser and the Fixer exist to find this phase.",
  }[phaseMode];
  $("#ph-note").innerHTML = note;
}
seg($("#ph-seg"), v => { phaseMode = v; drawPhase(EX[S.k]); });
onExample(drawPhase);

onExample(e => {
  const t = HIO.turn180(e.src);
  drawPic($("#tw-a"), e.src); drawPic($("#tw-b"), t);
  const xa = HIO.spectrum(e.src), xb = HIO.spectrum(t);
  drawSpec($("#tw-xa"), xa); drawSpec($("#tw-xb"), xb);
  let d = 0; for (let i = 0; i < 1024; i++) d = Math.max(d, Math.abs(xa[i] - xb[i]));
  $("#tw-note").innerHTML = `Largest difference between the two spectra, computed just now: <b>${d.toExponential(1)}</b>, which is only rounding. This is also why 6 (f) and 9 (k) are the hardest pair for every model we trained: a 6 turned upside down looks much like a 9, and the spectrum cannot tell which way up the digit is.`;
});

(function mBar() {
  const lo = 3.4, hi = 5.6, pos = v => ((v - lo) / (hi - lo) * 100).toFixed(2) + "%";
  const tr = $("#m-track");
  tr.innerHTML = [3.4, 4.0, 4.6, 5.2, 5.6].map(v => `<span class="tick" style="left:${pos(v)}">${v.toFixed(1)}</span>`).join("") +
    `<div class="band" id="m-band"></div><span class="mk t" id="m-t">true M</span><span class="mk h" id="m-h">Guesser's M̂</span>`;
  onExample(e => {
    $("#m-t").style.left = pos(e.m_true); $("#m-h").style.left = pos(e.m_hat);
    const a = e.m_hat - DATA.hio_cfg.dm1 - DATA.hio_cfg.dm2, b = e.m_hat + DATA.hio_cfg.dm1 + DATA.hio_cfg.dm2;
    $("#m-band").style.left = pos(a); $("#m-band").style.width = ((b - a) / (hi - lo) * 100).toFixed(2) + "%";
    $("#m-note").innerHTML = `Current example: true M <b>${e.m_true.toFixed(2)}</b>, Guesser <b>${e.m_hat.toFixed(2)}</b> (off by ${Math.abs(e.m_hat - e.m_true).toFixed(2)}).
      Over all validation images the Guesser is off by <b>${DATA.m_mae.toFixed(3)}</b> on average. The orange band is the range the Fixer searches (M̂ ± ${DATA.hio_cfg.dm1}, then ± ${DATA.hio_cfg.dm2} around the winner), so small misses are corrected.`;
  });
})();

// ================================================================ 3 · Guesser
const LX = { open() {} }; // filled in by app_layers.js
function blockDiagram(svg, blocks, wires, noteEl, defNote, onPick) {
  svg.innerHTML = "";
  const defs = svgEl("defs", {}, svg);
  const mk = svgEl("marker", { id: svg.id + "-arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
  svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "currentColor", style: "color:var(--fg2)" }, mk);
  wires.forEach(w => svgEl("path", { d: w.d || w, class: "wire" + (w.dash ? " dash" : ""), "marker-end": `url(#${svg.id}-arr)` }, svg));
  const groups = {};
  blocks.forEach(b => {
    const g = svgEl("g", { class: "blk" + (b.key && onPick ? " click" : "") }, svg);
    const col = b.col || "var(--st1)";
    svgEl("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: 6, fill: `color-mix(in srgb, ${col} ${b.fill ?? 14}%, var(--cardc))`, stroke: col }, g);
    const lines = b.t.split("\n");
    lines.forEach((ln, i) => svgText(g, b.x + b.w / 2, b.y + b.h / 2 + (i - (lines.length - 1) / 2) * 13 + 4, ln, { class: i ? "lbl2" : "lbl", "text-anchor": "middle" }));
    if (b.tip) {
      g.addEventListener("mouseenter", () => { noteEl.innerHTML = b.tip; });
      g.addEventListener("mouseleave", () => { noteEl.innerHTML = defNote; });
    }
    if (b.key && onPick) {
      svgText(g, b.x + b.w - 8, b.y + 12, "+", { class: "plus", "text-anchor": "middle" });
      g.setAttribute("tabindex", "0"); g.setAttribute("role", "button"); g.setAttribute("aria-label", `Open ${lines[0]} layer by layer`);
      g.addEventListener("click", () => onPick(b.key));
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(b.key); } });
      groups[b.key] = g;
    }
  });
  return groups;
}
(function guesserSvg() {
  const L = Object.fromEntries(DATA.layers_init.map(r => [r.name, r.tr]));
  const sum = names => names.reduce((s, n) => s + (L[n] || 0), 0);
  const w = {
    p1: sum(["conv2d", "batch_normalization", "conv2d_1", "batch_normalization_1"]),
    p2: sum(["conv2d_2", "batch_normalization_2", "conv2d_3", "batch_normalization_3"]),
    p3: sum(["conv2d_4", "batch_normalization_4", "conv2d_5", "batch_normalization_5"]),
    sq: sum(["conv2d_6"]), mh: sum(["dense", "m_delta"]), dh: sum(["dense_1", "batch_normalization_6", "dense_2"]),
    rf: sum(["conv2d_7", "batch_normalization_7", "conv2d_8"]),
  };
  const B = [
    { key: "g_in", x: 4, y: 86, w: 70, h: 62, t: "spectrum\n32×32\ninput", col: "var(--k-plain)", tip: "<b>Input.</b> The 32×32 spectrum, values 0 to 1." },
    { key: "g_phys", x: 84, y: 86, w: 98, h: 62, t: "physics maps\n+6 → 32×32×7\n0 weights", col: "var(--k-plain)", tip: "<b>Physics maps</b> (fixed, no weights): cepstrum, Patterson map and autocorrelation, each at two contrasts." },
    { key: "g_p1", x: 192, y: 86, w: 88, h: 62, t: "conv pair 1\n→ 16×16×10\n" + fmt(w.p1) + " weights", tip: `<b>Conv pair 1.</b> Two 3×3 convolutions with 10 filters; the second halves the map to 16×16.` },
    { key: "g_p2", x: 290, y: 86, w: 88, h: 62, t: "conv pair 2\n→ 8×8×20\n" + fmt(w.p2) + " weights", tip: `<b>Conv pair 2.</b> 20 filters, down to 8×8.` },
    { key: "g_p3", x: 388, y: 86, w: 90, h: 62, t: "conv pair 3\n→ 4×4×30\n" + fmt(w.p3 + w.sq) + " weights", tip: `<b>Conv pair 3.</b> 30 filters, down to 4×4, then a 1×1 convolution squeezes to 160 numbers.` },
    { key: "g_mh", x: 492, y: 10, w: 124, h: 56, t: "brightness head\nDense 24 → 1\n" + fmt(w.mh) + " weights", col: "var(--st2)", tip: `<b>Brightness head.</b> Predicts <b>M̂</b>.` },
    { key: "g_dh", x: 492, y: 86, w: 124, h: 62, t: "drawing head\nDense 32 → 484\n" + fmt(w.dh) + " weights", col: "var(--st1)", tip: `<b>Drawing head.</b> Draws a 22×22 digit from 288 numbers. Half of the Guesser's weights.` },
    { key: "g_tu", x: 492, y: 168, w: 124, h: 56, t: "shape & clean\nconv 3×3, twice\n" + fmt(w.rf) + " weights", col: "var(--st1)", tip: `<b>Shape and clean.</b> Two small convolutions turn the speckled sketch, with the physics maps, into the digit, then pad it to 32×32.` },
    { key: "g_m", x: 634, y: 10, w: 82, h: 56, t: "M̂\n1 number", col: "var(--st2)", fill: 30 },
    { key: "g_s0", x: 634, y: 130, w: 82, h: 62, t: "s0\n32×32\ndrawing", col: "var(--st1)", fill: 30 },
  ];
  const W = ["M74,117 H82", "M182,117 H190", "M280,117 H288", "M378,117 H386", "M478,110 C488,110 480,38 490,38", "M478,117 H490",
    "M554,148 V166", "M616,38 H632", "M616,196 C626,196 622,166 632,166", { d: "M133,148 C133,212 300,214 490,204", dash: 1 }];
  const def = "<b>Click any block</b> to open it layer by layer. Colour marks the output each block serves: blue for the drawing, orange for the brightness. The dashed line: the shape-and-clean step also reads the physics maps.";
  LX.guesser = blockDiagram($("#g-svg"), B, W, $("#g-svg-note"), def, k => LX.open("g", k));
  $("#g-svg-note").innerHTML = def;
})();

onExample(e => {
  const maps = HIO.physicsMaps(e.x), wrap = $("#g-maps");
  if (!wrap.children.length) {
    wrap.innerHTML = `<figure><canvas width="32" height="32"></canvas>spectrum</figure>` + maps.map(m => `<figure><canvas width="32" height="32"></canvas>${m.name}</figure>`).join("");
  }
  const cvs = $$("canvas", wrap);
  drawSpec(cvs[0], e.x);
  maps.forEach((m, i) => drawDiv(cvs[i + 1], m.m));
  drawPic($("#g-src"), e.src); drawPic($("#g-s0"), e.s0); drawPic($("#g-srec"), e.srec);
  $("#g-s0-err").textContent = `off by ${(e.guess_err * 100).toFixed(1)}%`;
  $("#g-srec-err").textContent = `off by ${(e.recon_err * 100).toFixed(1)}%`;
  $("#g-note").innerHTML = `"Off by" is the RMS difference from the recovered digit, as a share of the peak ink, after scaling both to the same peak and allowing the 180° twin and a shift of up to two pixels (all invisible in the spectrum).
    Over all non-junk validation images the median is <b>${(DATA.guess_err_median * 100).toFixed(1)}%</b> for the Guesser and <b>${(DATA.recon_err_median * 100).toFixed(1)}%</b> after the Fixer,
    so the Fixer brings the drawing about <b>${Math.round(DATA.guess_err_median / DATA.recon_err_median)}×</b> closer. The Guesser draws the rough shape, and the physics adds the detail.`;
});

// ================================================================ 4 · Fixer
(function loopSvg() {
  const svg = $("#loop");
  const N = [
    { x: 150, y: 14, t: "picture g", s: "ink in 32×32" },
    { x: 290, y: 128, t: "its spectrum", s: "magnitude + phase" },
    { x: 150, y: 242, t: "fixed spectrum", s: "measured magnitude" },
    { x: 10, y: 128, t: "new picture", s: "may break rules" },
  ];
  const defs = svgEl("defs", {}, svg);
  const mk = svgEl("marker", { id: "lp-arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
  svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "currentColor", style: "color:var(--fg2)" }, mk);
  const arcs = ["M262,40 C330,50 352,80 352,124", "M352,174 C352,220 330,250 262,258", "M146,258 C80,250 70,220 70,174", "M70,124 C70,80 90,50 146,40"];
  const labs = [[338, 72, "1 · FFT"], [338, 232, "2 · swap magnitude"], [8, 232, "3 · inverse FFT"], [8, 72, "4 · picture rules"]];
  const arcEls = arcs.map(d => svgEl("path", { d, class: "arc", "marker-end": "url(#lp-arr)" }, svg));
  labs.forEach(([x, y, t], i) => svgText(svg, x, y, t, { class: "lbl2", "text-anchor": i < 2 ? "start" : "start" }));
  const nodes = N.map((n, i) => {
    const g = svgEl("g", { class: "node", transform: `translate(${n.x},${n.y})` }, svg);
    svgEl("rect", { width: 120, height: 44, rx: 8 }, g);
    svgText(g, 60, 19, n.t, { "text-anchor": "middle" });
    svgText(g, 60, 34, n.s, { "text-anchor": "middle", class: "sub" });
    return g;
  });
  const dot = svgEl("circle", { r: 5, class: "dot", cx: 210, cy: 36 }, svg);
  svgText(svg, 210, 150, "repeat", { "text-anchor": "middle", class: "lbl2" });
  svgText(svg, 210, 166, "90–200 × HIO", { "text-anchor": "middle", class: "lbl" });
  svgText(svg, 210, 181, "then 20–40 × ER", { "text-anchor": "middle", class: "lbl2" });
  const steps = $$("#loopsteps > div");
  function setStep(k) {
    steps.forEach((s, i) => s.classList.toggle("on", i === k));
    nodes.forEach((n, i) => n.classList.toggle("on", i === (k + 1) % 4));
    arcEls.forEach((a, i) => a.style.stroke = i === k ? "var(--st2)" : "");
  }
  steps.forEach((s, i) => s.addEventListener("mouseenter", () => setStep(i)));
  // a dot that travels round the loop
  let t0 = null;
  const lens = arcEls.map(a => a.getTotalLength());
  function frame(ts) {
    if (t0 === null) t0 = ts;
    const T = 4800, ph = ((ts - t0) % T) / T * 4, k = Math.floor(ph), f = ph - k;
    const p = arcEls[k].getPointAtLength(f * lens[k]);
    dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y);
    if (!steps.some(s => s.matches(":hover"))) setStep(k);
    requestAnimationFrame(frame);
  }
  if (!reduced) requestAnimationFrame(frame); else setStep(0);
})();

// live solver
const LV = { st: null, hist: [], mode: "guess", playing: false, curves: {}, raf: 0, total: DATA.hio_cfg.n_hio2 + DATA.hio_cfg.n_er2 };
function lvReset() {
  const e = EX[S.k], cfg = DATA.hio_cfg;
  const g0 = LV.mode === "guess" ? e.s0 : HIO.randomStart(7 + e.idx);
  LV.st = HIO.solver(g0, e.x, e.m_hat, cfg.n_hio2, cfg.n_er2, cfg.beta);
  LV.hist = [HIO.fitError(g0, e.x)];
  LV.curves[LV.mode] = LV.hist;
  lvDraw();
}
function lvDraw() {
  const e = EX[S.k], g = LV.st.picture();
  drawPic($("#lv-g"), g); drawSpec($("#lv-sx"), HIO.spectrum(g)); drawSpec($("#lv-x"), e.x);
  const it = LV.st.it;
  $("#lv-it").textContent = `iteration ${it}${it === 0 ? "" : it <= LV.st.nHio ? " · HIO" : " · ER clean-up"}`;
  lvChart();
  const c = LV.curves;
  const fin = k => c[k] && c[k].length > LV.total ? c[k][c[k].length - 1] : null;
  let t = `Fit error = RMS difference between the picture's spectrum and the input spectrum. Same budget for both starts: ${DATA.hio_cfg.n_hio2} HIO + ${DATA.hio_cfg.n_er2} ER iterations.`;
  if (fin("guess") !== null) t += ` From the Guesser's drawing: <b>${fin("guess").toFixed(4)}</b>.`;
  if (fin("noise") !== null) t += ` From random noise: <b>${fin("noise").toFixed(4)}</b>.`;
  if (fin("guess") !== null && fin("noise") === null) t += " Now try <i>start: random noise</i> to compare.";
  $("#lv-note").innerHTML = t;
}
function lvChart() {
  const svg = $("#lv-chart"); svg.innerHTML = "";
  const W = 700, H = 180, L = 46, Rr = 12, T = 10, B = 28, lo = Math.log10(0.0008), hi = Math.log10(0.3);
  const X = i => L + (W - L - Rr) * i / LV.total, Y = v => T + (H - T - B) * (1 - (Math.log10(Math.max(v, 0.0008)) - lo) / (hi - lo));
  const grid = svgEl("g", { class: "grid" }, svg);
  [0.001, 0.003, 0.01, 0.03, 0.1, 0.3].forEach(v => { svgEl("line", { x1: L, x2: W - Rr, y1: Y(v), y2: Y(v) }, grid); svgText(svg, L - 6, Y(v) + 4, String(v), { "text-anchor": "end", class: "lbl2" }); });
  [0, 50, 100, 150, 200, 240].forEach(i => svgText(svg, X(i), H - 10, String(i), { "text-anchor": "middle", class: "lbl2" }));
  svgEl("rect", { x: X(DATA.hio_cfg.n_hio2), y: T, width: X(LV.total) - X(DATA.hio_cfg.n_hio2), height: H - T - B, fill: "var(--wash)" }, svg);
  svgText(svg, (X(DATA.hio_cfg.n_hio2) + X(LV.total)) / 2, T + 12, "ER", { "text-anchor": "middle", class: "lbl2" });
  svgEl("line", { x1: L, x2: W - Rr, y1: Y(0.02), y2: Y(0.02), stroke: "var(--fg2)", "stroke-dasharray": "3 3" }, svg);
  svgText(svg, W - Rr - 4, Y(0.02) - 4, "0.02 = 'trusted' limit", { "text-anchor": "end", class: "lbl2" });
  const col = { guess: "var(--st1)", noise: "var(--k-plain)" };
  for (const k of ["noise", "guess"]) {
    const c = LV.curves[k]; if (!c || c.length < 2) continue;
    svgEl("path", { d: c.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: col[k], "stroke-width": k === LV.mode ? 2.2 : 1.4, opacity: k === LV.mode ? 1 : 0.6 }, svg);
    svgText(svg, X(c.length - 1) + 4, Y(c[c.length - 1]) - 4, k === "guess" ? "from guess" : "from noise", { class: "lbl2", style: `fill:${col[k]}` });
  }
  svgText(svg, 12, T + (H - T - B) / 2, "fit error", { class: "lbl2", transform: `rotate(-90 12 ${T + (H - T - B) / 2})`, "text-anchor": "middle" });
}
function lvTick() {
  if (!LV.playing) return;
  const sp = +$("#lv-speed").value, e = EX[S.k];
  for (let n = 0; n < sp && !LV.st.done(); n++) { LV.st.step(1); LV.hist.push(HIO.fitError(LV.st.g, e.x)); }
  lvDraw();
  if (LV.st.done()) { LV.playing = false; $("#lv-play").textContent = "▶ Play"; return; }
  LV.raf = requestAnimationFrame(lvTick);
}
function lvPlay(on) {
  LV.playing = on ?? !LV.playing;
  if (LV.playing && LV.st.done()) lvReset();
  $("#lv-play").textContent = LV.playing ? "❚❚ Pause" : "▶ Play";
  cancelAnimationFrame(LV.raf);
  if (LV.playing) LV.raf = requestAnimationFrame(lvTick);
}
$("#lv-play").onclick = () => lvPlay();
$("#lv-step").onclick = () => { lvPlay(false); const e = EX[S.k]; for (let n = 0; n < 10 && !LV.st.done(); n++) { LV.st.step(1); LV.hist.push(HIO.fitError(LV.st.g, e.x)); } lvDraw(); };
$("#lv-reset").onclick = () => { lvPlay(false); lvReset(); };
seg($("#lv-start"), v => { LV.mode = v; lvPlay(false); lvReset(); lvPlay(true); });
onExample(() => { lvPlay(false); LV.curves = {}; LV.mode = $("#lv-start button[aria-pressed=true]").dataset.v; lvReset(); if (LV.seen) lvPlay(true); });
new IntersectionObserver((ents, obs) => { if (ents.some(x => x.isIntersecting)) { LV.seen = true; lvPlay(true); obs.disconnect(); } }, { threshold: 0.4 }).observe($("#live"));

// tournament
let tourTimer = 0;
onExample(e => {
  clearTimeout(tourTimer);
  $("#tour").innerHTML = `<p class="small mut">running the schedule…</p>`;
  tourTimer = setTimeout(() => {
    const cfg = DATA.hio_cfg, res = HIO.layer(e.x, e.s0, e.m_hat, cfg, RND);
    const att = (a, label, win) => `<div class="att${win ? " win" : ""}"><canvas width="32" height="32" data-g="${a.key}"></canvas>${label}<br><span class="e">error ${a.err.toFixed(4)}</span></div>`;
    const keys = [];
    const put = (a, key) => { a.key = key; keys.push(a); return a; };
    const r1lab = ["M̂", `M̂ − ${cfg.dm1}`, `M̂ + ${cfg.dm1}`];
    const r2lab = ["winner, continued", `random 1 · M − ${cfg.dm2}`, "random 2 · M", `random 3 · M + ${cfg.dm2}`];
    $("#tour").innerHTML =
      `<div class="tour-r"><div class="lab">Round 1 · start from the Guesser's drawing, 3 brightness values, ${cfg.n_hio1} HIO + ${cfg.n_er1} ER each</div>${res.r1.map((a, i) => att(put(a, "a" + i), r1lab[i], a === res.w1)).join("")}</div>
       <div class="tour-r"><div class="lab">Round 2 · ${cfg.r2} attempts around the winner's M, ${cfg.n_hio2} HIO + ${cfg.n_er2} ER each</div>${res.r2.map((a, i) => att(put(a, "b" + i), r2lab[i], a === res.w2)).join("")}</div>
       <div class="tour-r"><div class="lab">Result · the best of all attempts, moved so its centre of mass is at the middle</div>
         <div class="att final"><canvas width="32" height="32" data-g="fin"></canvas>this page (JavaScript)<br><span class="e">error ${res.err.toFixed(4)}</span></div>
         <div class="att"><canvas width="32" height="32" data-g="tf"></canvas>the model on the GPU<br><span class="e">error ${e.rt_err.toFixed(4)}</span></div></div>`;
    keys.forEach(a => drawPic($(`canvas[data-g="${a.key}"]`), a.g));
    drawPic($(`canvas[data-g="fin"]`), res.out); drawPic($(`canvas[data-g="tf"]`), e.srec);
    const iters = 3 * (cfg.n_hio1 + cfg.n_er1) + cfg.r2 * (cfg.n_hio2 + cfg.n_er2);
    $("#tour-note").innerHTML = `${iters.toLocaleString()} iterations in total (${3 * (cfg.n_hio1 + cfg.n_er1)} in round 1 and ${cfg.r2 * (cfg.n_hio2 + cfg.n_er2)} in round 2), each costing two Fourier transforms.
      This is why B2 takes about ${(warm(TIM[0]) / warm(TIM[1])).toFixed(0)}× longer than the submitted CNN. The page's float64 JavaScript and the GPU's float32 TensorFlow can end at slightly different pictures:
      HIO amplifies tiny rounding differences, so the result depends on the exact arithmetic (section 8). The Fixer also returns a <b>fit score</b>, the winner's error, which the Reader uses.`;
  }, 30);
});

// ================================================================ 5 · Reader
(function readerSvg() {
  const g1 = fmt(P.encoder), g2 = fmt(P.spec), gh = fmt(P.head);
  const B = [
    { key: "r_in", x: 4, y: 20, w: 96, h: 40, t: "rebuilt digit\n32×32", col: "var(--st2)", fill: 25 },
    { key: "r_turn", x: 4, y: 76, w: 96, h: 40, t: "turned 180°\n0 weights", col: "var(--k-plain)" },
    { key: "r_spin", x: 4, y: 160, w: 96, h: 44, t: "spectrum\n+ 6 physics maps", col: "var(--k-plain)" },
    { key: "r_e", x: 4, y: 236, w: 96, h: 40, t: "fit score e\nfrom the Fixer", col: "var(--st2)", fill: 25 },
    { key: "r_enc", x: 128, y: 34, w: 150, h: 70, t: "picture eye (shared)\nconv 20,20 · 40,40 · 80\n" + g1 + " weights", col: "var(--st3)",
      tip: `<b>Picture eye.</b> One CNN, used twice with the same weights: 3×3 convolutions (20, 20 → pool → 40, 40 → pool → 80 → pool), BatchNorm, swish and a squeeze-and-excitation block per stage. Output: 4×4×80 = 1,280 numbers per view. ${g1} weights.` },
    { key: "r_md", x: 300, y: 34, w: 110, h: 70, t: "mean(A, B)\n|A − B|\n2,560 numbers", col: "var(--st3)", fill: 6,
      tip: "<b>Turn-proof combination.</b> mean and absolute difference of the two views' features. Both stay the same when the views are swapped, so the result does not depend on which way up the Fixer drew the digit. 0 weights." },
    { key: "r_spec", x: 128, y: 150, w: 150, h: 64, t: "spectrum eye\nconv 12,12 · 24,24 · 48\n" + g2 + " weights", col: "var(--st3)",
      tip: `<b>Spectrum eye.</b> A narrow version of the submitted CNN, reading the spectrum and the same 6 physics maps. Output 4×4×48 = 768 numbers. ${g2} weights. It helps when the rebuild is poor.` },
    { key: "r_gate", x: 128, y: 236, w: 150, h: 40, t: "2 gates (sigmoid)\n" + P.gates + " weights", col: "var(--st2)",
      tip: "<b>Gates.</b> softsign(50e) and softsign(150e) feed two tiny Dense(1, sigmoid) layers (3 weights each). One gate scales the picture features and the other scales the spectrum features. The two softsign values are also passed on to the head." },
    { key: "r_join", x: 440, y: 120, w: 120, h: 60, t: "× gates, join\n2,560 + 768 + 2\n= 3,330", col: "var(--k-plain)", fill: 8,
      tip: "<b>Join.</b> Picture features × picture gate, spectrum features × spectrum gate, and the two fit-score numbers, concatenated: 3,330 numbers." },
    { key: "r_head", x: 584, y: 120, w: 130, h: 60, t: "head\nDropout · Dense 9\n" + gh + " weights", col: "var(--k-dense)",
      tip: `<b>Head.</b> Dropout (28% during training only), then one Dense layer: 3,330 × 9 + 9 = ${gh} weights, which gives nine probabilities.` },
  ];
  const W = ["M100,40 C114,40 114,58 126,58", "M100,96 C114,96 114,80 126,80", "M278,69 H298", "M100,182 H126", "M100,256 H126",
    "M410,69 C430,69 424,140 438,140", "M278,182 C380,182 400,160 438,160", "M278,256 C400,256 410,175 438,172", "M560,150 H582",
    "M52,60 V74"];
  const def = "<b>Click any block</b> to open it layer by layer. The same picture eye (green) reads both views, so its weights are counted once.";
  LX.reader = blockDiagram($("#r-svg"), B, W, $("#r-svg-note"), def, k => LX.open("r", k));
  $("#r-svg-note").innerHTML = def;
})();
onExample(e => {
  drawPic($("#r-up"), e.srec); drawPic($("#r-dn"), HIO.flip180(e.srec));
  $("#r-flip-note").innerHTML = `Checked in TensorFlow on the ${EX.length} examples: feeding the turned drawing instead changes the Reader's probabilities by at most <b>${DATA.flip_maxdiff}</b>, so the output is identical.`;
});

(function gates() {
  const svg = $("#r-gates"), W = 700, H = 230, L = 46, Rr = 110, T = 12, B = 34;
  const lo = -3.2, hi = -1.2, X = v => L + (W - L - Rr) * (Math.log10(Math.max(v, 1e-6)) - lo) / (hi - lo), Y = v => T + (H - T - B) * (1 - v);
  const gate = (g, e) => { const f = [50 * e / (1 + Math.abs(50 * e)), 150 * e / (1 + Math.abs(150 * e))]; return 1 / (1 + Math.exp(-(f[0] * g.w[0] + f[1] * g.w[1] + g.b))); };
  function draw(e) {
    svg.innerHTML = "";
    const grid = svgEl("g", { class: "grid" }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => { svgEl("line", { x1: L, x2: W - Rr, y1: Y(v), y2: Y(v) }, grid); svgText(svg, L - 6, Y(v) + 4, v.toFixed(2), { "text-anchor": "end", class: "lbl2" }); });
    [0.001, 0.003, 0.01, 0.03].forEach(v => svgText(svg, X(v), H - 16, String(v), { "text-anchor": "middle", class: "lbl2" }));
    svgText(svg, (L + W - Rr) / 2, H - 2, "fit score e (log scale; lower = better rebuild)", { "text-anchor": "middle", class: "lbl2" });
    // histogram
    const h = DATA.hist, mx = Math.max(...h.counts);
    h.counts.forEach((c, i) => {
      const a = h.edges[i], b = h.edges[i + 1]; if (b < lo || a > hi) return;
      const x0 = X(10 ** Math.max(a, lo)), x1 = X(10 ** Math.min(b, hi)), hh = (H - T - B) * 0.55 * c / mx;
      svgEl("rect", { x: x0, y: H - B - hh, width: Math.max(0, x1 - x0 - 1), height: hh, fill: "var(--k-plain)", opacity: 0.28 }, svg);
    });
    const curve = (g, col, name) => {
      const pts = []; for (let t = lo; t <= hi + 1e-9; t += 0.02) { const v = 10 ** t; pts.push(`${pts.length ? "L" : "M"}${X(v).toFixed(1)},${Y(gate(g, v)).toFixed(1)}`); }
      svgEl("path", { d: pts.join(""), fill: "none", stroke: col, "stroke-width": 2.2 }, svg);
      const yv = gate(g, 10 ** hi);
      svgText(svg, W - Rr + 6, Y(yv) + 4, name, { class: "lbl", style: `fill:${col}` });
      svgEl("circle", { cx: X(e.rt_err), cy: Y(gate(g, e.rt_err)), r: 5, fill: col, stroke: "var(--cardc)", "stroke-width": 2 }, svg);
    };
    curve(DATA.gates.pic, "var(--st3)", "picture gate");
    curve(DATA.gates.spec, "var(--st2)", "spectrum gate");
    svgEl("line", { x1: X(e.rt_err), x2: X(e.rt_err), y1: T, y2: H - B, stroke: "var(--fg2)", "stroke-dasharray": "2 3" }, svg);
    const gp = gate(DATA.gates.pic, e.rt_err), gs = gate(DATA.gates.spec, e.rt_err);
    $("#r-gate-note").innerHTML = `Current example: fit score <b>${e.rt_err.toFixed(4)}</b> → picture gate <b>${gp.toFixed(2)}</b>, spectrum gate <b>${gs.toFixed(2)}</b>.
      <br><span class="mut">How to read this (a reading of the learned weights, not a separate experiment): the gates hardly move over the fit scores that actually occur.
      On average the picture gate is ${DATA.gate_pic_mean.toFixed(2)} and the spectrum gate ${DATA.gate_spec_mean.toFixed(2)}. When the rebuild fits worse, both rise a little, and the spectrum gate rises more,
      so the spectrum eye gets a somewhat larger say. The gates act as a soft adjustment, not an on/off switch. The head's weights also decide how much each eye counts.</span>`;
  }
  onExample(draw);
})();

onExample(e => {
  bars($("#r-bars-b2"), e.p, e.junk ? -1 : e.label, "var(--st3)");
  bars($("#r-bars-cnn"), e.p_cnn, e.junk ? -1 : e.label, "var(--k-plain)");
});

(function budget() {
  const parts = [
    ["Guesser", P.init, "var(--st1)"], ["picture eye", P.encoder, "var(--st3)"], ["spectrum eye", P.spec, "color-mix(in srgb, var(--st3) 55%, var(--k-plain))"],
    ["gates", P.gates, "var(--st2)"], ["head (Dense 9)", P.head, "var(--k-dense)"],
  ];
  $("#budget").innerHTML = parts.map(([n, v, c]) => `<div style="width:${(100 * v / P.total).toFixed(3)}%;background:${c}" data-n="${n}" data-v="${v}">${v / P.total > 0.12 ? fmt(v) : ""}</div>`).join("");
  $$("#budget div").forEach(d => tipOn(d, `<b>${d.dataset.n}</b>: ${fmt(+d.dataset.v)} weights (${pct(+d.dataset.v / P.total)})`));
  $("#budget-legend").innerHTML = parts.map(([n, v, c]) => `<span><i style="background:${c}"></i>${n} ${fmt(v)}</span>`).join("") +
    `<span>· total <b>${fmt(P.total)}</b>; the Fixer adds 0; the submitted CNN has 157,609</span>`;
  const table = (title, rows) => `<h4>${title}</h4><div style="overflow-x:auto"><table><thead><tr><th class="l">Layer</th><th class="l">Type</th><th class="l">Output</th><th>Trainable</th><th>BatchNorm statistics</th></tr></thead><tbody>` +
    rows.filter(r => r.tr || r.nt).map(r => `<tr><td class="l mono">${r.name}</td><td class="l">${r.type}</td><td class="l mono">${r.shape}</td><td>${fmt(r.tr)}</td><td>${r.nt ? fmt(r.nt) : ""}</td></tr>`).join("") +
    `</tbody><tfoot><tr><td class="l" colspan="3">total</td><td>${fmt(rows.reduce((s, r) => s + r.tr, 0))}</td><td>${fmt(rows.reduce((s, r) => s + r.nt, 0))}</td></tr></tfoot></table></div>`;
  const clsRows = DATA.layers_cls.filter(r => r.name !== "digit_encoder");
  $("#layer-tables").innerHTML = table("Stage 1 · Guesser", DATA.layers_init) + table("Stage 3 · picture eye (used for both views)", DATA.layers_enc) +
    table("Stage 3 · spectrum eye, gates and head", clsRows) +
    `<p class="small mut">BatchNorm statistics (moving mean and variance) are stored but not trained by gradient descent, so they are not counted. Stage 2 has no weights.</p>`;
})();

// ================================================================ 6 · training
(function trainSvg() {
  const B = [
    { x: 4, y: 20, w: 166, h: 110, t: "A · train the Guesser\n100 epochs\ninput: spectrum\ntargets: digit, spectrum, M\n(fresh redraws each epoch)", col: "var(--st1)" },
    { x: 186, y: 20, w: 166, h: 110, t: "B · freeze it, run once\nGuesser + Fixer on every\ntraining spectrum\nstore drawing + fit score", col: "var(--st2)" },
    { x: 368, y: 20, w: 166, h: 110, t: "C · train the Reader\n100 epochs\ninputs: drawing, spectrum, e\ntarget: 55% label\n+ 45% two teachers", col: "var(--st3)" },
    { x: 550, y: 20, w: 166, h: 110, t: "D · glue and save\nGuesser + Fixer + Reader\n= one .keras file\nloading needs the\nFixer's Python class", col: "var(--k-plain)" },
  ];
  const svg = $("#t-svg");
  blockDiagram(svg, B, ["M170,75 H184", "M352,75 H366", "M534,75 H548"], document.createElement("p"), "");
  svgText(svg, 360, 160, "Not end to end: no gradient flows from the Reader back into the Guesser.", { "text-anchor": "middle", class: "lbl2" });
  svgText(svg, 360, 178, "The recovered training digits come from our slow phase retrieval, run once before step A.", { "text-anchor": "middle", class: "lbl2" });
})();
$("#t-teach").textContent = DATA.teachers.map(t => fmt(t.params)).join(" and ") + " weights";
$("#t-teach-acc").textContent = pct(DATA.teacher_acc_clean);
(function ftNote() {
  const now = R.b2_seeds, was = R.b2_orig_seeds || [], n05 = R.shift.find(r => r.name === "noise sigma 0.05");
  if (!was.length) return;
  const seeds = now.map(r => { const w = was.find(x => x.seed === r.seed); return `seed ${r.seed}: ${fmt(w.correct_all)} → <b>${fmt(r.correct_all)}</b>`; }).join(", ");
  $("#ft-note").innerHTML = `Result on the 4,500 validation images (correct, GPU, batch 1,024): ${seeds}. That is a tie within B2's run-to-run noise. ` +
    `The gain is robustness: with noise σ 0.05 in the stress test below, non-junk accuracy rose from ${pct(n05.b2_orig)} to <b>${pct(n05.b2)}</b>.`;
})();
$("#t-time").textContent = `about${Math.round(Math.min(...R.b2_seeds.map(r => r.train_seconds)) / 60)}–${Math.round(Math.max(...R.b2_seeds.map(r => r.train_seconds)) / 60)} minutes per seed on one RTX A6000, plus the one-off phase retrieval for the training digits. The submitted CNN takes about 5 minutes.`;
$("#mixbar").innerHTML = `<div style="width:75%;background:var(--st3)">75% fresh redraws (clean digit, exact spectrum)</div><div style="width:25%;background:var(--st2)">25% real Fixer output</div>`;
onExample(e => {
  const y = CL.map((_, k) => (k === e.label ? 0.97 : 0) + 0.03 / 9), t = y.map((v, k) => 0.55 * v + 0.45 * e.q[k]);
  bars($("#t-b-y"), y, e.label, "var(--k-plain)"); bars($("#t-b-q"), e.q, e.label, "var(--st1)"); bars($("#t-b-t"), t, e.label, "var(--st3)");
});
