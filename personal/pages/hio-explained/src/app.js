"use strict";
// ---------------------------------------------------------------- basics (same helpers as the B2 page)
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const CL = DATA.classes, DG = { a: 0, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, k: 9 };
const clsName = k => `${CL[k]} (digit ${DG[CL[k]]})`;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SVGNS = "http://www.w3.org/2000/svg";
const N = 32;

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

// ---------------------------------------------------------------- colour maps
function ramp(stops) {
  return t => {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i, a = stops[i], b = stops[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}
const SEQ = ramp([[13, 15, 22], [16, 66, 129], [42, 120, 214], [134, 182, 239], [236, 244, 255]]);
const INK = ramp([[13, 15, 22], [70, 60, 52], [176, 150, 120], [246, 238, 226]]);
const NEG = ramp([[24, 24, 26], [28, 92, 171], [134, 182, 239]]), POS = ramp([[24, 24, 26], [190, 60, 40], [250, 190, 160]]);
const DIV = t => (t < 0 ? NEG(-t) : POS(t));
const HUE = t => { const a = 2 * Math.PI * t; return [128 + 110 * Math.cos(a), 128 + 110 * Math.cos(a - 2.094), 128 + 110 * Math.cos(a + 2.094)]; };
function paintRGB(canvas, rgbAt) {
  if (canvas.width !== N) { canvas.width = N; canvas.height = N; }
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(N, N);
  for (let i = 0; i < N * N; i++) { const c = rgbAt(i); im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255; }
  ctx.putImageData(im, 0, 0);
}
const maxOf = a => { let m = 0; for (const v of a) if (v > m) m = v; return m; };
const absMax = a => { let m = 1e-9; for (const v of a) m = Math.max(m, Math.abs(v)); return m; };
const drawPic = (c, g) => { const hi = Math.max(maxOf(g), 1e-6); paintRGB(c, i => INK(g[i] / hi)); };
const drawSpec = (c, x) => paintRGB(c, i => SEQ(x[i]));
const drawDiv = (c, m, a = absMax(m)) => paintRGB(c, i => DIV(Math.max(-1, Math.min(1, m[i] / a))));
// dashed outline of the 22x22 box on top of a canvas (drawn in a wrapper so the canvas keeps its pixels)
function boxed(c) {
  if (c.parentElement.classList.contains("bx")) return;
  const w = document.createElement("span"); w.className = "bx"; c.replaceWith(w); w.append(c, Object.assign(document.createElement("i"), {}));
}

// ---------------------------------------------------------------- data
const f32 = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
const EX = DATA.examples.map(e => ({ ...e, x: f32(e.x), src: f32(e.src), s0: f32(e.s0) }));
const MS = DATA.measure;
const proj = g => Float32Array.from(g, (v, i) => (HIO.SUPPORT[i] && v > 0 ? v : 0)); // rule 2 applied as ER would
const fit = (g, x) => HIO.fitError(proj(g), x);

// The measured magnitudes in unshifted order, mirrored like TensorFlow's rfft2d (same as hio.js).
function mags(x, M) {
  const m = Math.min(5.6, Math.max(3.4, M)), mag = new Float64Array(N * N), C = 16;
  for (let u = 0; u < N; u++) for (let v = 0; v < N; v++) {
    const [uu, vv] = v <= C ? [u, v] : [(N - u) % N, N - v];
    mag[u * N + v] = Math.expm1(m * x[((uu + C) % N) * N + (vv + C) % N]);
  }
  return mag;
}
const shIdx = i => { const r = Math.floor(i / N), c = i % N; return ((r + 16) % N) * N + (c + 16) % N; };
// One iteration taken apart: returns every intermediate the page shows.
function anatomy(g, x, M, beta = 0.9) {
  const mag = mags(x, M), re = Float64Array.from(g), im = new Float64Array(N * N);
  HIO.fft2(re, im, false);
  const absG = new Float64Array(N * N), phase = new Float64Array(N * N);
  for (let i = 0; i < N * N; i++) { absG[i] = Math.hypot(re[i], im[i]); phase[i] = Math.atan2(im[i], re[i]); }
  for (let i = 0; i < N * N; i++) { const s = mag[i] / Math.max(absG[i], 1e-7); re[i] *= s; im[i] *= s; }
  HIO.fft2(re, im, true);
  const out = Float32Array.from(re), hio = new Float32Array(N * N), er = new Float32Array(N * N), state = new Int8Array(N * N);
  for (let i = 0; i < N * N; i++) {
    const ok = HIO.SUPPORT[i] && out[i] >= 0;
    state[i] = ok ? 0 : HIO.SUPPORT[i] ? -1 : 1; // 0 obeys, -1 negative inside the box, 1 outside the box
    hio[i] = ok ? out[i] : g[i] - beta * out[i];
    er[i] = ok ? out[i] : 0;
  }
  // display versions of |G|: log1p, fftshift, 0..1 like the dataset
  const showMag = new Float32Array(N * N); let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < N * N; i++) { const v = Math.log1p(absG[i]); showMag[shIdx(i)] = v; lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (let i = 0; i < N * N; i++) showMag[i] = (showMag[i] - lo) / Math.max(hi - lo, 1e-12);
  const showPhase = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) showPhase[shIdx(i)] = (phase[i] / (2 * Math.PI) + 1) % 1;
  return { out, hio, er, state, showMag, showPhase };
}

// ---------------------------------------------------------------- picker
const S = { k: 0 };
const views = [];
const onExample = fn => views.push(fn);
function pick(k) {
  S.k = k; const e = EX[k];
  $$("#pk-row .pk").forEach(b => b.setAttribute("aria-pressed", +b.dataset.k === k));
  $("#pk-cap").innerHTML = `· true class <b>${clsName(e.label)}</b> · retrieved M = ${e.m_true.toFixed(2)}`;
  views.forEach(fn => fn(e));
}
(function picker() {
  const row = $("#pk-row");
  EX.forEach((e, k) => {
    const b = document.createElement("button");
    b.className = "pk"; b.dataset.k = k; b.setAttribute("aria-pressed", "false"); b.title = clsName(e.label);
    const cv = document.createElement("canvas"); cv.width = cv.height = 32; drawSpec(cv, e.x);
    b.append(cv, Object.assign(document.createElement("span"), { textContent: CL[e.label] }));
    b.onclick = () => pick(k);
    row.appendChild(b);
  });
})();

// ================================================================ 1 · the missing phase
onExample(e => {
  drawPic($("#ph-src"), e.src); drawSpec($("#ph-x"), e.x);
  const truePh = HIO.phaseOf(e.src), u = HIO.rng(5 + e.idx), rnd = Float64Array.from({ length: N * N }, () => 2 * Math.PI * u());
  // a random phase that still gives a real picture: antisymmetric, phase(-k) = -phase(k)
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) { const j = ((N - r) % N) * N + (N - c) % N, i = r * N + c; if (j < i) rnd[i] = -rnd[j]; else if (j === i) rnd[i] = 0; }
  const M = e.m_true;
  drawDiv($("#ph-true"), HIO.invertWithPhase(e.x, M, i => truePh[i]));
  drawDiv($("#ph-zero"), HIO.invertWithPhase(e.x, M, () => 0));
  drawDiv($("#ph-rand"), HIO.invertWithPhase(e.x, M, i => rnd[i]));
});

// ================================================================ 2 · the two rules
onExample(e => {
  drawSpec($("#r-x"), e.x);
  const mag = mags(e.x, e.m_true), show = new Float32Array(N * N); let hi = 0;
  for (let i = 0; i < N * N; i++) { show[shIdx(i)] = mag[i]; hi = Math.max(hi, mag[i]); }
  paintRGB($("#r-mag"), i => SEQ(Math.sqrt(show[i] / hi))); // square root so the faint parts stay visible
  $("#r-m").textContent = e.m_true.toFixed(2);
  paintRGB($("#r-box"), i => (HIO.SUPPORT[i] ? [200, 190, 175] : [24, 24, 26]));
  drawPic($("#r-src"), e.src); boxed($("#r-src"));
});

// ================================================================ 3 · one iteration
const ST = { k: 0 };
function stepView() {
  const e = EX[S.k], st = HIO.solver(HIO.randomStart(1001), e.x, e.m_true, 800, 100, 0.9).step(ST.k);
  const g = Float32Array.from(st.g), a = anatomy(g, e.x, e.m_true);
  const scale = Math.max(absMax(g), absMax(a.out));
  drawDiv($("#st-g"), g, scale);
  drawSpec($("#st-G"), a.showMag);
  paintRGB($("#st-Gp"), i => HUE(a.showPhase[i]).map(v => v * (0.25 + 0.75 * e.x[i])));
  drawDiv($("#st-out"), a.out, scale);
  const outAbs = absMax(a.out);
  paintRGB($("#st-bad"), i => a.state[i] === 0 ? [70, 70, 72] : a.state[i] < 0 ? NEG(0.75) : POS(Math.min(1, 0.25 + 1.5 * Math.abs(a.out[i]) / outAbs)));
  drawDiv($("#st-hio"), a.hio, Math.max(absMax(a.hio), 1e-6)); drawDiv($("#st-er"), a.er, Math.max(absMax(a.er), 1e-6));
  ["#st-g", "#st-out", "#st-bad", "#st-hio", "#st-er"].forEach(s => boxed($(s)));
  // numbers
  let outside = 0, total = 0, neg = 0;
  for (let i = 0; i < N * N; i++) { total += Math.abs(a.out[i]); if (!HIO.SUPPORT[i]) outside += Math.abs(a.out[i]); else if (a.out[i] < 0) neg += Math.abs(a.out[i]); }
  const dMag = HIO.rms(a.showMag, e.x);
  $("#st-Gn").textContent = `differs from measured by ${dMag.toFixed(3)}`;
  $("#st-outn").textContent = `fit of this picture ${fit(a.out, e.x).toFixed(4)}`;
  $("#st-badn").textContent = `${(100 * outside / total).toFixed(0)}% of ink outside the box, ${(100 * neg / total).toFixed(0)}% negative`;
}
seg($("#st-k"), v => { ST.k = +v; stepView(); });
onExample(stepView);

// ================================================================ 4 · geometry: projection onto the circle
(function geo() {
  const svg = $("#geo"), cx = 150, cy = 130, R = 70;
  const grid = svgEl("g", { class: "grid" }, svg);
  svgEl("line", { x1: 20, x2: 280, y1: cy, y2: cy }, grid); svgEl("line", { x1: cx, x2: cx, y1: 10, y2: 250 }, grid);
  svgText(svg, 276, cy - 6, "real", { "text-anchor": "end", class: "lbl2" }); svgText(svg, cx + 6, 20, "imaginary", { class: "lbl2" });
  svgEl("circle", { cx, cy, r: R, fill: "none", stroke: "var(--st1)", "stroke-width": 2 }, svg);
  svgText(svg, cx, cy + R + 18, "circle = measured magnitude", { class: "lbl2", "text-anchor": "middle", style: "fill:var(--st1)" });
  const ray = svgEl("line", { x1: cx, y1: cy, stroke: "var(--fg2)", "stroke-dasharray": "2 3" }, svg);
  const arc = svgEl("path", { fill: "none", stroke: "var(--fg2)" }, svg);
  const ang = svgText(svg, 0, 0, "phase", { class: "lbl2" });
  const mv = svgEl("line", { stroke: "var(--st2)", "stroke-width": 2, "marker-end": "url(#ah)" }, svg);
  const defs = svgEl("defs", {}, svg), mk = svgEl("marker", { id: "ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, defs);
  svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--st2)" }, mk);
  const q = svgEl("circle", { r: 5, fill: "var(--st1)" }, svg);
  const p = svgEl("circle", { r: 8, fill: "var(--st2)", class: "drag", tabindex: 0, role: "slider", "aria-label": "Fourier component; drag to move" }, svg);
  const lp = svgText(svg, 0, 0, "current G(u)", { class: "lbl" }), lq = svgText(svg, 0, 0, "after step 2", { class: "lbl", style: "fill:var(--st1)" });
  let P = { x: cx + 95, y: cy - 62 };
  function draw() {
    const dx = P.x - cx, dy = P.y - cy, d = Math.max(Math.hypot(dx, dy), 1e-6), Q = { x: cx + R * dx / d, y: cy + R * dy / d };
    p.setAttribute("cx", P.x); p.setAttribute("cy", P.y); q.setAttribute("cx", Q.x); q.setAttribute("cy", Q.y);
    const far = Math.max(d, R) + 20;
    ray.setAttribute("x2", cx + far * dx / d); ray.setAttribute("y2", cy + far * dy / d);
    const a = Math.atan2(-dy, dx), r = 22, large = a < 0 ? 1 : 0, ex = cx + r * Math.cos(a), ey = cy - r * Math.sin(a);
    arc.setAttribute("d", `M${cx + r},${cy} A${r},${r} 0 ${Math.abs(a) > Math.PI ? 1 : 0} ${a >= 0 ? 0 : 1} ${ex},${ey}`);
    ang.setAttribute("x", cx + 28 * Math.cos(a / 2) + 2); ang.setAttribute("y", cy - 28 * Math.sin(a / 2) + 4);
    const gap = Math.abs(d - R) > 14;
    mv.style.display = gap ? "" : "none";
    if (gap) { const s = d > R ? 1 : -1; mv.setAttribute("x1", P.x - s * 9 * dx / d); mv.setAttribute("y1", P.y - s * 9 * dy / d); mv.setAttribute("x2", Q.x + s * 7 * dx / d); mv.setAttribute("y2", Q.y + s * 7 * dy / d); }
    const left = P.x > 200; lp.setAttribute("x", P.x + (left ? -12 : 12)); lp.setAttribute("y", P.y - 12); lp.setAttribute("text-anchor", left ? "end" : "start");
    lq.setAttribute("x", Q.x + (dx >= 0 ? 10 : -10)); lq.setAttribute("y", Q.y + 16); lq.setAttribute("text-anchor", dx >= 0 ? "start" : "end");
    void large;
  }
  const toSvg = ev => { const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; return pt.matrixTransform(svg.getScreenCTM().inverse()); };
  let drag = false;
  p.addEventListener("pointerdown", ev => { drag = true; p.setPointerCapture(ev.pointerId); });
  p.addEventListener("pointermove", ev => { if (!drag) return; const s = toSvg(ev); P = { x: Math.max(14, Math.min(286, s.x)), y: Math.max(14, Math.min(246, s.y)) }; draw(); });
  p.addEventListener("pointerup", () => { drag = false; });
  p.addEventListener("keydown", ev => { const k = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, -6], ArrowDown: [0, 6] }[ev.key]; if (!k) return; ev.preventDefault(); P = { x: Math.max(14, Math.min(286, P.x + k[0])), y: Math.max(14, Math.min(246, P.y + k[1])) }; draw(); });
  draw();
})();

// ================================================================ 4 · measured ER vs HIO
function logChart(svg, { W = 700, H = 230, L = 48, R = 14, T = 12, B = 30, xmax, ylo = 0.002, yhi = 0.3, xticks, erFrom }) {
  svg.innerHTML = "";
  const lo = Math.log10(ylo), hi = Math.log10(yhi);
  const X = i => L + (W - L - R) * i / xmax, Y = v => T + (H - T - B) * (1 - (Math.log10(Math.min(Math.max(v, ylo), yhi)) - lo) / (hi - lo));
  const grid = svgEl("g", { class: "grid" }, svg);
  [0.003, 0.01, 0.03, 0.1, 0.3].filter(v => v >= ylo && v <= yhi).forEach(v => { svgEl("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v) }, grid); svgText(svg, L - 6, Y(v) + 4, String(v), { "text-anchor": "end", class: "lbl2" }); });
  xticks.forEach(i => svgText(svg, X(i), H - 12, String(i), { "text-anchor": "middle", class: "lbl2" }));
  svgText(svg, (L + W - R) / 2, H - 1, "iteration", { "text-anchor": "middle", class: "lbl2" });
  if (erFrom !== undefined) {
    svgEl("rect", { x: X(erFrom), y: T, width: X(xmax) - X(erFrom), height: H - T - B, fill: "var(--wash)" }, svg);
    svgText(svg, (X(erFrom) + X(xmax)) / 2, T + 12, "ER", { "text-anchor": "middle", class: "lbl2" });
  }
  svgEl("line", { x1: L, x2: W - R, y1: Y(0.02), y2: Y(0.02), stroke: "var(--fg2)", "stroke-dasharray": "3 3" }, svg);
  svgText(svg, L + 6, Y(0.02) - 5, "0.02 = trusted", { class: "lbl2" });
  svgText(svg, 12, T + (H - T - B) / 2, "fit error (log)", { class: "lbl2", transform: `rotate(-90 12 ${T + (H - T - B) / 2})`, "text-anchor": "middle" });
  const path = (xs, ys) => xs.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(ys[i]).toFixed(1)}`).join("");
  return { X, Y, path };
}
(function erVsHio() {
  const svg = $("#erhio"), m = MS.marks;
  const c = logChart(svg, { xmax: 900, xticks: [0, 100, 200, 300, 400, 500, 600, 700, 800, 900], erFrom: 800 });
  for (const [k, col] of [["er", "var(--k-plain)"], ["hio", "var(--st2)"]]) {
    const b = MS[k];
    svgEl("path", { d: c.path(m, b.p75) + m.slice().reverse().map(x => `L${c.X(x).toFixed(1)},${c.Y(b.p25[m.indexOf(x)]).toFixed(1)}`).join("") + "Z", fill: col, opacity: 0.16 }, svg);
    svgEl("path", { d: c.path(m, b.p50), fill: "none", stroke: col, "stroke-width": 2.2 }, svg);
  }
  svgText(svg, c.X(420), c.Y(MS.er.p50[41]) + 16, "ER only: flat, stuck", { class: "lbl2", style: "fill:var(--fg)" });
  svgText(svg, c.X(420), c.Y(MS.hio.p50[41]) - 8, "HIO: the input is not a picture yet", { class: "lbl2", style: "fill:var(--st2)" });
  const f = v => v.toFixed(4), n = MS.img.length;
  $("#eh-m1").textContent = f(MS.er.p50[89]); $("#eh-m2").textContent = f(MS.hio.p50[89]);
  $("#eh-r1").textContent = `${MS.er.ok} of ${MS.er.n}`; $("#eh-r2").textContent = `${MS.hio.ok} of ${MS.hio.n}`;
  $("#eh-i1").textContent = `${MS.img.filter(i => i.okE).length} of ${n}`; $("#eh-i2").textContent = `${MS.img.filter(i => i.okH).length} of ${n}`;
})();

// ================================================================ 5 · the lab
const LB = { st: null, hist: [], ghost: null, playing: false, raf: 0, method: "hio", start: "noise" };
const lbTotal = () => 900;
function lbReset(keepGhost = true) {
  const e = EX[S.k], beta = +$("#lb-beta").value, dM = +$("#lb-dm").value, seed = +$("#lb-seed").value;
  if (keepGhost && LB.hist.length > 1) LB.ghost = LB.hist;
  const g0 = LB.start === "guess" ? e.s0 : HIO.randomStart(1000 + seed);
  LB.st = LB.method === "hio" ? HIO.solver(g0, e.x, e.m_true + dM, 800, 100, beta) : HIO.solver(g0, e.x, e.m_true + dM, 0, 900, beta);
  LB.hist = [fit(g0, e.x)];
  lbDraw();
}
function lbDraw() {
  const e = EX[S.k], g = proj(LB.st.g);
  drawPic($("#lb-g"), g); drawSpec($("#lb-sx"), HIO.spectrum(g)); drawSpec($("#lb-x"), e.x); drawPic($("#lb-src"), e.src);
  const it = LB.st.it;
  $("#lb-it").textContent = `iteration ${it}${it === 0 ? "" : it <= LB.st.nHio ? " · HIO" : " · ER"}`;
  const c = logChart($("#lb-chart"), { H: 190, xmax: 900, ylo: 0.001, yhi: 0.3, xticks: [0, 200, 400, 600, 800, 900], erFrom: LB.method === "hio" ? 800 : undefined });
  const svg = $("#lb-chart"), idx = a => a.map((_, i) => i);
  if (LB.ghost) svgEl("path", { d: c.path(idx(LB.ghost), LB.ghost), fill: "none", stroke: "var(--k-plain)", "stroke-width": 1.4, opacity: 0.7 }, svg);
  if (LB.hist.length > 1) svgEl("path", { d: c.path(idx(LB.hist), LB.hist), fill: "none", stroke: LB.method === "hio" ? "var(--st2)" : "var(--st1)", "stroke-width": 2.2 }, svg);
  const now = LB.hist[LB.hist.length - 1];
  let t = `Fit error now <b>${now.toFixed(4)}</b>${now < 0.02 ? " (fits)" : ""}.`;
  if (LB.st.done()) t += now < 0.02 ? " This run found the digit (possibly turned 180°)." : " This run did not reach a good fit; another seed or HIO usually does.";
  if (LB.ghost) t += ` Grey: the previous run, which ended at ${LB.ghost[LB.ghost.length - 1].toFixed(4)}.`;
  $("#lb-note").innerHTML = t;
}
function lbAdvance(n) { const e = EX[S.k]; for (let k = 0; k < n && !LB.st.done(); k++) { LB.st.step(1); LB.hist.push(fit(LB.st.g, e.x)); } }
function lbTick() {
  if (!LB.playing) return;
  lbAdvance(6); lbDraw();
  if (LB.st.done()) { lbPlay(false); return; }
  LB.raf = requestAnimationFrame(lbTick);
}
function lbPlay(on) {
  LB.playing = on ?? !LB.playing;
  if (LB.playing && LB.st.done()) lbReset();
  $("#lb-play").textContent = LB.playing ? "❚❚ Pause" : "▶ Play";
  cancelAnimationFrame(LB.raf);
  if (LB.playing) LB.raf = requestAnimationFrame(lbTick);
}
$("#lb-play").onclick = () => lbPlay();
$("#lb-step").onclick = () => { lbPlay(false); lbAdvance(10); lbDraw(); };
$("#lb-reset").onclick = () => { lbPlay(false); lbReset(); };
seg($("#lb-method"), v => { LB.method = v; lbPlay(false); lbReset(); });
seg($("#lb-start"), v => { LB.start = v; lbPlay(false); lbReset(); });
for (const [id, out, f] of [["lb-beta", "lb-betav", v => (+v).toFixed(2)], ["lb-dm", "lb-dmv", v => (v > 0 ? "+" : "") + (+v).toFixed(2)], ["lb-seed", "lb-seedv", v => v]])
  $("#" + id).addEventListener("input", ev => { $("#" + out).textContent = f(ev.target.value); lbPlay(false); lbReset(); });
onExample(() => { lbPlay(false); LB.ghost = null; LB.hist = []; lbReset(false); });

// ================================================================ 6 · limits
onExample(e => {
  const twin = HIO.flip180(e.src);
  drawPic($("#lm-a"), e.src); drawPic($("#lm-b"), twin); boxed($("#lm-a")); boxed($("#lm-b"));
  { const d = HIO.rms(HIO.spectrum(e.src), HIO.spectrum(twin)); $("#lm-d").textContent = d < 1e-6 ? "0, up to rounding" : d.toExponential(1); }
});
$("#lm-dm").innerHTML = `<tr><th class="l">M error</th><th>median fit</th><th>fits</th></tr>` +
  MS.dM.map(r => `<tr${r.d === 0 ? ' class="hl"' : ""}><td class="l">${r.d > 0 ? "+" : ""}${r.d.toFixed(1)}</td><td>${r.median.toFixed(4)}</td><td>${r.good}/${r.n}</td></tr>`).join("");

// ================================================================ 7 · role + 8 report numbers
(function role() {
  const t = DATA.train, pc = v => (100 * v).toFixed(2) + "%";
  $("#rl-med").textContent = t.error_median.toFixed(4); $("#rl-p99").textContent = t.error_p99.toFixed(4); $("#rl-tr").textContent = pc(t.share_trusted);
  $("#rp-med").textContent = t.error_median.toFixed(4); $("#rp-tr").textContent = pc(t.share_trusted);
  $("#rl-g").textContent = (100 * DATA.b2.guess_err_median).toFixed(1) + "%"; $("#rl-h").textContent = (100 * DATA.b2.recon_err_median).toFixed(1) + "%";
  const s = MS.start, okc = a => a.filter(v => v !== null).length;
  $("#rl-s1").textContent = `${okc(s.guess)} of ${s.guess.length}`; $("#rl-s2").textContent = s.guessMedian;
  $("#rl-s3").textContent = `${okc(s.random)} of ${s.random.length}`; $("#rl-s4").textContent = s.randomMedian;
})();

// ================================================================ 9 · Q&A, 10 · words
const QA = [
  ["What is HIO in one sentence?", "An iterative algorithm that finds a picture whose Fourier magnitudes match the measured ones and which obeys simple picture rules, by alternating between the picture and its spectrum.",
    "It is Fienup's hybrid input-output algorithm (1982). It has no learned parameters: the same four steps (FFT, impose magnitudes, inverse FFT, impose picture rules) are repeated hundreds of times."],
  ["Why can't you just invert the Fourier transform?", "Because the phase is missing, and a picture with the right magnitudes but the wrong phase looks like noise (section 1).",
    "The inverse FFT needs both magnitude and phase. The dataset stores log magnitudes only."],
  ["Why is the answer unique?", "The digit fits in a 22×22 box: 484 unknowns against 514 independent magnitudes, plus the rule that ink is non-negative.",
    "It is unique only up to a shift and a 180° turn, which give identical magnitudes. In 2D, this kind of uniqueness holds for almost all images (it fails mainly for images that are themselves convolutions of two smaller images)."],
  ["What does β do?", "It sets how hard HIO pushes back on pixels that break the picture rules: new = old − β × output. We use 0.9, Fienup's usual range is 0.5 to 1.",
    "β = 0 would freeze the broken pixels at their old value; ER is the different rule that sets them to 0. You can try other values in section 5."],
  ["Why not just use ER?", "ER gets stuck. In our measurement 7 of 56 ER runs fitted, against 38 of 56 HIO runs with the same budget.",
    "ER never increases the error, so it cannot leave a stagnation point. HIO's feedback can, at the price of an intermediate state that is not a valid picture, so we finish with ER."],
  ["Is HIO guaranteed to find the digit?", "No. It has no convergence guarantee, so we run several starts and keep the one with the lowest round-trip error.",
    "The round-trip error (spectrum of the rebuilt picture vs the input) is the check: below 0.02 we trust the rebuild. On the training set 99.94% pass."],
  ["Does the submitted model run HIO when it predicts?", "No. HIO is used once, before training, to rebuild the training digits for augmentation. The saved model reads the spectrum directly.",
    "So HIO adds no parameters and no inference time to the submitted model. Only the alternative model B2 runs HIO at prediction time."],
  ["Why rebuild the digits at all for the submitted model?", "To augment in the digit's own domain: turn, slant, stretch and bend the digit, then compute its exact spectrum. Augmenting the spectrum directly would create images that are not valid spectra of any digit.",
    "This is source-domain augmentation; the transforms and their strengths are in section 7."],
  ["What is M and why does it matter?", "The log range: one number per image that the dataset's 0…1 scaling removed. It is needed to turn the stored values back into magnitudes, |G| = e^(M·x) − 1.",
    "A wrong M bends all magnitudes, and the best fit gets about 4 to 5× worse at an error of ±0.3 (section 6)."],
  ["What is the twin problem?", "A digit and its 180° turn have the same spectrum, so HIO may return the digit upside down.",
    "No method can resolve this from magnitudes alone. The augmentation and B2's Reader see both orientations, so the classifier does not depend on which one HIO returns."],
];
$("#qa").innerHTML = QA.map(([q, s, l]) => `<details class="qa"><summary><span class="q">${q}</span></summary><div class="a"><p class="short">${s}</p><p>${l}</p></div></details>`).join("");
const WORDS = [
  ["Fourier transform (FFT)", "Writes a picture as a sum of stripe patterns. The FFT is the fast algorithm that computes it."],
  ["magnitude", "How strong one stripe pattern is. The dataset stores the log of it, scaled to 0…1."],
  ["phase", "Where the stripes of one pattern sit. Lost in the dataset."],
  ["phase retrieval", "Rebuilding a picture from Fourier magnitudes alone."],
  ["support", "The region where the picture may have ink: here a 22×22 box in the middle of the 32×32 grid."],
  ["projection", "Moving to the nearest point that obeys a rule. Step 2 and ER's step 4 are projections."],
  ["ER (error reduction)", "Gerchberg–Saxton / Fienup's simplest method: broken pixels are set to 0. Never gets worse, often gets stuck."],
  ["HIO (hybrid input-output)", "Fienup 1982: broken pixels are pushed back, old − β × output. Escapes stagnation."],
  ["β (beta)", "HIO's feedback strength, 0.9 here."],
  ["log range M", "log(1 + total ink). Turns stored values back into magnitudes: |G| = e^(M·x) − 1."],
  ["round-trip error / fit error", "RMS difference between the rebuilt picture's spectrum (computed exactly like the dataset) and the input. Below 0.02 = trusted."],
  ["twin", "The digit turned 180°. Same spectrum, so indistinguishable."],
  ["restart / start", "One run of the algorithm from one starting picture. Several starts, best fit kept."],
  ["source-domain augmentation", "Changing the rebuilt digit and computing its new spectrum, instead of changing the spectrum."],
];
$("#words").innerHTML = WORDS.map(([w, d]) => `<dt>${w}</dt><dd>${d}</dd>`).join("");

// ================================================================ 0 · the loop at a glance (live)
(function loopAtAGlance() {
  const svg = $("#lp"), off = document.createElement("canvas"); off.width = off.height = N;
  const url = paintFn => { paintFn(off); return off.toDataURL(); };
  const KS = [0, 1, 2, 3, 4, 9, 19, 49, 99, 199, 399, 599, 799, 819, 849, 899]; // iteration shown on each lap (0-based)
  const el = (tag, a, txt) => { const n = svgEl(tag, a, svg); if (txt !== undefined) n.textContent = txt; return n; };
  const defs = el("defs", {}), mk = svgEl("marker", { id: "lpah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
  svgEl("path", { d: "M0,0 L10,5 L0,10 z", fill: "var(--fg2)" }, mk);
  const arrow = (d, lab, lx, ly, anchor = "middle") => { el("path", { d, fill: "none", stroke: "var(--fg2)", "stroke-width": 1.6, "marker-end": "url(#lpah)", class: "lp-ar" }); if (lab) el("text", { x: lx, y: ly, "text-anchor": anchor, class: "lp-al" }, lab); };
  const img = (x, y, s, boxed) => { const i = el("image", { x, y, width: s, height: s, preserveAspectRatio: "none", class: "lp-img" }); if (boxed) el("rect", { x: x + s * 5 / 32, y: y + s * 5 / 32, width: s * 22 / 32, height: s * 22 / 32, class: "lp-box" }); return i; };
  const station = (x, y, w, h) => el("rect", { x, y, width: w, height: h, rx: 8, class: "lp-st" });
  // stations
  const stS = station(8, 40, 82, 104), st1 = station(140, 14, 116, 138), st2 = station(456, 14, 222, 138), st3 = station(456, 248, 116, 138);
  const ck1 = el("rect", { x: 452, y: 154, width: 300, height: 70, rx: 8, class: "lp-ck" }), ck2 = el("rect", { x: 92, y: 272, width: 352, height: 76, rx: 8, class: "lp-ck" });
  const fin = el("rect", { x: 92, y: 392, width: 352, height: 66, rx: 8, class: "lp-fin" });
  el("text", { x: 49, y: 34, "text-anchor": "middle", class: "lp-t" }, "start");
  const iStart = img(17, 52, 64);
  el("text", { x: 49, y: 134, "text-anchor": "middle", class: "lp-s" }, "random noise");
  el("text", { x: 198, y: 30, "text-anchor": "middle", class: "lp-t" }, "current picture");
  const i1 = img(150, 40, 96, true);
  el("text", { x: 514, y: 30, "text-anchor": "middle", class: "lp-t" }, "its spectrum");
  const i2 = img(466, 40, 96);
  el("text", { x: 634, y: 30, "text-anchor": "middle", class: "lp-t" }, "input spectrum");
  const iX = img(594, 40, 80);
  el("text", { x: 579, y: 92, "text-anchor": "middle", class: "lp-s" }, "vs");
  el("text", { x: 634, y: 136, "text-anchor": "middle", class: "lp-s" }, "(given, fixed)");
  el("text", { x: 514, y: 264, "text-anchor": "middle", class: "lp-t" }, "new picture");
  const i3 = img(466, 274, 96, true);
  // check texts
  el("text", { x: 466, y: 172, class: "lp-t" }, "CHECK 1 · does it match the input?");
  const c1v = el("text", { x: 466, y: 191, class: "lp-v" }, "");
  el("text", { x: 466, y: 214, class: "lp-s" }, "FIX ② keep the phase, use the measured sizes");
  const c1b = el("text", { x: 738, y: 194, "text-anchor": "end", class: "lp-badge" }, "");
  el("text", { x: 106, y: 292, class: "lp-t" }, "CHECK 2 · ink inside the box, never negative?");
  const c2v = el("text", { x: 106, y: 312, class: "lp-v" }, "");
  const c2f = el("text", { x: 106, y: 336, class: "lp-s" }, "");
  const c2b = el("text", { x: 430, y: 314, "text-anchor": "end", class: "lp-badge" }, "");
  el("text", { x: 106, y: 412, class: "lp-t" }, "FINAL CHECK · round-trip error below 0.02?");
  const fv = el("text", { x: 106, y: 434, class: "lp-v" }, "");
  const fs = el("text", { x: 106, y: 450, class: "lp-s" }, "");
  const fb = el("text", { x: 430, y: 436, "text-anchor": "end", class: "lp-badge" }, "");
  const iOut = img(472, 392, 66);
  el("text", { x: 548, y: 410, class: "lp-t" }, "rebuilt digit");
  el("text", { x: 548, y: 428, class: "lp-s" }, "→ B2: the Reader classifies it");
  el("text", { x: 548, y: 444, class: "lp-s" }, "→ submitted CNN: redrawn for training");
  // arrows
  arrow("M 92 96 L 136 96");
  arrow("M 258 96 L 452 96", "① Fourier transform", 355, 88);
  arrow("M 514 226 L 514 246", "③ inverse transform", 506, 241, "end");
  arrow("M 454 330 L 448 330");
  arrow("M 198 270 L 198 156", "next round", 190, 214, "end");
  arrow("M 250 350 L 250 388", "after the last round", 258, 374, "start");
  arrow("M 446 425 L 466 425");
  // centre counter
  const rTxt = el("text", { x: 330, y: 206, "text-anchor": "middle", class: "lp-round" }, "");
  const rSub = el("text", { x: 330, y: 226, "text-anchor": "middle", class: "lp-s" }, "");
  // the travelling dot
  const loopPath = el("path", { d: "M 198 96 L 514 96 L 514 196 L 514 322 L 250 322 L 198 322 L 198 96", fill: "none", stroke: "none" });
  const dot = el("circle", { r: 6, class: "lp-dot" });
  const LEN = loopPath.getTotalLength();
  const near = [[st1, 198, 96], [st2, 514, 96], [ck1, 514, 196], [st3, 514, 322], [ck2, 250, 322]];

  const L = { k: 0, lap: 0, st: null, e: null, playing: !reduced, t0: null, raf: 0, done: false, hold: 0 };
  function restart() {
    const e = EX[S.k];
    L.e = e; L.lap = 0; L.k = KS[0]; L.done = false; L.hold = 0;
    L.g0 = HIO.randomStart(1001);
    L.st = HIO.solver(L.g0, e.x, e.m_true, 800, 100, 0.9);
    iStart.setAttribute("href", url(c => drawPic(c, L.g0)));
    iX.setAttribute("href", url(c => drawSpec(c, e.x)));
    show();
  }
  function show() {
    const e = L.e, st = L.st;
    st.step(L.k - st.it); // advance the real solver to iteration k
    const g = Float32Array.from(st.g), a = anatomy(g, e.x, e.m_true), sc = Math.max(absMax(g), absMax(a.out));
    i1.setAttribute("href", url(c => drawDiv(c, g, sc)));
    i2.setAttribute("href", url(c => drawSpec(c, a.showMag)));
    i3.setAttribute("href", url(c => drawDiv(c, a.out, sc)));
    const d1 = HIO.rms(a.showMag, e.x), ok1 = d1 < 0.01;
    let outside = 0, neg = 0, tot = 0;
    for (let i = 0; i < N * N; i++) { const v = Math.abs(a.out[i]); tot += v; if (!HIO.SUPPORT[i]) outside += v; else if (a.out[i] < 0) neg += v; }
    const sh2 = (outside + neg) / tot, ok2 = sh2 < 0.02, er = L.k >= 800;
    c1v.textContent = `differs by ${d1.toFixed(3)} ${ok1 ? "(matches)" : "(no match yet)"}`;
    c1b.textContent = ok1 ? "✓" : "✗"; c1b.setAttribute("class", "lp-badge " + (ok1 ? "ok" : "bad")); ck1.setAttribute("class", "lp-ck " + (ok1 ? "ok" : "bad"));
    c2v.textContent = `${(100 * outside / tot).toFixed(0)}% of ink outside, ${(100 * neg / tot).toFixed(0)}% negative`;
    c2f.textContent = er ? "FIX ④ ER: set the broken pixels to 0 (clean-up)" : "FIX ④ HIO: push the broken pixels back (old − 0.9 × new)";
    c2b.textContent = ok2 ? "✓" : "✗"; c2b.setAttribute("class", "lp-badge " + (ok2 ? "ok" : "bad")); ck2.setAttribute("class", "lp-ck " + (ok2 ? "ok" : "bad"));
    rTxt.textContent = `round ${L.k + 1}`;
    rSub.textContent = `of 900 · ${er ? "ER clean-up" : "HIO"}${L.lap >= 5 && L.k > KS[L.lap - 1] + 1 ? " · skipped ahead" : ""}`;
    if (L.done) {
      const pic = st.step(1e9).picture(), err = HIO.fitError(pic, e.x), ok = err < 0.02;
      fv.textContent = `round-trip error ${err.toFixed(4)}`; fs.textContent = ok ? "trusted: it really produces the input spectrum" : "not trusted: try another start, keep the best";
      fb.textContent = ok ? "✓" : "✗"; fb.setAttribute("class", "lp-badge " + (ok ? "ok" : "bad")); fin.setAttribute("class", "lp-fin on " + (ok ? "ok" : "bad"));
      iOut.setAttribute("href", url(c => drawPic(c, HIO.centre(pic))));
    } else {
      fv.textContent = "waits for the last round"; fs.textContent = ""; fb.textContent = ""; fin.setAttribute("class", "lp-fin"); iOut.removeAttribute("href");
    }
  }
  function nextLap() {
    if (L.done) { restart(); return; }
    L.lap++;
    if (L.lap >= KS.length) { L.done = true; L.k = 899; show(); return; }
    L.k = KS[L.lap]; show();
  }
  const lapMs = () => (L.lap < 5 ? 2200 : 1300);
  function frame(ts) {
    if (!L.playing) return;
    if (!svg.isConnected) return;
    if (L.t0 === null) L.t0 = ts;
    const dur = L.done ? 4000 : lapMs(), f = (ts - L.t0) / dur;
    if (f >= 1) { L.t0 = ts; nextLap(); }
    if (!L.done) {
      const p = loopPath.getPointAtLength(Math.min(f, 1) * LEN);
      dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y); dot.style.display = "";
      near.forEach(([r, x, y]) => r.classList.toggle("act", Math.hypot(p.x - x, p.y - y) < 46));
    } else { dot.style.display = "none"; near.forEach(([r]) => r.classList.remove("act")); }
    L.raf = requestAnimationFrame(frame);
  }
  function play(on) {
    L.playing = on; $("#lp-play").textContent = on ? "❚❚ Pause" : "▶ Play";
    cancelAnimationFrame(L.raf); L.t0 = null;
    if (on) L.raf = requestAnimationFrame(frame);
  }
  $("#lp-play").onclick = () => play(!L.playing);
  $("#lp-step").onclick = () => { play(false); nextLap(); dot.style.display = "none"; near.forEach(([r]) => r.classList.remove("act")); };
  $("#lp-restart").onclick = () => { restart(); if (L.playing) play(true); };
  onExample(() => { restart(); play(L.playing); });
  if (reduced) { $("#lp-play").textContent = "▶ Play"; dot.style.display = "none"; }
})();

// ---------------------------------------------------------------- start
pick(0);
