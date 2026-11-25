"use strict";
// ---------------------------------------------------------------- basics
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const sg = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? "−" : "") + s; }; // real minus sign
const pct = (v, d = 0) => (100 * v).toFixed(d) + "%";
const CL = DATA.classes, DG = DATA.digits;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const MARK = "#ff9a3c";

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
      dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 128; // light text means a dark surface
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
function press(el, v) { $$("button", el).forEach(x => x.setAttribute("aria-pressed", x.dataset.v === String(v))); }
function seg(el, onChange) {
  el.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; press(el, b.dataset.v); onChange(b.dataset.v); });
}

// ---------------------------------------------------------------- colours for image-like data
function ramp(stops) {
  return t => {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i, a = stops[i], b = stops[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}
const NEG = ramp([[24, 24, 26], [28, 92, 171], [134, 182, 239]]), POS = ramp([[24, 24, 26], [190, 60, 40], [250, 190, 160]]);
const GRAY = t => { const v = 255 * Math.max(0, Math.min(1, t)); return [v, v, v]; };
const PAPER = t => { const v = 255 * (1 - Math.max(0, Math.min(1, t))); return [v, v, v]; };
const DIV = t => (t < 0 ? NEG(-t) : POS(t)); // t in [-1, 1], dark neutral at 0
const css = c => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
const ink = c => (lum(c) > 0.55 ? "#111" : "#fff");

function paint(canvas, data, off, colourOf) { // 32 x 32 values, one canvas pixel each
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(32, 32);
  for (let i = 0; i < 1024; i++) {
    const c = colourOf(data[off + i]);
    im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
function range(data, off = 0, n = data.length) {
  let lo = Infinity, hi = -Infinity;
  for (let i = off; i < off + n; i++) { const v = data[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}
const maxAbs = (data, off, n) => { const [lo, hi] = range(data, off, n); return Math.max(Math.abs(lo), Math.abs(hi)) || 1; };
function grid3(el, vals, colourOf, text) {
  el.innerHTML = Array.from(vals, (v, i) => {
    if (v == null) return `<span class="pad0">0</span>`;
    const c = colourOf(v, i);
    return `<span style="background:${css(c)};color:${ink(c)}">${text(v)}</span>`;
  }).join("");
}

// ---------------------------------------------------------------- data and state
const K1 = Core.f32(DATA.k1), K2 = Core.f32(DATA.k2), BN1 = Core.bnParams(Core.f32(DATA.bn1));
const IMG = Core.bytes(DATA.images), SRC = Core.bytes(DATA.sources), NS = DATA.samples.length;
const image = i => Float32Array.from(IMG.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const digit = i => Float32Array.from(SRC.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const sd = f => Core.sigma(BN1, f);
const kernel = f => K1.subarray(f * 9, f * 9 + 9);

// Statistics of the convolution output over all embedded images: per image and filter the sum, the sum of
// squares and the number of values that are positive after batch norm (learned values).
const STAT = { sum: new Float64Array(NS * 32), sq: new Float64Array(NS * 32), pos: new Float64Array(NS * 32) };
for (let i = 0; i < NS; i++) {
  const c = Core.conv3x3(image(i), 1, 32, 32, K1, 32);
  for (let f = 0; f < 32; f++) {
    const { a, b } = Core.affine(BN1, f);
    let s = 0, q = 0, p = 0;
    for (let j = f * 1024; j < (f + 1) * 1024; j++) { const v = c[j]; s += v; q += v * v; if (a * v + b > 0) p++; }
    STAT.sum[i * 32 + f] = s; STAT.sq[i * 32 + f] = q; STAT.pos[i * 32 + f] = p;
  }
}

const S = { sample: 0, f: 0, px: [16, 16], hover: null, gamma: null, beta: null };
let X, CONV, RELU1; // input, conv output of all 32 filters, block output of all 32 filters (learned values)
const cur = { conv: null, bn: new Float32Array(1024), relu: new Float32Array(1024), mC: 1, mB: 1 };
const gam = () => (S.gamma == null ? BN1.gamma[S.f] : S.gamma), bet = () => (S.beta == null ? BN1.beta[S.f] : S.beta);
const changed = () => S.gamma != null || S.beta != null;
const P = () => S.hover || S.px;
const views = [], pixelViews = [];
const renderAll = () => { views.forEach(v => v()); pixelViews.forEach(v => v()); };
const renderPixel = () => pixelViews.forEach(v => v());

function computeSample() {
  X = image(S.sample); CONV = Core.conv3x3(X, 1, 32, 32, K1, 32); RELU1 = Core.bnRelu(CONV, BN1).relu;
}
function computeFilter() {
  const f = S.f, { a, b } = Core.affine(BN1, f, gam(), bet());
  cur.conv = CONV.subarray(f * 1024, (f + 1) * 1024);
  for (let i = 0; i < 1024; i++) { const y = a * cur.conv[i] + b; cur.bn[i] = y; cur.relu[i] = y > 0 ? y : 0; }
  cur.mC = maxAbs(cur.conv, 0, 1024); cur.mB = maxAbs(cur.bn, 0, 1024);
}
function pickPixel() { // start on the strongest response of this filter
  let best = 0; const d = Math.max(...cur.relu) > 0 ? cur.relu : cur.bn;
  for (let i = 1; i < 1024; i++) if (d[i] > d[best]) best = i;
  S.px = [Math.floor(best / 32), best % 32]; S.hover = null;
}
function setSample(i) { S.sample = i; computeSample(); computeFilter(); pickPixel(); renderAll(); }
function setFilter(f) { S.f = f; S.gamma = S.beta = null; computeFilter(); pickPixel(); renderAll(); }
function setParams(g, b) { S.gamma = g; S.beta = b; computeFilter(); renderAll(); }
function setHover(p) { S.hover = p; renderPixel(); }
function pin(p) { S.px = p; S.hover = null; renderPixel(); }
function cellAt(el, e, n = 32) {
  const b = el.getBoundingClientRect();
  return [Math.max(0, Math.min(n - 1, Math.floor((e.clientY - b.top) / b.height * n))), Math.max(0, Math.min(n - 1, Math.floor((e.clientX - b.left) / b.width * n)))];
}

// ---------------------------------------------------------------- 1: the block at a glance
const PICK = CL.map((_, k) => DATA.samples.findIndex(s => s.y === k && s.pred === k && !s.junk));
$("#thumbs").innerHTML = PICK.map((i, k) => `<button class="thumb" data-i="${i}" aria-pressed="false" aria-label="class ${CL[k]}, digit ${DG[CL[k]]}"><canvas width="32" height="32"></canvas>${CL[k]} = ${DG[CL[k]]}</button>`).join("");
$$("#thumbs button").forEach(b => paint($("canvas", b), digit(+b.dataset.i), 0, PAPER));
$("#thumbs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setSample(+b.dataset.i); });
$("#fgrid").innerHTML = Array.from({ length: 32 }, (_, f) => `<button data-f="${f}" aria-pressed="false" aria-label="filter ${f + 1}"><canvas width="32" height="32"></canvas></button>`).join("");
$("#fgrid").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setFilter(+b.dataset.f); });
$("#fgrid").addEventListener("mousemove", e => { const b = e.target.closest("button"); if (b) showTip(`filter ${+b.dataset.f + 1}`, e); else hideTip(); });
$("#fgrid").addEventListener("mouseleave", hideTip);
let gridFor = -1;
views.push(function drawFlow() {
  const cv = p => $(`.pn[data-p="${p}"] canvas`);
  paint(cv("in"), X, 0, GRAY);
  paint(cv("conv"), cur.conv, 0, v => DIV(v / cur.mC));
  paint(cv("bn"), cur.bn, 0, v => DIV(v / cur.mB));
  paint(cv("relu"), cur.relu, 0, v => DIV(v / cur.mB));
  $("#t-conv").textContent = `filter ${S.f + 1} of 32`;
  $$("#thumbs button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.i === S.sample));
  $$("#fgrid button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.f === S.f));
  if (gridFor !== S.sample) {
    gridFor = S.sample;
    $$("#fgrid button").forEach(b => { const f = +b.dataset.f, hi = maxAbs(RELU1, f * 1024, 1024); paint($("canvas", b), RELU1, f * 1024, v => POS(v / hi)); });
  }
});
pixelViews.push(function drawMarks() {
  const [r, c] = P(), i = r * 32 + c, x = X[i], cv = cur.conv[i], bn = cur.bn[i], rl = cur.relu[i];
  $$("#flow .mk").forEach(m => { m.style.left = c / 32 * 100 + "%"; m.style.top = r / 32 * 100 + "%"; });
  $("#v-in").textContent = sg(x, 3); $("#v-conv").textContent = sg(cv, 3); $("#v-bn").textContent = sg(bn, 3); $("#v-relu").textContent = sg(rl, 3);
  $("#trace").innerHTML = `<b>Pixel at row ${r}, column ${c}.</b> The 3×3 patch around it, multiplied with filter ${S.f + 1} and summed, gives <span class="mono">${sg(cv, 3)}</span>.
    Batch norm rescales that to <span class="mono">${sg(bn, 3)}</span>.
    ${bn > 0 ? `That is positive, so ReLU passes it on unchanged: <span class="mono">${sg(rl, 3)}</span>. The filter found its pattern here.` : `That is not positive, so ReLU outputs <span class="mono">0</span>. The filter did not find its pattern here.`}
    ${changed() ? `<span class="modchip">γ and β were changed by you</span> <button class="link" id="trace-reset">reset</button>` : ""}`;
  const rs = $("#trace-reset"); if (rs) rs.onclick = () => setParams(null, null);
});
$$("#flow .map").forEach(m => {
  m.addEventListener("mousemove", e => setHover(cellAt(m, e)));
  m.addEventListener("mouseleave", () => setHover(null));
  m.addEventListener("click", e => pin(cellAt(m, e)));
});

// ---------------------------------------------------------------- 2a: one output value by hand
const baseIn = document.createElement("canvas"), baseOut = document.createElement("canvas");
baseIn.width = baseIn.height = 306; baseOut.width = baseOut.height = 288;
let reveal = 1024, slideRaf = null; // output pixels produced so far by the sliding animation
views.push(function buildBases() {
  const q = 9; let ctx = baseIn.getContext("2d");
  ctx.clearRect(0, 0, 306, 306);
  for (let pr = 0; pr < 34; pr++)
    for (let pc = 0; pc < 34; pc++) {
      const inside = pr >= 1 && pr <= 32 && pc >= 1 && pc <= 32;
      if (inside) { ctx.fillStyle = css(GRAY(X[(pr - 1) * 32 + pc - 1])); ctx.fillRect(pc * q, pr * q, q, q); }
      else {
        ctx.fillStyle = "rgba(128,128,128,.25)"; ctx.fillRect(pc * q, pr * q, q, q);
        ctx.strokeStyle = "rgba(128,128,128,.8)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pc * q + 1, pr * q + q - 1); ctx.lineTo(pc * q + q - 1, pr * q + 1); ctx.stroke();
      }
    }
  ctx = baseOut.getContext("2d");
  for (let i = 0; i < 1024; i++) { ctx.fillStyle = css(DIV(cur.conv[i] / cur.mC)); ctx.fillRect((i % 32) * q, Math.floor(i / 32) * q, q, q); }
  $("#c-outcap").textContent = `output of filter ${S.f + 1} (before batch norm)`;
  $("#c-klab").textContent = `filter ${S.f + 1}`;
});
pixelViews.push(function drawHand() {
  const [r, c] = P(), q = 9, k = kernel(S.f), km = maxAbs(k, 0, 9);
  let ctx = $("#c-in").getContext("2d");
  ctx.clearRect(0, 0, 306, 306); ctx.drawImage(baseIn, 0, 0);
  ctx.strokeStyle = MARK; ctx.lineWidth = 3; ctx.strokeRect(c * q + 1.5, r * q + 1.5, 3 * q - 3, 3 * q - 3);
  ctx = $("#c-out").getContext("2d");
  ctx.clearRect(0, 0, 288, 288); ctx.drawImage(baseOut, 0, 0);
  if (reveal < 1024) { // cover what the sliding filter has not produced yet
    const row = Math.floor(reveal / 32), col = reveal % 32;
    ctx.fillStyle = "rgba(24,24,26,.9)"; ctx.fillRect(col * q, row * q, 288 - col * q, q); ctx.fillRect(0, (row + 1) * q, 288, 288 - (row + 1) * q);
  }
  ctx.strokeStyle = MARK; ctx.lineWidth = 2; ctx.strokeRect(c * q - 1, r * q - 1, q + 2, q + 2);
  const patch = [], prod = [];
  for (let dr = -1; dr <= 1; dr++)
    for (let dc = -1; dc <= 1; dc++) {
      const rr = r + dr, cc = c + dc, inside = rr >= 0 && rr < 32 && cc >= 0 && cc < 32;
      patch.push(inside ? X[rr * 32 + cc] : null); prod.push((inside ? X[rr * 32 + cc] : 0) * k[(dr + 1) * 3 + dc + 1]);
    }
  const pm = Math.max(...prod.map(Math.abs)) || 1;
  grid3($("#c-patch"), patch, GRAY, v => v.toFixed(2));
  grid3($("#c-kernel"), k, v => DIV(v / km), v => sg(v));
  grid3($("#c-prod"), prod, v => DIV(v / pm), v => sg(v, 3));
  $("#c-pos").textContent = `row ${r}, column ${c}`;
  $("#c-sum").textContent = sg(cur.conv[r * 32 + c], 3);
});
for (const id of ["#c-in", "#c-out"]) {
  const el = $(id), at = e => { // the input canvas has the extra border: 34 cells per side
    if (id === "#c-out") return cellAt(el, e);
    const [pr, pc] = cellAt(el, e, 34); return [Math.max(0, Math.min(31, pr - 1)), Math.max(0, Math.min(31, pc - 1))];
  };
  el.addEventListener("mousemove", e => { if (!slideRaf) setHover(at(e)); });
  el.addEventListener("mouseleave", () => { if (!slideRaf) setHover(null); });
  el.addEventListener("click", e => { stopSlide(); pin(at(e)); });
}
function stopSlide() { if (slideRaf) cancelAnimationFrame(slideRaf); slideRaf = null; reveal = 1024; $("#c-slide").textContent = "▶ Slide the filter"; }
$("#c-slide").onclick = () => {
  if (slideRaf) { stopSlide(); setHover(null); return; }
  $("#c-slide").textContent = "❚❚ Stop"; reveal = 0;
  const step = () => {
    reveal = Math.min(1024, reveal + (reduced ? 1024 : 3));
    const p = Math.min(1023, reveal);
    if (reveal >= 1024) { stopSlide(); setHover(null); return; }
    slideRaf = requestAnimationFrame(step); setHover([Math.floor(p / 32), p % 32]);
  };
  slideRaf = requestAnimationFrame(step);
};

// ---------------------------------------------------------------- 2b: edit the kernel
const PRESET = {
  vert: [-0.5, 0, 0.5, -1, 0, 1, -0.5, 0, 0.5], horiz: [-0.5, -1, -0.5, 0, 0, 0, 0.5, 1, 0.5], blur: Array(9).fill(0.11),
  sharp: [0, -0.5, 0, -0.5, 3, -0.5, 0, -0.5, 0], ident: [0, 0, 0, 0, 1, 0, 0, 0, 0],
};
const KL = { k: Float32Array.from(PRESET.vert), preset: "vert", input: "digit" };
$("#kedit").innerHTML = Array.from({ length: 9 }, (_, i) => `<span tabindex="0" role="slider" aria-label="weight ${i + 1}" data-i="${i}"></span>`).join("");
function drawKL() {
  if (KL.preset === "learned") KL.k.set(kernel(S.f));
  $("#k-learned").textContent = `Learned filter ${S.f + 1}`;
  const x = KL.input === "digit" ? digit(S.sample) : X, out = Core.conv3x3(x, 1, 32, 32, KL.k, 1), m = maxAbs(out, 0, 1024), km = Math.max(maxAbs(KL.k, 0, 9), 0.01);
  paint($("#k-in"), x, 0, KL.input === "digit" ? PAPER : GRAY);
  paint($("#k-out"), out, 0, v => DIV(v / m));
  paint($("#k-relu"), out, 0, v => DIV(Math.max(0, v) / m));
  $$("#kedit span").forEach((s, i) => { const c = DIV(KL.k[i] / km); s.style.background = css(c); s.style.color = ink(c); s.textContent = sg(KL.k[i]); s.setAttribute("aria-valuenow", KL.k[i].toFixed(2)); });
  const sum = KL.k.reduce((a, b) => a + b, 0), what = KL.input === "digit" ? "ink" : "brightness";
  let neg = 0; for (const v of out) if (v < 0) neg++;
  const tail = ` The ReLU removes the ${pct(neg / 1024)} of the output that is negative.`;
  $("#k-note").innerHTML = {
    vert: `Negative weights on the left, positive on the right. The output is <b>positive (red)</b> where there is more ${what} on the right than on the left, that is on the left side of a stroke, and <b>negative (blue)</b> on its right side. On a flat area the products cancel, because the weights add up to 0.` + tail,
    horiz: `Negative weights on top, positive below: red where there is more ${what} below than above (the upper side of a stroke), blue on the lower side. A vertical stroke gives almost nothing.` + tail,
    blur: `All nine weights are 0.11, about 1/9: each output pixel is the average of its neighbourhood. Nothing is detected, the image only gets softer. No weight is negative, so the ReLU has nothing to remove.`,
    sharp: `A large positive centre with negative neighbours: a pixel is strengthened when it differs from its surroundings. The weights add up to 1, so a flat area keeps its value.` + tail,
    ident: `Only the centre weight is 1, so the output is exactly the input. A good check that you read the arithmetic correctly.`,
    learned: `Filter ${S.f + 1} as training left it. Its weights add up to ${sg(sum)}: ${Math.abs(sum) < 0.1 ? "close to 0, so it reacts to differences between neighbouring pixels and hardly to overall brightness" : sum > 0 ? "positive, so it also passes on part of the local brightness" : "negative, so bright regions push its output below 0"}. It was trained on spectra, not on handwriting: switch the input to Spectrum to see what it responds to in the real data.` + tail,
    custom: `Your own kernel. Its weights add up to ${sg(sum)}${Math.abs(sum) < 0.005 ? ", so flat areas give exactly 0 and only differences show" : ""}.` + tail,
  }[KL.preset];
}
views.push(drawKL);
seg($("#k-presets"), v => { KL.preset = v; if (v !== "learned") KL.k.set(PRESET[v]); drawKL(); });
seg($("#k-input"), v => { KL.input = v; drawKL(); });
function setWeight(i, v) {
  KL.k[i] = Math.max(-3, Math.min(3, Math.round(v * 100) / 100)); KL.preset = "custom"; press($("#k-presets"), "custom"); drawKL();
}
$$("#kedit span").forEach(s => {
  const i = +s.dataset.i; let y0 = 0, v0 = 0, drag = false;
  s.addEventListener("pointerdown", e => { drag = true; y0 = e.clientY; v0 = KL.k[i]; s.classList.add("drag"); s.setPointerCapture(e.pointerId); e.preventDefault(); s.focus(); });
  s.addEventListener("pointermove", e => { if (drag) setWeight(i, v0 + (y0 - e.clientY) * 0.02); });
  const end = () => { drag = false; s.classList.remove("drag"); };
  s.addEventListener("pointerup", end); s.addEventListener("pointercancel", end);
  s.addEventListener("dblclick", () => setWeight(i, 0));
  s.addEventListener("keydown", e => {
    const d = { ArrowUp: 0.05, ArrowRight: 0.05, ArrowDown: -0.05, ArrowLeft: -0.05 }[e.key];
    if (d) { e.preventDefault(); setWeight(i, KL.k[i] + d); }
  });
});

// ---------------------------------------------------------------- 2c: padding and stride
const PS = { pad: "same", stride: 1, pos: 0, hold: false };
function psGeom() { const n = 7, p = PS.pad === "same" ? 1 : 0, s = PS.stride, N = n + 2 * p, out = Math.floor((N - 3) / s) + 1; return { n, p, s, N, out }; }
function drawPS() {
  const { n, p, s, N, out } = psGeom(), q = 22, x0 = 16 + (9 - N) * q / 2, y0 = 8 + (9 - N) * q / 2, X0 = 470 + (7 - out) * q / 2, Y0 = 30 + (7 - out) * q / 2;
  const pos = PS.pos % (out * out), orow = Math.floor(pos / out), ocol = pos % out, wr = orow * s, wc = ocol * s;
  let h = "";
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++) {
      const isPad = r < p || c < p || r >= N - p || c >= N - p;
      h += `<rect class="${isPad ? "padc" : "cell"}" x="${x0 + c * q + 1}" y="${y0 + r * q + 1}" width="${q - 2}" height="${q - 2}" rx="2"/>`;
      if (isPad) h += `<text x="${x0 + c * q + q / 2}" y="${y0 + r * q + q / 2 + 4}" text-anchor="middle" style="font-size:10px">0</text>`;
    }
  for (let r = 0; r < out; r++)
    for (let c = 0; c < out; c++) {
      const i = r * out + c;
      h += `<rect class="cell ocell ${i === pos ? "cur" : i < pos ? "done" : ""}" data-i="${i}" x="${X0 + c * q + 1}" y="${Y0 + r * q + 1}" width="${q - 2}" height="${q - 2}" rx="2"/>`;
    }
  const wx = x0 + wc * q, wy = y0 + wr * q, ox = X0 + ocol * q, oy = Y0 + orow * q;
  h += `<polygon points="${wx + 3 * q},${wy} ${ox + 1},${oy + 1} ${ox + 1},${oy + q - 1} ${wx + 3 * q},${wy + 3 * q}" fill="color-mix(in srgb, ${MARK} 14%, transparent)" style="pointer-events:none"/>
    <rect class="win" x="${wx}" y="${wy}" width="${3 * q}" height="${3 * q}" rx="3" style="pointer-events:none"/>
    <text class="fgt" x="${16 + 9 * q / 2}" y="228" text-anchor="middle">input 7×7${p ? " + 1 pixel of zeros on every side" : ", no padding"}</text>
    <text class="fgt" x="${470 + 7 * q / 2}" y="228" text-anchor="middle">output ${out}×${out}</text>
    <text x="340" y="24" text-anchor="middle">3×3 window, moves ${s} pixel${s > 1 ? "s" : ""} per step</text>`;
  $("#ps").innerHTML = h;
  $("#ps-formula").innerHTML = `output size = ⌊(n + 2p − k) / s⌋ + 1 = ⌊(7 + 2·${p} − 3) / ${s}⌋ + 1 = <b>${out}</b>`;
  $("#ps-note").innerHTML = PS.pad === "same" && s === 1
    ? `This is our setting: the output is as large as the input. In the real layer n = 32, so ⌊(32 + 2 − 3) / 1⌋ + 1 = 32. The network shrinks the maps with max pooling instead, after blocks 2, 4 and 5.`
    : PS.pad === "valid" && s === 1 ? `Without padding the window cannot be centred on an edge pixel, so each convolution loses one pixel on every side: 32 would become 30, then 28. The outermost pixels would also be used by fewer windows than the others.`
      : `With stride 2 the window skips every second position, so the output is about half as large. This is another way to shrink a map; we use max pooling for that.`;
}
seg($("#ps-pad"), v => { PS.pad = v; PS.pos = 0; drawPS(); });
seg($("#ps-stride"), v => { PS.stride = +v; PS.pos = 0; drawPS(); });
$("#ps").addEventListener("mousemove", e => { const c = e.target.closest(".ocell"); if (c) { PS.hold = true; if (PS.pos !== +c.dataset.i) { PS.pos = +c.dataset.i; drawPS(); } } });
$("#ps").addEventListener("mouseleave", () => { PS.hold = false; });
if (!reduced) setInterval(() => { if (!PS.hold && !document.hidden) { PS.pos++; drawPS(); } }, 520);
drawPS();

// ---------------------------------------------------------------- 2d: many filters, many input maps
const CONVL = [{ cin: 1, cout: 32, hw: 32 }, { cin: 32, cout: 32, hw: 32 }, { cin: 32, cout: 64, hw: 16 }, { cin: 64, cout: 64, hw: 16 }, { cin: 64, cout: 128, hw: 8 }];
function drawCh(i) {
  const { cin, cout, hw } = CONVL[i], per = 9 * cin, total = per * cout, pos = hw * hw;
  const stack = (x, y, size, n, colour, grid) => {
    const m = Math.min(n, 6); let h = "";
    for (let j = m - 1; j >= 0; j--) {
      h += `<rect x="${x + j * 7}" y="${y - j * 7}" width="${size}" height="${size}" rx="3" fill="var(--cardc)" stroke="${colour}" stroke-width="1.3"/>
        <rect x="${x + j * 7}" y="${y - j * 7}" width="${size}" height="${size}" rx="3" fill="color-mix(in srgb, ${colour} ${j === 0 ? 22 : 10}%, transparent)"/>`;
    }
    if (grid) for (let g = 1; g < 3; g++) h += `<line x1="${x + g * size / 3}" y1="${y}" x2="${x + g * size / 3}" y2="${y + size}" stroke="${colour}"/><line x1="${x}" y1="${y + g * size / 3}" x2="${x + size}" y2="${y + g * size / 3}" stroke="${colour}"/>`;
    return h;
  };
  const arrow = (x1, x2, y) => `<line x1="${x1}" y1="${y}" x2="${x2 - 6}" y2="${y}" stroke="var(--fg2)" stroke-width="1.3"/><path d="M${x2},${y}l-8,-4v8z" fill="var(--fg2)"/>`;
  $("#ch").innerHTML = stack(40, 50, 84, cin, "var(--k-plain)") + arrow(180, 268, 92) + stack(280, 68, 48, cin, "var(--k-conv)", true) + arrow(384, 480, 92) + stack(492, 50, 84, cout, "var(--k-conv)")
    + `<text class="fgt" x="82" y="152" text-anchor="middle">${cin} input map${cin > 1 ? "s" : ""}, ${hw}×${hw}</text>
       <text class="fgt" x="304" y="152" text-anchor="middle">one filter: 3 × 3 × ${cin} = ${fmt(per)} weights</text>
       <text x="304" y="167" text-anchor="middle">the layer has ${cout} of these</text>
       <text class="fgt" x="534" y="152" text-anchor="middle">${cout} output maps, ${hw}×${hw}</text>
       <text x="534" y="167" text-anchor="middle">one per filter</text>`;
  const dense = pos * cin * pos * cout;
  $("#ch-nums").innerHTML = `
    <div><b>${fmt(per)}</b>weights in one filter<br><span class="mono">3 × 3 × ${cin}</span></div>
    <div><b>${fmt(total)}</b>weights in the layer<br><span class="mono">${fmt(per)} × ${cout} filters</span></div>
    <div><b>${pct(total / DATA.total_params, 1)}</b>of the network's ${fmt(DATA.total_params)} trained weights</div>
    <div><b>${fmt(pos * total)}</b>multiply-adds per image<br><span class="mono">${hw} × ${hw} positions × ${fmt(total)}</span></div>
    <div><b>${fmt(per)}</b>multiplications for one output value</div>
    <div><b>${dense >= 1e9 ? (dense / 1e9).toFixed(2) + " billion" : (dense / 1e6).toFixed(1) + " million"}</b>weights a Dense layer would need for the same input and output<br><span class="mono">${fmt(pos * cin)} × ${fmt(pos * cout)}</span></div>`;
}
seg($("#ch-layer"), v => drawCh(+v));
drawCh(0);

// Conv 2 with real numbers: how the 32 maps of block 1 add up to one value of block 2 (same filter number, marked pixel).
pixelViews.push(function drawContrib() {
  const [r, c] = P(), f = S.f, parts = new Float32Array(32);
  for (let ci = 0; ci < 32; ci++) {
    const k = (f * 32 + ci) * 9; let s = 0;
    for (let dr = -1; dr <= 1; dr++)
      for (let dc = -1; dc <= 1; dc++) {
        const rr = r + dr, cc = c + dc;
        if (rr >= 0 && rr < 32 && cc >= 0 && cc < 32) s += K2[k + (dr + 1) * 3 + dc + 1] * RELU1[ci * 1024 + rr * 32 + cc];
      }
    parts[ci] = s;
  }
  const total = parts.reduce((a, b) => a + b, 0), m = maxAbs(parts, 0, 32), L = 34, bw = (646 - L) / 32, mid = 62, hh = 46;
  let h = `<line class="axisl" x1="${L}" y1="${mid}" x2="646" y2="${mid}"/><text x="${L - 6}" y="${mid + 4}" text-anchor="end">0</text>
    <text x="${L - 6}" y="${mid - hh + 4}" text-anchor="end">${sg(m, 1)}</text><text x="${L - 6}" y="${mid + hh + 4}" text-anchor="end">${sg(-m, 1)}</text>`;
  for (let ci = 0; ci < 32; ci++) {
    const v = parts[ci], hgt = Math.abs(v) / m * hh, x = L + ci * bw + 2;
    h += `<g class="cb" data-i="${ci}"><rect x="${L + ci * bw}" y="${mid - hh}" width="${bw}" height="${2 * hh}" fill="transparent"/>
      <rect x="${x}" y="${v >= 0 ? mid - hgt : mid}" width="${bw - 4}" height="${Math.max(hgt, 0.5)}" rx="2" fill="${v >= 0 ? "#d2553f" : "#3b82d8"}"/></g>`;
  }
  h += `<text x="${L}" y="126">input map 1</text><text x="646" y="126" text-anchor="end">input map 32</text>`;
  $("#contrib").innerHTML = h;
  $("#contrib-title").textContent = `Conv 2 with real numbers: 288 multiplications for one value`;
  $("#contrib-note").innerHTML = `Filter ${f + 1} of the <b style="color:var(--fg)">second</b> convolution, at the marked pixel (row ${r}, column ${c}). It reads the 32 maps that block 1 just produced.
    Each bar is one input map: its 3×3 patch times that map's 3×3 slice of the filter. The 32 bars add up to <b class="mono" style="color:var(--fg)">${sg(total, 3)}</b>, the output value before batch norm.`;
  $$("#contrib .cb").forEach(g => {
    g.addEventListener("mousemove", e => showTip(`input map ${+g.dataset.i + 1} (output of filter ${+g.dataset.i + 1} in block 1)<br>9 products add up to <b>${sg(parts[+g.dataset.i], 3)}</b>`, e));
    g.addEventListener("mouseleave", hideTip);
  });
});
