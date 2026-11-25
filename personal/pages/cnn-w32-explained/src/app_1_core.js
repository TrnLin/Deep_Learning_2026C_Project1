"use strict";
// ---------------------------------------------------------------- basics
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const f2 = v => (Object.is(Math.round(v * 100) / 100, -0) ? 0 : v).toFixed(2);
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const CL = DATA.classes, DG = DATA.digits;
const cls = k => `${CL[k]} (digit ${DG[CL[k]]})`;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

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

function seg(el, onChange) {
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset.v);
  });
}

// ---------------------------------------------------------------- colour maps for image-like data
function ramp(stops) {
  return t => {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i, a = stops[i], b = stops[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}
const SEQ = ramp([[13, 15, 22], [16, 66, 129], [42, 120, 214], [134, 182, 239], [236, 244, 255]]); // one hue, dark = 0
const NEG = ramp([[24, 24, 26], [28, 92, 171], [134, 182, 239]]), POS = ramp([[24, 24, 26], [190, 60, 40], [250, 190, 160]]);
const GRAY = t => { const v = 255 * Math.max(0, Math.min(1, t)); return [v, v, v]; };
const PAPER = t => { const v = 255 * (1 - Math.max(0, Math.min(1, t))); return [v, v, v]; };
const DIV = t => (t < 0 ? NEG(-t) : POS(t)); // t in [-1, 1], dark neutral at 0
const css = c => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
const lum = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;

// Paint H x W values 1:1 into a canvas whose backing store is W x H.
function paint(canvas, data, off, W, H, colour, lo, hi) {
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(W, H), span = hi - lo || 1;
  for (let i = 0; i < W * H; i++) {
    const c = colour((data[off + i] - lo) / span);
    im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
// Paint as blocks on a larger backing store, so marks can be drawn on top.
function paintBlocks(canvas, data, off, W, H, colourOf, alphaOf) {
  const ctx = canvas.getContext("2d"), s = canvas.width / W;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      ctx.globalAlpha = alphaOf ? alphaOf(r * W + c) : 1;
      ctx.fillStyle = css(colourOf(data[off + r * W + c]));
      ctx.fillRect(Math.floor(c * s), Math.floor(r * s), Math.ceil(s), Math.ceil(s));
    }
  ctx.globalAlpha = 1;
  return ctx;
}
function range(data, off, n) {
  let lo = Infinity, hi = -Infinity;
  for (let i = off; i < off + n; i++) { const v = data[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  return [lo, hi];
}

// ---------------------------------------------------------------- the network and the stages we show
const net = Engine.load(DATA);
const IMG = Engine.bytes(DATA.images), SRC = Engine.bytes(DATA.sources);
const sampleImage = i => Float32Array.from(IMG.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const sampleDigit = i => Float32Array.from(SRC.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const KIND = { Conv2D: "conv", BatchNormalization: "bn", ReLU: "relu", MaxPooling2D: "pool", Dense: "dense" };
const KCOL = k => `var(--k-${k || "plain"})`;

// Stages for the live view, with the receptive field of one output cell: size, spacing (jump) and offset.
const STAGES = [];
(function buildStages() {
  let rf = 1, jump = 1, start = 0, nConv = 0, nPool = 0, block = null;
  net.layers.forEach((L, i) => {
    L.index = i;
    if (L.kind === "Reshape") STAGES.push({ id: "input", label: "Input", kind: "plain", out: L.name, rf: 1, jump: 1, start: 0, layers: [0, i] });
    else if (L.kind === "Conv2D") {
      rf += 2 * jump; start -= jump; nConv++;
      block = { id: "c" + nConv, label: "Conv " + nConv, kind: "conv", conv: L.name, n: nConv, rf, jump, start, layers: [i], L };
      STAGES.push(block);
    } else if (L.kind === "BatchNormalization") { block.bn = L.name; block.layers.push(i); block.BN = L; }
    else if (L.kind === "ReLU") { block.relu = L.name; block.out = L.name; block.layers.push(i); }
    else if (L.kind === "MaxPooling2D") {
      rf += jump; jump *= 2; nPool++;
      STAGES.push({ id: "p" + nPool, label: "Pool " + nPool, kind: "pool", out: L.name, n: nPool, rf, jump, start, layers: [i], from: block.relu });
    } else if (L.kind === "Flatten") STAGES.push({ id: "head", label: "Flatten + Dense", kind: "dense", out: L.name, layers: [i, i + 1, i + 2] });
  });
})();
const CONVS = STAGES.filter(s => s.kind === "conv");
const DENSE = net.layers.find(L => L.kind === "Dense");
const LAST_POOL = STAGES.filter(s => s.kind === "pool").pop();

function denseProbs(flat) {
  const z = new Float32Array(9);
  for (let k = 0; k < 9; k++) {
    let s = DENSE.bias[k];
    for (let i = 0; i < DENSE.inputs; i++) s += DENSE.kernel[k * DENSE.inputs + i] * flat[i];
    z[k] = s;
  }
  return { logits: z, probs: Engine.softmax(z) };
}

// ---------------------------------------------------------------- shared state
const S = { x: null, digit: null, sample: null, out: null, stage: 1, sub: "relu", scale: "map", pin: null, hover: null, filter: 0, win: [16, 16] };
const views = [];
function setImage(x, digit, sample) {
  S.x = x; S.digit = digit; S.sample = sample; S.out = Engine.forward(net, x); S.pin = null; S.hover = null;
  views.forEach(f => f());
}
const act = name => S.out.acts[name];
const argmax = p => { let b = 0; for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k; return b; };

// ---------------------------------------------------------------- section 1: pipeline strip
views.push(() => {
  const d = $("#p-digit");
  if (S.digit) paint(d, S.digit, 0, 32, 32, PAPER, 0, Math.max(...S.digit) || 1);
  else { d.getContext("2d").clearRect(0, 0, 32, 32); }
  paint($("#p-spec"), S.x, 0, 32, 32, GRAY, 0, 1);
  const k = argmax(S.out.probs);
  $("#p-answer").innerHTML = `<div>${CL[k]}<small>= digit ${DG[CL[k]]}</small></div>`;
});

// ---------------------------------------------------------------- section 2: architecture diagram and layer table
const VOLS = [
  { name: "input", hw: 32, c: 1, kind: "plain", layers: [0, 1], note: "<b>Input, 32×32×1.</b> One grey image: the spectrum. Reshape only adds the channel axis that Conv2D expects." },
  { name: "stage 1", hw: 32, c: 32, kind: "conv", layers: [2, 3, 4, 5, 6, 7], op: ["Conv ×2", "32 filters"], note: "<b>Stage 1, 32×32×32.</b> Two blocks of Conv 3×3 → BatchNorm → ReLU with 32 filters, at full resolution. No pooling comes first, because the rings near the centre of a spectrum are only a few pixels apart and pooling would blur them together." },
  { name: "pool 1", hw: 16, c: 32, kind: "pool", layers: [8], op: ["MaxPool", "÷2"], note: "<b>Pool 1, 16×16×32.</b> Max pooling keeps the largest value of every 2×2 block. Half the rows and columns, the same 32 maps, no weights." },
  { name: "stage 2", hw: 16, c: 64, kind: "conv", layers: [9, 10, 11, 12, 13, 14], op: ["Conv ×2", "64 filters"], note: "<b>Stage 2, 16×16×64.</b> Two more conv blocks, now with 64 filters. The map is a quarter of the size, so doubling the filters keeps the layer's capacity while each filter sees a larger part of the input." },
  { name: "pool 2", hw: 8, c: 64, kind: "pool", layers: [15], op: ["MaxPool", "÷2"], note: "<b>Pool 2, 8×8×64.</b> Halved again. One cell here already depends on a 16×16 patch of the input." },
  { name: "stage 3", hw: 8, c: 128, kind: "conv", layers: [16, 17, 18], op: ["Conv ×1", "128 filters"], note: "<b>Stage 3, 8×8×128.</b> One conv block with 128 filters. This single layer holds 73,728 weights, 47% of the model, because each of its 128 filters reads all 64 input maps." },
  { name: "pool 3", hw: 4, c: 128, kind: "pool", layers: [19], op: ["MaxPool", "÷2"], note: "<b>Pool 3, 4×4×128.</b> The final feature grid. Each of the 16 cells sees a 28×28 patch of the 32×32 input, so every cell covers most of the spectrum, the centre included." },
  { name: "flatten", hw: 0, c: 2048, kind: "plain", layers: [20, 21], op: ["Flatten", "Dropout"], note: "<b>Flatten, 2,048 numbers.</b> 4·4·128 values in a row. Flatten keeps which of the 16 cells a value came from; in a spectrum, position means frequency and direction, so it is information. Dropout switches off 30% of them during training only." },
  { name: "dense", hw: 0, c: 9, kind: "dense", layers: [22], op: ["Dense", "softmax"], note: "<b>Dense + softmax, 9 outputs.</b> One weight from each of the 2,048 features to each class, plus 9 biases: 18,441 parameters. Softmax turns the nine scores into probabilities that add to 1." },
];
const LAYER_VOL = {};
VOLS.forEach((v, i) => v.layers.forEach(l => { LAYER_VOL[l] = i; }));

function selectVol(i, fromTable) {
  const svg = $("#arch");
  svg.classList.toggle("dim", i != null);
  $$(".vol", svg).forEach((g, j) => g.classList.toggle("on", j === i));
  $("#arch-note").innerHTML = i == null ? "Hover a block for a summary. <b>Click a blue Conv stage (or its label) to open it</b> and see its blocks and receptive field. Block height shows the map size, block thickness the number of channels."
    : VOLS[i].note + (VOLS[i].kind === "conv" && archLocked !== i ? " <b>Click to open it.</b>" : "");
  if (!fromTable) $$("#layers tr.lay").forEach(tr => tr.classList.toggle("hot", i != null && VOLS[i].layers.includes(+tr.dataset.i)));
}

let archLocked = null;
function lockVol(i) { archLocked = archLocked === i ? null : i; selectVol(archLocked); renderInside(archLocked); }
function openVol(i, block) { archLocked = i; selectVol(i); renderInside(i, block); }
function closeInside() { archLocked = null; selectVol(null); renderInside(null); }

(function drawArch() {
  const svg = $("#arch"), W = 720, mid = 126;
  const side = v => (v.hw ? 18 * Math.sqrt(v.hw) : v.c === 9 ? 108 : 150), thick = v => (v.hw ? 3 + v.c * 0.4 : v.c === 9 ? 13 : 7);
  const obl = v => (v.hw ? side(v) * 0.32 : 0);
  const total = VOLS.reduce((a, v) => a + thick(v) + obl(v), 0), gap = (W - 34 - total) / (VOLS.length - 1);
  let x = 10, html = `<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--fg2)"/></marker></defs>`;
  VOLS.forEach((v, i) => {
    const s = side(v), t = thick(v), o = obl(v), y = mid - s / 2 + o / 2, col = KCOL(v.kind === "plain" ? "" : v.kind);
    if (i) {
      const x0 = x - gap + 3, x1 = x - 3;
      html += `<line x1="${x0}" y1="${mid}" x2="${x1}" y2="${mid}" stroke="var(--fg2)" stroke-width="1" marker-end="url(#ah)"/>`;
      const xm = (x0 + x1) / 2;
      html += `<g class="opl" data-i="${i}"><line x1="${xm}" y1="34" x2="${xm}" y2="${mid - 4}" stroke="var(--fg2)" stroke-width="1" stroke-dasharray="1 3" opacity=".7"/>`;
      html += `<text class="oplabel" x="${xm}" y="14" text-anchor="middle" style="fill:var(--fg)">${v.op[0]}</text><text class="oplabel" x="${xm}" y="27" text-anchor="middle">${v.op[1]}</text>`;
      html += `<rect x="${xm - 30}" y="0" width="60" height="36" fill="transparent"/></g>`;
    }
    const fill = `color-mix(in srgb, ${col} 26%, transparent)`, fill2 = `color-mix(in srgb, ${col} 42%, transparent)`, fill3 = `color-mix(in srgb, ${col} 14%, transparent)`;
    let body = `<polygon points="${x},${y} ${x + t},${y} ${x + t},${y + s} ${x},${y + s}" fill="${fill}" stroke="${col}" stroke-width="1"/>`;
    if (o) {
      body += `<polygon points="${x},${y} ${x + o},${y - o} ${x + t + o},${y - o} ${x + t},${y}" fill="${fill3}" stroke="${col}" stroke-width="1"/>`;
      body += `<polygon points="${x + t},${y} ${x + t + o},${y - o} ${x + t + o},${y + s - o} ${x + t},${y + s}" fill="${fill2}" stroke="${col}" stroke-width="1"/>`;
    }
    if (v.c === 9) for (let k = 0; k < 9; k++) body += `<text x="${x + t / 2}" y="${y + (k + 0.5) * s / 9 + 3.5}" text-anchor="middle" style="font-size:9.5px;fill:var(--fg)">${CL[k]}</text>`;
    const label = v.hw ? `${v.hw}×${v.hw}×${v.c}` : fmt(v.c);
    const cx = x + (t + o) / 2;
    body += `<text class="shape" x="${cx}" y="${mid + 150 / 2 + 22}" text-anchor="middle">${label}</text><text x="${cx}" y="${mid + 150 / 2 + 36}" text-anchor="middle">${v.name}</text>`;
    body += `<rect x="${x - 4}" y="40" width="${t + o + 8}" height="206" fill="transparent"/>`;
    html += `<g class="vol" data-i="${i}" tabindex="0" role="button" aria-label="${v.name}, ${label}">${body}</g>`;
    x += t + o + gap;
  });
  svg.innerHTML = html;
  $$(".vol, .opl", svg).forEach(g => {
    const i = +g.dataset.i;
    g.addEventListener("mouseenter", () => selectVol(i));
    g.addEventListener("mouseleave", () => selectVol(archLocked));
    g.addEventListener("click", () => lockVol(i));
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); lockVol(i); } });
  });
  $("#arch-legend").innerHTML = [["conv", "Conv 3×3 → BatchNorm → ReLU output"], ["pool", "max-pooling output"], ["dense", "class scores"], ["", "no weights (input, flatten)"]]
    .map(([k, t]) => `<span><i style="background:${KCOL(k)}"></i>${t}</span>`).join("");
  selectVol(null);
})();

function layerInfo(L, i) {
  const [C, H, W] = L.shape, st = STAGES.find(s => s.layers.includes(i));
  const rfTxt = st && st.rf > 1 ? ` One output cell now depends on a <b>${st.rf}×${st.rf}</b> patch of the input.` : "";
  switch (L.kind) {
    case "InputLayer": return { macs: 0, html: "The 32×32 spectrum, numbers in [0, 1]. No weights." };
    case "Reshape": return { macs: 0, html: "Adds a channel axis, 32×32 → 32×32×1. <code>Conv2D</code> expects (rows, columns, channels) and a grey image has one channel. No weights." };
    case "Conv2D": {
      const macs = H * W * 9 * L.cin * L.cout;
      return { macs, html: `<b>${L.cout} filters, each 3×3×${L.cin}.</b> Every filter slides over all ${H}×${W} positions (stride 1). <code>padding="same"</code> adds a border of zeros so the output stays ${H}×${W}.<br>
        <span class="formula">weights = 3·3·${L.cin}·${L.cout} = ${fmt(L.trainable)}</span> <span class="formula">MACs = ${H}·${W}·${fmt(L.trainable)} = ${fmt(macs)}</span><br>
        There is no bias (<code>use_bias=False</code>): the BatchNorm layer that follows has its own shift β, so a bias would be redundant.${rfTxt} <span class="chip book">book ch. 8</span>` };
    }
    case "BatchNormalization": return { macs: 0, html: `Rescales each of the ${C} channels: <span class="formula">y = γ·(x − μ)/√(σ² + 0.001) + β</span><br>
        <b>${fmt(L.trainable)} trainable</b> = ${C} γ + ${C} β, learned by gradient descent. <b>${fmt(L.frozen)} frozen</b> = ${C} running means + ${C} running variances, which are averages collected during training and are not touched by the optimiser.
        It keeps the activations in a steady range, which makes training faster and more stable. At inference it is just one multiply and one add per value. <span class="chip book">book ch. 9</span>` };
    case "ReLU": return { macs: 0, html: `<code>max(0, x)</code> on every value. No weights. It is the non-linearity: without it, stacked convolutions would add up to a single linear filter. <span class="chip book">book ch. 2</span>` };
    case "MaxPooling2D": return { macs: 0, html: `Takes the largest value of every 2×2 block: ${H * 2}×${W * 2} → ${H}×${W}, same ${C} channels. No weights. It cuts the work of later layers by 4 and lets the next 3×3 filter cover twice as much of the input.${rfTxt} <span class="chip book">book ch. 8</span>` };
    case "Flatten": return { macs: 0, html: `Writes the 4×4×128 block as one row: <span class="formula">4·4·128 = ${fmt(C)}</span> No weights. Unlike global average pooling it keeps the position of every value.` };
    case "Dropout": return { macs: 0, html: `Rate ${L.rate}. During training each of the 2,048 values is set to 0 with probability ${L.rate} and the others are multiplied by 1/${(1 - L.rate).toFixed(1)}. At inference it does nothing. No weights. <span class="chip book">book ch. 5</span>` };
    case "Dense": return { macs: L.inputs * 9, html: `Every class gets a weighted sum of all 2,048 features, then softmax. <span class="formula">weights = 2,048·9 + 9 biases = ${fmt(L.trainable)}</span> <span class="chip book">book ch. 4</span>` };
  }
  return { macs: 0, html: "" };
}

(function drawLayers() {
  const body = $("#layers tbody");
  const heads = { 0: "Input", 2: "Stage 1 · 32 filters · 32×32 maps", 9: "Stage 2 · 64 filters · 16×16 maps", 16: "Stage 3 · 128 filters · 8×8 maps", 20: "Classifier head" };
  let html = "", totalMacs = 0;
  net.layers.forEach((L, i) => {
    const info = layerInfo(L, i); L.macs = info.macs; totalMacs += info.macs;
    const shape = DATA.layers[i].out.map(n => fmt(n)).join("×"), k = KIND[L.kind] || "";
    const st = STAGES.find(s => s.layers.includes(i));
    if (heads[i]) html += `<tr class="stagehead"><td colspan="5">${heads[i]}</td></tr>`;
    html += `<tr class="lay" data-i="${i}" tabindex="0" aria-expanded="false"><td><span class="caret">▶</span><span class="dot" style="background:${KCOL(k)}"></span>${L.kind} <span class="mut mono">${L.name}</span></td>
      <td class="l mono">${shape}</td><td>${L.trainable ? fmt(L.trainable) : "–"}</td><td>${L.frozen ? fmt(L.frozen) : "–"}</td><td>${info.macs ? fmt(info.macs) : "–"}</td></tr>
      <tr class="detail" data-i="${i}"><td colspan="5"><div class="inner"><div><div class="pad">${info.html}
      ${st ? `<div style="margin-top:6px"><button class="link" data-go="${st.id}" data-sub="${k === "conv" ? "conv" : k === "bn" ? "bn" : "relu"}">See this layer's output in the live demo ↓</button></div>` : ""}</div></div></div></td></tr>`;
  });
  body.innerHTML = html;
  const tr = DATA.run.params_trainable, fr = DATA.run.params_frozen;
  $("#layers tfoot").innerHTML = `<tr><td class="l" colspan="2">Total: ${fmt(tr + fr)} numbers stored</td><td>${fmt(tr)}</td><td>${fmt(fr)}</td><td>${fmt(totalMacs)}</td></tr>`;
  const toggle = row => {
    const d = row.nextElementSibling, open = !row.classList.contains("open");
    row.classList.toggle("open", open); d.classList.toggle("open", open); row.setAttribute("aria-expanded", open);
  };
  body.addEventListener("click", e => {
    const go = e.target.closest("[data-go]");
    if (go) { gotoStage(go.dataset.go, go.dataset.sub); return; }
    const row = e.target.closest("tr.lay"); if (row) toggle(row);
  });
  body.addEventListener("keydown", e => { const row = e.target.closest("tr.lay"); if (row && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); toggle(row); } });
  body.addEventListener("mouseover", e => { const row = e.target.closest("tr.lay"); if (row) selectVol(LAYER_VOL[+row.dataset.i], true); });
  body.addEventListener("mouseleave", () => selectVol(archLocked, true));

  // where the parameters are
  const parts = CONVS.map(s => ({ label: "conv " + s.n, n: s.L.trainable, k: "conv", i: s.L.index }));
  parts.push({ label: "5 × BatchNorm", n: net.layers.filter(L => L.kind === "BatchNormalization").reduce((a, L) => a + L.trainable, 0), k: "bn", i: null });
  parts.push({ label: "dense", n: DENSE.trainable, k: "dense", i: DENSE.index });
  $("#share").innerHTML = parts.map((p, j) => `<div data-j="${j}" style="flex:${p.n} 0 0;background:${KCOL(p.k)}"></div>`).join("");
  $("#sharelabels").innerHTML = parts.map(p => `<span style="flex:${p.n} 0 0">${p.n / tr > 0.1 ? `${p.label} · ${pct(p.n / tr, 0)}` : ""}</span>`).join("");
  $("#sharenote").innerHTML = `Where the ${fmt(tr)} trainable parameters are. The convolutions hold ${pct(parts.slice(0, 5).reduce((a, p) => a + p.n, 0) / tr, 0)}; the last one alone holds ${pct(parts[4].n / tr, 0)}. Weights grow with (input channels × output channels), so the deep, wide layers cost the most, while conv 1 has only 288.`;
  $$("#share div").forEach(d => {
    const p = parts[+d.dataset.j];
    d.addEventListener("mousemove", e => showTip(`<b>${p.label}</b><br>${fmt(p.n)} trainable parameters<br><span class="n">${pct(p.n / tr)} of the model</span>`, e));
    d.addEventListener("mouseenter", () => $$("#layers tr.lay").forEach(r => r.classList.toggle("hot", p.i != null ? +r.dataset.i === p.i : net.layers[+r.dataset.i].kind === "BatchNormalization")));
    d.addEventListener("mouseleave", () => { hideTip(); $$("#layers tr.lay").forEach(r => r.classList.remove("hot")); });
  });
})();
