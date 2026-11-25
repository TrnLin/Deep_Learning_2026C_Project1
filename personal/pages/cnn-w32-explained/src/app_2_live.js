// ---------------------------------------------------------------- section 3: pick an image
let lastSample = 0;
function pickSample(i) {
  lastSample = i;
  $$("#gallery .thumb").forEach(b => b.setAttribute("aria-pressed", +b.dataset.i === i));
  setImage(sampleImage(i), sampleDigit(i), i);
}
(function gallery() {
  const groups = CL.map((c, k) => ({ name: `<b>${c}</b> · digit ${DG[c]}`, items: [] }));
  groups.push({ name: "<b>junk</b> (a 1)", items: [] });
  DATA.samples.forEach((s, i) => groups[s.junk ? 9 : s.y].items.push(i));
  $("#gallery").innerHTML = groups.map(g => `<div class="cls"><span class="name">${g.name}</span>${g.items.map(i => {
    const s = DATA.samples[i], wrong = !s.junk && argmax(s.p) !== s.y;
    return `<button class="thumb${wrong ? " wrong" : ""}" data-i="${i}" aria-pressed="false" aria-label="${s.junk ? "junk image" : "class " + CL[s.y]}${wrong ? ", misclassified" : ""}"><canvas width="32" height="32"></canvas></button>`;
  }).join("")}</div>`).join("");
  $$("#gallery .thumb").forEach(b => paint($("canvas", b), sampleImage(+b.dataset.i), 0, 32, 32, GRAY, 0, 1));
  $("#gallery").addEventListener("click", e => { const b = e.target.closest(".thumb"); if (b) pickSample(+b.dataset.i); });
})();

// ---------------------------------------------------------------- section 3: draw a digit
const strokes = [];
const pad = $("#pad"), pctx = pad.getContext("2d");
function drawPad() {
  pctx.fillStyle = "#fff"; pctx.fillRect(0, 0, 448, 448);
  if (!strokes.length) {
    pctx.fillStyle = "#9a9a96"; pctx.font = "28px system-ui, sans-serif"; pctx.textAlign = "center";
    pctx.fillText("draw a digit here", 224, 232);
    return;
  }
  pctx.strokeStyle = "#111"; pctx.fillStyle = "#111"; pctx.lineWidth = 28; pctx.lineCap = "round"; pctx.lineJoin = "round";
  for (const s of strokes) {
    pctx.beginPath(); pctx.moveTo(s[0][0] * 448, s[0][1] * 448);
    for (const p of s) pctx.lineTo(p[0] * 448, p[1] * 448);
    if (s.length === 1) pctx.lineTo(s[0][0] * 448 + 0.1, s[0][1] * 448);
    pctx.stroke();
  }
}
// Strokes -> 32x32 ink in [0, 1]: the bounding box is scaled to 20 px and centred, pen about 2.5 px wide.
const raster = document.createElement("canvas"); raster.width = raster.height = 256;
function rasterise() {
  let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
  for (const s of strokes) for (const p of s) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const k = 20 / Math.max(x1 - x0, y1 - y0, 0.02), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const ctx = raster.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5 * 8; ctx.lineCap = "round"; ctx.lineJoin = "round";
  const X = p => ((p[0] - cx) * k + 16) * 8, Y = p => ((p[1] - cy) * k + 16) * 8;
  for (const s of strokes) {
    ctx.beginPath(); ctx.moveTo(X(s[0]), Y(s[0]));
    for (const p of s) ctx.lineTo(X(p), Y(p));
    if (s.length === 1) ctx.lineTo(X(s[0]) + 0.1, Y(s[0]));
    ctx.stroke();
  }
  const px = ctx.getImageData(0, 0, 256, 256).data, ink = new Float32Array(1024);
  for (let r = 0; r < 32; r++)
    for (let c = 0; c < 32; c++) {
      let sum = 0;
      for (let dr = 0; dr < 8; dr++) for (let dc = 0; dc < 8; dc++) sum += px[4 * ((r * 8 + dr) * 256 + c * 8 + dc)];
      ink[r * 32 + c] = sum / (64 * 255);
    }
  return ink;
}
function runDrawing() {
  if (!strokes.length) return;
  const ink = rasterise();
  $$("#gallery .thumb").forEach(b => b.setAttribute("aria-pressed", false));
  setImage(Engine.spectrum(ink), ink, null);
}
(function padEvents() {
  let cur = null, due = 0;
  const at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
  pad.addEventListener("pointerdown", e => { e.preventDefault(); pad.setPointerCapture(e.pointerId); cur = [at(e)]; strokes.push(cur); drawPad(); });
  pad.addEventListener("pointermove", e => {
    if (!cur) return;
    const p = at(e), q = cur[cur.length - 1];
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.006) return;
    cur.push(p); drawPad();
    if (performance.now() > due) { due = performance.now() + 110; runDrawing(); } // live while drawing
  });
  const end = () => { if (cur) { cur = null; runDrawing(); } };
  pad.addEventListener("pointerup", end); pad.addEventListener("pointercancel", end);
  $("#pad-clear").onclick = () => { strokes.length = 0; drawPad(); };
  $("#pad-undo").onclick = () => { strokes.pop(); drawPad(); runDrawing(); };
  const tabs = { val: $("#tab-val"), draw: $("#tab-draw") };
  const show = which => {
    for (const k in tabs) { tabs[k].setAttribute("aria-selected", k === which); $("#pane-" + k).hidden = k !== which; }
    if (which === "draw") runDrawing(); else pickSample(lastSample);
  };
  tabs.val.onclick = () => show("val"); tabs.draw.onclick = () => show("draw");
  drawPad();
})();

// ---------------------------------------------------------------- section 3: verdict and probabilities
$("#bars").innerHTML = CL.map((c, k) => `<div class="row" data-k="${k}"><span class="lab"><b>${c}</b> · ${DG[c]}</span><span class="track"><span class="fill" style="display:block"></span></span><span class="val"></span></div>`).join("");
views.push(() => {
  const p = S.out.probs, k = argmax(p), s = S.sample != null ? DATA.samples[S.sample] : null;
  if (S.digit) paint($("#now-digit"), S.digit, 0, 32, 32, PAPER, 0, Math.max(...S.digit) || 1);
  $("#now-digit-cap").textContent = s ? "digit behind it (recovered)" : "your digit, 32×32";
  paint($("#now-spec"), S.x, 0, 32, 32, GRAY, 0, 1);
  let v = `The model says <b>${CL[k]}</b> (digit ${DG[CL[k]]}) with ${pct(p[k])}.`;
  if (s && s.junk) v = `<span class="pill na">junk</span><br>A digit 1 that was given the random label "${CL[s.y]}". The model has no class for a 1; it says <b>${CL[k]}</b> with ${pct(p[k])}. No answer can be reliably right here.`;
  else if (s) v = `True class <b>${CL[s.y]}</b> (digit ${DG[CL[s.y]]}). ` + v + (k === s.y ? `<span class="pill ok">correct</span>` : `<span class="pill no">wrong</span>`);
  $("#verdict").innerHTML = v;
  $$("#bars .row").forEach((row, j) => {
    const fill = $(".fill", row);
    fill.style.width = (100 * p[j]).toFixed(2) + "%"; fill.classList.toggle("top", j === k);
    $(".val", row).textContent = pct(p[j]);
    row.classList.toggle("truth", !!s && !s.junk && s.y === j);
  });
  $("#t-ms").textContent = S.out.ms.toFixed(0);
});

// ---------------------------------------------------------------- section 3: stages and feature maps
let headClass = null;
const SUBS = [["conv", "after convolution"], ["bn", "after batch norm"], ["relu", "after ReLU"]];
$("#stages").innerHTML = STAGES.map((s, i) => `${i ? '<span class="sep">→</span>' : ""}<button data-s="${i}" aria-pressed="false"><span class="k" style="background:${KCOL(s.kind === "plain" ? "" : s.kind)}"></span>${s.label}</button>`).join("");
$("#substep").innerHTML = SUBS.map(([v, t]) => `<button data-v="${v}" aria-pressed="${v === S.sub}">${t}</button>`).join("");
const mapsEl = $("#maps"), gridCache = document.createElement("canvas");
let grid = null; // geometry of what is drawn

function currentView() {
  const st = STAGES[S.stage], isConv = st.kind === "conv";
  const name = isConv ? st[S.sub] : st.out, a = act(name);
  return { st, name, a, signed: isConv && S.sub !== "relu", input: st.id === "input" };
}
function normaliser(view, ch) {
  const { a, signed, input } = view, n = a.H * a.W;
  if (input) return { f: v => GRAY(v), lo: 0, hi: 1 };
  const [lo, hi] = S.scale === "layer" ? grid.range : range(a.data, ch * n, n);
  const m = signed ? Math.max(Math.abs(lo), Math.abs(hi)) || 1 : hi || 1;
  return { f: signed ? v => DIV(v / m) : v => SEQ(v / m), lo, hi, m };
}
function drawGrid() {
  const view = currentView(), { a, input } = view;
  const cols = a.C === 1 ? 1 : a.C <= 32 ? 8 : 16, rows = a.C / cols, u = 32 / a.W, cell = 32, gap = 3;
  grid = { view, cols, rows, u, cell, gap, W: cols * (cell + gap) + gap, H: rows * (cell + gap) + gap, range: range(a.data, 0, a.data.length) };
  gridCache.width = grid.W; gridCache.height = grid.H;
  const ctx = gridCache.getContext("2d"), im = ctx.createImageData(grid.W, grid.H), n = a.H * a.W;
  for (let ch = 0; ch < a.C; ch++) {
    const norm = normaliser(view, ch), x0 = gap + (ch % cols) * (cell + gap), y0 = gap + Math.floor(ch / cols) * (cell + gap);
    for (let r = 0; r < a.H; r++)
      for (let c = 0; c < a.W; c++) {
        const col = norm.f(a.data[ch * n + r * a.W + c]);
        for (let dy = 0; dy < u; dy++)
          for (let dx = 0; dx < u; dx++) {
            const o = 4 * ((y0 + r * u + dy) * grid.W + x0 + c * u + dx);
            im.data[o] = col[0]; im.data[o + 1] = col[1]; im.data[o + 2] = col[2]; im.data[o + 3] = 255;
          }
      }
  }
  ctx.putImageData(im, 0, 0);
  mapsEl.width = grid.W; mapsEl.height = grid.H;
  mapsEl.style.width = input ? "224px" : "100%";
}
function focus() {
  if (S.hover) return S.hover;
  if (S.pin) return S.pin;
  const { a } = grid.view, n = a.H * a.W;
  let best = 0, bestSum = -Infinity;
  for (let ch = 0; ch < a.C; ch++) { let s = 0; for (let i = 0; i < n; i++) s += Math.abs(a.data[ch * n + i]); if (s > bestSum) { bestSum = s; best = ch; } }
  let bi = 0; for (let i = 1; i < n; i++) if (Math.abs(a.data[best * n + i]) > Math.abs(a.data[best * n + bi])) bi = i;
  return { ch: best, r: Math.floor(bi / a.W), c: bi % a.W, auto: true };
}
function drawFocus() {
  const { view, cols, cell, gap } = grid, { a, st, signed, input } = view, f = focus(), n = a.H * a.W;
  const ctx = mapsEl.getContext("2d");
  ctx.clearRect(0, 0, grid.W, grid.H); ctx.drawImage(gridCache, 0, 0);
  if (!input) {
    ctx.strokeStyle = "#ff9a3c"; ctx.lineWidth = 1;
    ctx.strokeRect(gap + (f.ch % cols) * (cell + gap) - 1.5, gap + Math.floor(f.ch / cols) * (cell + gap) - 1.5, cell + 3, cell + 3);
  }
  // the selected map, large
  const norm = normaliser(view, f.ch), zc = $("#z-map"); zc.width = zc.height = 336;
  const zx = paintBlocks(zc, a.data, f.ch * n, a.W, a.H, norm.f), s = 336 / a.W;
  zx.lineWidth = 3; zx.strokeStyle = "#111"; zx.strokeRect(f.c * s + 1.5, f.r * s + 1.5, s - 3, s - 3);
  zx.lineWidth = 1.5; zx.strokeStyle = "#ff9a3c"; zx.strokeRect(f.c * s + 1.5, f.r * s + 1.5, s - 3, s - 3);
  $("#z-mapcap").textContent = input ? "the input" : `map ${f.ch + 1} of ${a.C}, ${a.H}×${a.W}`;
  // what that cell sees
  const ic = $("#z-in"), ix = paintBlocks(ic, S.x, 0, 32, 32, GRAY), q = 336 / 32;
  const r0 = st.start + f.r * st.jump, c0 = st.start + f.c * st.jump;
  const ra = Math.max(0, r0), rb = Math.min(32, r0 + st.rf), ca = Math.max(0, c0), cb = Math.min(32, c0 + st.rf);
  ix.fillStyle = "rgba(255,154,60,.18)"; ix.fillRect(ca * q, ra * q, (cb - ca) * q, (rb - ra) * q);
  ix.strokeStyle = "#ff9a3c"; ix.lineWidth = 3; ix.strokeRect(ca * q + 1.5, ra * q + 1.5, (cb - ca) * q - 3, (rb - ra) * q - 3);
  const v = a.data[f.ch * n + f.r * a.W + f.c], [lo, hi] = range(a.data, f.ch * n, n);
  let zero = 0, mean = 0; for (let i = 0; i < n; i++) { const w = a.data[f.ch * n + i]; mean += w; if (w === 0) zero++; }
  const clipped = r0 < 0 || c0 < 0 || r0 + st.rf > 32 || c0 + st.rf > 32;
  $("#z-txt").innerHTML = input
    ? `<b>Pixel (row ${f.r}, column ${f.c})</b> = <span class="mono">${v.toFixed(3)}</span><br><span class="mut">The centre (16, 16) is frequency zero and is always the brightest pixel, value 1.</span>`
    : `<b>${st.label}, map ${f.ch + 1}</b>${S.pin && !S.hover ? ' <span class="chip">pinned, click again to release</span>' : f.auto ? ' <span class="chip">strongest map</span>' : ""}<br>
       Cell (row ${f.r}, column ${f.c}) = <span class="mono">${v.toFixed(3)}</span><br>
       It depends on a <b>${st.rf}×${st.rf}</b> patch of the input: rows ${ra}–${rb - 1}, columns ${ca}–${cb - 1}${clipped ? " (the rest of its window is zero padding)" : ""}.<br>
       <span class="mut">This map: min <span class="mono">${f2(lo)}</span>, max <span class="mono">${f2(hi)}</span>, mean <span class="mono">${f2(mean / n)}</span>${signed ? "" : `, ${pct(zero / n, 0)} of its cells are 0`}.</span>`;
  $("#sb-lo").textContent = input ? "0" : signed ? "−" + f2(norm.m) : "0";
  $("#sb-hi").textContent = input ? "1" : (signed ? "+" : "") + f2(norm.m);
  $("#sb-note").textContent = input ? "" : S.scale === "layer" ? "· same scale for every map" : "· scale of the selected map; every map uses its own";
  const sb = $("#sb"), sx = sb.getContext("2d");
  for (let i = 0; i < 120; i++) { sx.fillStyle = css(input ? GRAY(i / 119) : signed ? DIV(i / 59.5 - 1) : SEQ(i / 119)); sx.fillRect(i, 0, 1, 1); }
}
function caption() {
  const { st, a, input } = currentView();
  const sees = st.rf > 1 ? ` One cell depends on <b>${st.rf}×${st.rf}</b> input pixels.` : "";
  let t;
  if (input) t = "<b>Input.</b> One 32×32 map: the spectrum itself. Hover it to read pixel values.";
  else if (st.kind === "conv") {
    const what = { conv: "the raw filter responses, which can be negative (blue) or positive (red)", bn: "the responses after each map was rescaled and shifted by batch normalisation", relu: "the responses after ReLU set the negative ones to 0 (dark)" }[S.sub];
    t = `<b>${st.label}.</b> ${a.C} filters, each 3×3×${st.L.cin}, give ${a.C} maps of ${a.H}×${a.W} (${fmt(st.L.trainable)} weights). Showing ${what}.${sees}`;
  } else if (st.kind === "pool") t = `<b>${st.label}.</b> The largest value of every 2×2 block: ${a.C} maps of ${a.H}×${a.W}, no weights.${sees}`;
  else t = `<b>Flatten + Dense.</b> The 4×4×128 block becomes one row of 2,048 numbers, and each class takes a weighted sum of them.`;
  $("#caption").innerHTML = t;
}
function renderStage(fade) {
  const st = STAGES[S.stage], head = st.kind === "dense";
  $$("#stages button").forEach((b, i) => b.setAttribute("aria-pressed", i === S.stage));
  $$("#substep button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === S.sub));
  $("#substep").style.display = st.kind === "conv" ? "" : "none";
  $("#scale").style.display = head || st.id === "input" ? "none" : "";
  mapsEl.style.display = head ? "none" : "block";
  $("#headview").style.display = head ? "block" : "none";
  $("#zoom").style.display = $("#scalebar").style.display = head ? "none" : "flex";
  caption();
  const go = () => { if (head) drawHead(); else { drawGrid(); drawFocus(); } mapsEl.classList.remove("swap"); };
  if (fade && !reduced && !head) { mapsEl.classList.add("swap"); setTimeout(go, 130); } else go();
}
function setStage(i, sub) { S.stage = i; if (sub) S.sub = sub; S.pin = S.hover = null; renderStage(true); }
function gotoStage(id, sub) {
  stopPlay(); setStage(STAGES.findIndex(s => s.id === id), sub);
  $("#stages").scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
}
views.push(() => { headClass = null; renderStage(false); });

$("#stages").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { stopPlay(); setStage(+b.dataset.s); } });
seg($("#substep"), v => { S.sub = v; renderStage(true); });
seg($("#scale"), v => { S.scale = v; renderStage(false); });

function cellAt(e) {
  const r = mapsEl.getBoundingClientRect(), k = grid.W / r.width;
  const x = (e.clientX - r.left) * k - grid.gap, y = (e.clientY - r.top) * k - grid.gap, pitch = grid.cell + grid.gap;
  const col = Math.floor(x / pitch), row = Math.floor(y / pitch), ix = x - col * pitch, iy = y - row * pitch;
  if (col < 0 || row < 0 || col >= grid.cols || row >= grid.rows || ix >= grid.cell || iy >= grid.cell || ix < 0 || iy < 0) return null;
  return { ch: row * grid.cols + col, r: Math.floor(iy / grid.u), c: Math.floor(ix / grid.u) };
}
mapsEl.addEventListener("mousemove", e => {
  const h = cellAt(e); S.hover = h; drawFocus();
  if (!h) return hideTip();
  const { a, input } = grid.view, v = a.data[h.ch * a.H * a.W + h.r * a.W + h.c];
  showTip(`${input ? "" : `<b>map ${h.ch + 1}</b> · `}row ${h.r}, column ${h.c}<br>value <b>${v.toFixed(3)}</b><br><span class="n">click to pin</span>`, e);
});
mapsEl.addEventListener("mouseleave", () => { S.hover = null; hideTip(); drawFocus(); });
mapsEl.addEventListener("click", e => { const h = cellAt(e); S.pin = h && !(S.pin && S.pin.ch === h.ch && S.pin.r === h.r && S.pin.c === h.c) ? h : null; drawFocus(); });

// play through the stages
let playTimer = null;
function stopPlay() { if (playTimer) { clearInterval(playTimer); playTimer = null; $("#play").textContent = "▶ Play through"; } }
$("#play").onclick = () => {
  if (playTimer) return stopPlay();
  $("#play").textContent = "❚❚ Pause";
  setStage(0, "relu");
  playTimer = setInterval(() => { if (S.stage >= STAGES.length - 1) stopPlay(); else setStage(S.stage + 1); }, 1300);
};

// ---------------------------------------------------------------- section 3: the head view
function drawHead() {
  const flat = act("flatten").data, { logits, probs } = S.out, k = headClass == null ? argmax(probs) : headClass;
  const hv = $("#headview");
  if (!hv.firstChild) {
    hv.innerHTML = `<canvas id="h-flat" width="128" height="16" style="width:100%;height:112px;border-radius:4px"></canvas>
      <div class="small mut" style="margin:3px 0 12px">The 2,048 features after flattening. Each row is one of the 16 grid cells (position), each column one of the 128 filters. Brighter = larger.</div>
      <div class="row"><div class="grow chart" style="min-width:300px"><div class="title">Class scores (logits) and their softmax</div><svg id="h-logits" viewBox="0 0 400 214"></svg></div>
      <div><div class="title" style="font-size:12.5px;font-weight:600" id="h-ctitle"></div><div class="pg" id="h-contrib" style="grid-template-columns:repeat(4,46px);grid-auto-rows:46px;margin-top:4px"></div>
      <div class="small mut" id="h-cnote" style="max-width:200px;margin-top:6px"></div></div></div>`;
  }
  // rows = grid cell, columns = channel
  const img = new Float32Array(2048); let hi = 0;
  for (let c = 0; c < 128; c++) for (let cell = 0; cell < 16; cell++) { const v = flat[c * 16 + cell]; img[cell * 128 + c] = v; if (v > hi) hi = v; }
  paint($("#h-flat"), img, 0, 128, 16, SEQ, 0, hi || 1);
  // scores
  const m = Math.max(...Array.from(logits, Math.abs), 1), x0 = 150, half = 105, rowH = 22;
  let svg = `<line class="axisl" x1="${x0}" y1="4" x2="${x0}" y2="${9 * rowH + 4}"/>`;
  for (let j = 0; j < 9; j++) {
    const y = 6 + j * rowH, w = Math.abs(logits[j]) / m * half, pos = logits[j] >= 0, on = j === k;
    svg += `<g class="lrow" data-k="${j}" style="cursor:pointer"><rect x="0" y="${y - 2}" width="400" height="${rowH}" fill="${on ? "var(--wash)" : "transparent"}"/>
      <text x="6" y="${y + 13}" style="fill:var(--fg);font-size:12px"><tspan font-weight="700">${CL[j]}</tspan> · ${DG[CL[j]]}</text>
      <rect x="${pos ? x0 : x0 - w}" y="${y + 2}" width="${Math.max(w, 1)}" height="${rowH - 8}" rx="2" fill="var(--k-dense)" opacity="${j === argmax(probs) ? 1 : 0.5}"/>
      <text x="${pos ? x0 + w + 5 : x0 - w - 5}" y="${y + 13}" text-anchor="${pos ? "start" : "end"}" class="mono">${logits[j].toFixed(2)}</text>
      <text x="394" y="${y + 13}" text-anchor="end" style="fill:var(--fg)" class="mono">${pct(probs[j])}</text></g>`;
  }
  $("#h-logits").innerHTML = svg;
  $$("#h-logits .lrow").forEach(g => g.addEventListener("mouseenter", () => { if (headClass !== +g.dataset.k) { headClass = +g.dataset.k; drawHead(); } }));
  // evidence per grid cell for class k
  const contrib = new Float32Array(16);
  for (let c = 0; c < 128; c++) for (let cell = 0; cell < 16; cell++) contrib[cell] += DENSE.kernel[k * 2048 + c * 16 + cell] * flat[c * 16 + cell];
  const cm = Math.max(...Array.from(contrib, Math.abs)) || 1, sum = contrib.reduce((a, b) => a + b, 0);
  $("#h-ctitle").textContent = `Evidence for ${cls(k)}`;
  $("#h-contrib").innerHTML = Array.from(contrib, v => { const col = DIV(v / cm); return `<span style="background:${css(col)};color:${lum(col) > 0.55 ? "#111" : "#fff"}">${v.toFixed(1)}</span>`; }).join("");
  $("#h-cnote").innerHTML = `Each square is one cell of the 4×4 grid: its 128 features times their weights for this class. Sum ${sum.toFixed(2)} + bias ${DENSE.bias[k].toFixed(2)} = score <b>${logits[k].toFixed(2)}</b>. Hover another class.`;
}
