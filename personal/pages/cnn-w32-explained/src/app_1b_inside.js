"use strict";
// ---------------------------------------------------------------- section 2b: inside a conv stage, with its receptive field
// Opens under the architecture diagram when a Conv stage is clicked. It shows the blocks of the stage and, for one
// output value of the chosen block, what it depends on in every map before it, back to the input image.
const IN = { vol: null, st: null, block: 0, cell: null, sub: null, timer: null, panels: [], cols: [] };
const insideEl = $("#inside");
const bestCh = new Map(); // the most active channel of a layer for the current image
views.push(() => { bestCh.clear(); if (IN.vol == null) return; if (!IN.picked) IN.cell = strongestCell(IN.st, IN.block); drawInside(); });

function topChannel(name) {
  if (!bestCh.has(name)) {
    const a = act(name), n = a.H * a.W;
    let best = 0, top = -1;
    for (let c = 0; c < a.C; c++) {
      let s = 0;
      for (let i = c * n; i < (c + 1) * n; i++) s += a.data[i];
      if (s > top) { top = s; best = c; }
    }
    bestCh.set(name, best);
  }
  return bestCh.get(name);
}

function stageOf(vi) {
  const v = VOLS[vi], blocks = CONVS.filter(s => v.layers.includes(s.L.index));
  const before = STAGES[STAGES.indexOf(blocks[0]) - 1]; // the image, or the pooling that feeds this stage
  return { v, blocks, before, H: blocks[0].L.shape[1], fromImage: before.kind === "plain" };
}

// The maps to show, in the order the data flows: [input image] -> what the stage reads -> block 1 -> ... -> chosen block.
function panelsFor(st, b) {
  const P = [];
  if (!st.fromImage) P.push({ image: true, img: true, name: STAGES[0].out, H: 32, title: "Input image" });
  P.push({ k: 0, img: st.fromImage, name: st.before.out, geom: st.before, H: st.H, title: st.fromImage ? "Input image" : `${st.before.label} output` });
  for (let i = 0; i <= b; i++) P.push({ k: i + 1, name: st.blocks[i].relu, geom: st.blocks[i], H: st.H, title: `After block ${i + 1}` });
  return P;
}

// The part of panel q that one value at (r, c) of panel p depends on. Both stage panels share one grid, so every
// 3×3 convolution between them adds one cell on each side. The image panel uses the receptive-field geometry.
function patchOf(q, p, r, c) {
  if (q.image) return { r: r * p.geom.jump + p.geom.start, c: c * p.geom.jump + p.geom.start, n: p.geom.rf };
  const d = p.k - q.k;
  return { r: r - d, c: c - d, n: 2 * d + 1 };
}

function renderInside(vi, block) {
  stopSweep();
  if (vi == null || VOLS[vi].kind !== "conv") { IN.vol = null; insideEl.hidden = true; insideEl.innerHTML = ""; return; }
  const st = stageOf(vi);
  if (IN.vol !== vi) IN.picked = false;
  IN.vol = vi; IN.st = st; IN.block = block != null ? block : st.blocks.length - 1;
  buildInside();
}

// Start on the strongest value of the shown map, far enough from the border that no patch is cut off.
function strongestCell(st, b) {
  const name = st.blocks[b].relu, a = act(name), H = st.H, off = topChannel(name) * H * H, m = Math.min(b + 1, (H >> 1) - 1);
  let best = [H >> 1, H >> 1], top = -1;
  for (let r = m; r < H - m; r++)
    for (let c = m; c < H - m; c++) if (a.data[off + r * H + c] > top) { top = a.data[off + r * H + c]; best = [r, c]; }
  return best;
}

function buildInside() {
  if (!IN.picked) IN.cell = strongestCell(IN.st, IN.block);
  const st = IN.st, b = IN.block, cur = st.blocks[b], P = IN.panels = panelsFor(st, b), cin0 = st.blocks[0].L.cin, cout = cur.L.cout;
  const io = (h, c, t) => `<span class="io">${h}×${h}×${c}<small>${t}</small></span>`;
  const cards = st.blocks.map((B, i) => `<span class="arr">→</span><button class="blk" data-b="${i}" aria-pressed="${i === b}">
      <b>Block ${i + 1} <span class="mut">· conv ${B.n}, ${B.L.cout} filters</span></b>
      <span class="ly"><span><i style="background:${KCOL("conv")}"></i>Conv 3×3</span><span>${fmt(B.L.trainable)} weights</span></span>
      <span class="ly"><span><i style="background:${KCOL("bn")}"></i>BatchNorm</span><span>${fmt(B.BN.trainable)} + ${fmt(B.BN.frozen)} frozen</span></span>
      <span class="ly"><span><i style="background:${KCOL("relu")}"></i>ReLU</span><span>no weights</span></span>
      <span class="sees">one value sees <b>${B.rf}×${B.rf}</b> image pixels</span></button>`).join("");
  const grow = STAGES.filter(s => s.rf > 1).map(s => (s.kind === "conv"
    ? `<button class="gchip" data-conv="${s.n}" aria-pressed="${s === cur}">conv ${s.n} · ${s.rf}×${s.rf}</button>`
    : `<span class="gchip">pool ${s.n} · ${s.rf}×${s.rf}</span>`)).join('<span class="arr">→</span>');
  const cols = P.map((p, i) => `<div class="rfp" data-p="${i}"><div class="t"><b>${p.title}</b><span></span></div>
      <div class="map"><canvas width="${p.H}" height="${p.H}"></canvas><svg viewBox="0 0 ${p.H} ${p.H}" preserveAspectRatio="none"></svg></div>
      <svg class="close" viewBox="0 0 140 140" role="img" aria-label="Close-up of ${p.title}"></svg><div class="cnt"></div></div>`).join("");
  insideEl.innerHTML = `
    <div class="inhead"><h3>Inside ${st.v.name}: ${st.blocks.length === 1 ? "one block" : "two blocks"} of Conv 3×3 → BatchNorm → ReLU</h3><button class="link" id="in-close">close ✕</button></div>
    <div class="chain2">${io(st.H, cin0, st.fromImage ? "input image" : st.before.label.toLowerCase() + " output")}${cards}<span class="arr">→</span>${io(st.H, cout, "to max pooling")}</div>
    <p class="small mut" style="margin-top:10px"><b style="color:var(--fg)">Receptive field of block ${b + 1}.</b> Pick a block above. Then move over any map below to choose one output value
      (orange, on the right). The orange squares to its left are everything that value depends on.</p>
    <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><pattern id="rf-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="var(--wash)"/><line x1="0" y1="0" x2="0" y2="6" stroke="var(--fg2)" stroke-width="1.4" opacity=".55"/></pattern></defs></svg>
    <div class="rfrow" style="--n:${P.length};max-width:${P.length * 215}px">${cols}<svg class="rfcon" aria-hidden="true"></svg></div>
    <div class="legend" style="margin-top:10px"><span><i style="background:var(--s2)"></i>what the chosen value depends on</span>
      ${P.length >= 3 ? `<span><i style="background:var(--s3)"></i>one of the nine values in between, and its own patch</span>` : ""}
      <span><i style="background:repeating-linear-gradient(45deg, transparent 0 2px, var(--fg2) 2px 3px);border:1px solid var(--line)"></i>zero padding outside the map</span></div>
    <p id="in-text" style="margin-top:10px;font-size:13px"></p>
    <div class="ctl" style="margin-top:8px">${P.length >= 3 ? `<button id="in-sweep">▶ Show the nine patches one by one</button>` : ""}
      <button class="link" id="in-live">See all ${cout} maps of this block in the live demo ↓</button></div>
    <div class="rfgrow"><span class="mut">Receptive field through the network:</span> ${grow}</div>
    <p class="small mut" id="in-rule"></p>`;
  IN.row = $(".rfrow", insideEl); IN.con = $(".rfcon", insideEl);
  IN.cols = $$(".rfp", insideEl).map(el => ({ el, sub: $(".t span", el), map: $(".map", el), canvas: $("canvas", el), over: $(".map svg", el), zoom: $("svg.close", el), cnt: $(".cnt", el) }));
  insideEl.hidden = false;

  $("#in-rule").innerHTML = `Rule: a 3×3 convolution adds one cell on every side of the grid it works on. In stage 1 a cell is one pixel, so each convolution adds 2 (1 → 3 → 5).
    After one pooling neighbouring cells are 2 pixels apart, so it adds 4; after two poolings, 8. A 2×2 pooling adds one cell of the grid it reads (+1, +2, +4).
    ${st.blocks.length === 2 ? "Two 3×3 layers see the same 5×5 cells as one 5×5 layer, with 2·9 = 18 weights per pair of channels instead of 25 and with two ReLUs instead of one." : ""}`;
  $("#in-close").onclick = () => closeInside();
  $("#in-live").onclick = () => gotoStage(cur.id, "relu");
  const sw = $("#in-sweep"); if (sw) sw.onclick = () => (IN.timer ? (stopSweep(), drawInside()) : sweep());
  $$(".blk", insideEl).forEach(btn => { btn.onclick = () => { stopSweep(); IN.block = +btn.dataset.b; buildInside(); }; });
  $$(".gchip[data-conv]", insideEl).forEach(btn => {
    btn.onclick = () => {
      const s = CONVS[+btn.dataset.conv - 1], vi = VOLS.findIndex(v => v.layers.includes(s.L.index));
      openVol(vi, stageOf(vi).blocks.indexOf(s));
    };
  });
  // choose the output value: move (mouse) or tap on any full map
  IN.cols.forEach((col, i) => {
    const p = P[i];
    const pick = e => {
      const R = col.canvas.getBoundingClientRect(), k = p.image ? 32 / cur.jump / 32 : 1;
      const at = v => Math.max(0, Math.min(st.H - 1, Math.floor(v * p.H * k)));
      const cell = [at((e.clientY - R.top) / R.height), at((e.clientX - R.left) / R.width)];
      if (cell[0] === IN.cell[0] && cell[1] === IN.cell[1]) return;
      stopSweep(); IN.cell = cell; IN.picked = true; drawInside();
    };
    col.map.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pick(e); });
    col.map.addEventListener("click", pick);
  });
  // hover one of the nine cells in the close-up before the last one: show that value's own patch
  if (P.length >= 3) {
    const i = P.length - 2, col = IN.cols[i], p = P[i];
    const pickSub = e => {
      const R = col.zoom.getBoundingClientRect(), z = p.zoom, m = p.main;
      const rr = z.or + Math.floor((e.clientY - R.top) / R.height * z.win), cc = z.oc + Math.floor((e.clientX - R.left) / R.width * z.win);
      const ok = rr >= Math.max(0, m.r) && cc >= Math.max(0, m.c) && rr < Math.min(p.H, m.r + m.n) && cc < Math.min(p.H, m.c + m.n);
      const next = ok ? [rr, cc] : null;
      if (String(next) === String(IN.sub) && !IN.timer) return;
      stopSweep(); IN.sub = next; drawInside();
    };
    col.zoom.style.cursor = "crosshair";
    col.zoom.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pickSub(e); });
    col.zoom.addEventListener("click", pickSub);
    col.zoom.addEventListener("pointerleave", e => { if (e.pointerType === "mouse" && !IN.timer && IN.sub) { IN.sub = null; drawInside(); } });
  }
  drawInside();
}

function drawInside() {
  const st = IN.st, P = IN.panels, n = P.length, last = P[n - 1], [r, c] = IN.cell, cur = st.blocks[IN.block];
  const subP = n >= 3 ? P[n - 2] : null, sub = subP && IN.sub;
  const halo = "rgba(0,0,0,.6)";
  let clipped = false, value = 0;
  P.forEach((p, i) => {
    const col = IN.cols[i], a = act(p.name), ch = a.C === 1 ? 0 : topChannel(p.name), H = p.H, off = ch * H * H;
    const colour = p.img ? GRAY : SEQ, hi = p.img ? 1 : Math.max(range(a.data, off, H * H)[1], 1e-6);
    paint(col.canvas, a.data, off, H, H, colour, 0, hi);
    col.sub.textContent = p.img ? "32×32 spectrum" : `${H}×${H}, map ${ch + 1} of ${a.C}`;
    const main = p.main = i === n - 1 ? { r, c, n: 1 } : patchOf(p, last, r, c);
    const sec = !sub || i > n - 2 ? null : i === n - 2 ? { r: sub[0], c: sub[1], n: 1 } : patchOf(p, subP, sub[0], sub[1]);
    if (main.r < 0 || main.c < 0 || main.r + main.n > H || main.c + main.n > H) clipped = true;
    // outline on the full map (clipped to the map)
    const box = (m, colr) => {
      const x0 = Math.max(0, m.c), y0 = Math.max(0, m.r), w = Math.min(H, m.c + m.n) - x0, h = Math.min(H, m.r + m.n) - y0;
      const at = `x="${x0}" y="${y0}" width="${w}" height="${h}" fill="none" vector-effect="non-scaling-stroke"`;
      return `<rect ${at} stroke="${halo}" stroke-width="4"/><rect ${at} stroke="${colr}" stroke-width="2"/>`;
    };
    col.over.innerHTML = box(main, "var(--s2)") + (sec ? box(sec, "var(--s3)") : "");
    // close-up: a window of cells around the patch, one square per value
    const win = p.image ? main.n + 2 : 7, or = p.image ? main.r - 1 : r - 3, oc = p.image ? main.c - 1 : c - 3, px = 140 / win;
    p.zoom = { win, or, oc };
    let h = "";
    for (let y = 0; y < win; y++)
      for (let x = 0; x < win; x++) {
        const rr = or + y, cc = oc + x, inside = rr >= 0 && cc >= 0 && rr < H && cc < H;
        h += `<rect x="${(x * px).toFixed(2)}" y="${(y * px).toFixed(2)}" width="${px.toFixed(2)}" height="${px.toFixed(2)}" fill="${inside ? css(colour(a.data[off + rr * H + cc] / hi)) : "url(#rf-hatch)"}" stroke="var(--cardc)" stroke-width="${px > 8 ? 1 : 0.4}"/>`;
        if (!inside && px >= 16) h += `<text x="${(x + 0.5) * px}" y="${(y + 0.5) * px + 3.5}" text-anchor="middle" style="font-size:10px">0</text>`;
      }
    const zb = (m, colr) => {
      const at = `x="${((m.c - oc) * px).toFixed(2)}" y="${((m.r - or) * px).toFixed(2)}" width="${(m.n * px).toFixed(2)}" height="${(m.n * px).toFixed(2)}" fill="none" rx="1.5"`;
      return `<rect ${at} stroke="${halo}" stroke-width="5"/><rect ${at} stroke="${colr}" stroke-width="3"/>`;
    };
    col.zoom.innerHTML = h + zb(main, "var(--s2)") + (sec ? zb(sec, "var(--s3)") : "");
    if (i === n - 1) { value = a.data[off + r * H + c]; col.cnt.innerHTML = `<b>1 value</b> = ${f2(value)}`; }
    else col.cnt.innerHTML = `<b>${main.n}×${main.n}</b> = ${main.n * main.n} ${p.img ? "pixels" : "cells"}${a.C > 1 ? `<br><span class="mut">in each of the ${a.C} maps</span>` : ""}`;
  });
  connectInside();

  // the sentence
  const L = cur.L, b = IN.block, prev = b ? `block ${b}'s output` : st.fromImage ? "the image" : `${st.before.label.toLowerCase()}'s output`;
  const input = st.fromImage ? "the image" : `${st.before.label.toLowerCase()}'s output`, cells = 2 * (b + 1) + 1;
  let t = `The value at row ${r}, column ${c} after block ${b + 1} is computed from a <b>3×3</b> patch of ${prev}${L.cin > 1 ? `, in all ${L.cin} maps` : ""}:
    <span class="mono">3·3·${L.cin} = ${fmt(9 * L.cin)}</span> numbers, one weight each, then BatchNorm and ReLU on the single result.`;
  if (b) t += ` Each of those 9 positions was itself computed from its own 3×3 patch of ${input}. The nine patches overlap and together cover <b>${cells}×${cells}</b> = ${cells * cells} ${st.fromImage ? "pixels" : "cells"}.`;
  if (!st.fromImage) t += ` One cell of ${input} already stands for a ${st.before.rf}×${st.before.rf} patch of the image and neighbouring cells are ${st.before.jump} pixels apart,
    so ${cells}×${cells} cells cover <span class="mono">${st.before.rf} + ${cells - 1}·${st.before.jump} = ${cur.rf}</span> pixels a side.`;
  const chain = ["1"]; for (let k = 1; k <= b + 1; k++) chain.push(`${2 * k + 1}×${2 * k + 1}`);
  t += `<br><b>Receptive field: ${chain.join(" → ")}${st.fromImage ? "" : ` cells = ${cur.rf}×${cur.rf}`} image pixels.</b> Nothing outside that square can change this value.`;
  if (clipped) t += ` <span class="mut">Here part of the window lies outside the map; <code>padding="same"</code> fills it with zeros (hatched).</span>`;
  if (sub) {
    const m = P[n - 3].main && patchOf(P[n - 3], subP, sub[0], sub[1]);
    t += `<br><span class="mut">Green: the value at row ${sub[0]}, column ${sub[1]} of “${subP.title.toLowerCase()}” and the ${m.n}×${m.n} patch it was computed from.</span>`;
  }
  $("#in-text").innerHTML = t;
  const sw = $("#in-sweep"); if (sw) sw.textContent = IN.timer ? "■ Stop" : "▶ Show the nine patches one by one";
}

// Pyramids between neighbouring maps: from a patch to the patch (or the single value) it feeds.
function connectInside() {
  if (IN.vol == null || !IN.row) return;
  const R = IN.row.getBoundingClientRect(), P = IN.panels;
  const rect = i => {
    const b = IN.cols[i].canvas.getBoundingClientRect(), m = P[i].main, H = P[i].H, k = b.width / H;
    const x0 = Math.max(0, m.c), y0 = Math.max(0, m.r), x1 = Math.min(H, m.c + m.n), y1 = Math.min(H, m.r + m.n);
    return [b.left - R.left + x0 * k, b.top - R.top + y0 * k, b.left - R.left + x1 * k, b.top - R.top + y1 * k].map(v => v.toFixed(1));
  };
  let h = "";
  for (let i = 0; i < P.length - 1; i++) {
    const A = rect(i), B = rect(i + 1);
    h += `<polygon points="${A[2]},${A[1]} ${B[0]},${B[1]} ${B[0]},${B[3]} ${A[2]},${A[3]}" fill="var(--s2)" fill-opacity=".16" stroke="var(--s2)" stroke-opacity=".75" stroke-width="1"/>`;
  }
  IN.con.innerHTML = h;
}
if (window.ResizeObserver) new ResizeObserver(connectInside).observe(insideEl);

function sweep() {
  const P = IN.panels, p = P[P.length - 2], m = p.main, cells = [];
  for (let y = 0; y < m.n; y++)
    for (let x = 0; x < m.n; x++) if (m.r + y >= 0 && m.c + x >= 0 && m.r + y < p.H && m.c + x < p.H) cells.push([m.r + y, m.c + x]);
  let k = 0;
  const step = () => {
    if (k >= cells.length) { stopSweep(); drawInside(); return; }
    IN.sub = cells[k++]; drawInside();
  };
  IN.timer = setInterval(step, 550); step();
}
function stopSweep() { if (IN.timer) clearInterval(IN.timer); IN.timer = null; IN.sub = null; }
