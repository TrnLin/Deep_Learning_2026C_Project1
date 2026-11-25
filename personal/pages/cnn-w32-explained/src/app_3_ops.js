// ---------------------------------------------------------------- section 4: convolution by hand
const C1 = CONVS[0];
let reveal = 1024, slideTimer = null; // how many output pixels the sliding animation has produced
(function kernelStrip() {
  $("#kstrip").innerHTML = Array.from({ length: C1.L.cout }, (_, f) => `<button data-f="${f}" aria-pressed="${f === S.filter}" aria-label="filter ${f + 1}"><canvas width="3" height="3"></canvas></button>`).join("");
  $$("#kstrip button").forEach(b => {
    const f = +b.dataset.f, k = C1.L.kernel.subarray(f * 9, f * 9 + 9), m = Math.max(...Array.from(k, Math.abs));
    paint($("canvas", b), Float32Array.from(k, v => v / m), 0, 3, 3, t => DIV(2 * t - 1), -1, 1);
  });
  $("#kstrip").addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    S.filter = +b.dataset.f; $$("#kstrip button").forEach(x => x.setAttribute("aria-pressed", x === b));
    drawConv(); drawBN();
  });
})();
function drawConv() {
  const f = S.filter, [r, c] = S.win, q = 14;
  const cin = paintBlocks($("#c-in"), S.x, 0, 32, 32, GRAY);
  cin.strokeStyle = "#ff9a3c"; cin.lineWidth = 3; cin.strokeRect((c - 1) * q + 1.5, (r - 1) * q + 1.5, 3 * q - 3, 3 * q - 3);
  const out = act(C1.relu).data, [, hi] = range(out, f * 1024, 1024);
  const cout = paintBlocks($("#c-out"), out, f * 1024, 32, 32, v => SEQ(v / (hi || 1)), i => (i < reveal ? 1 : 0.12));
  cout.strokeStyle = "#ff9a3c"; cout.lineWidth = 3; cout.strokeRect(c * q + 1.5, r * q + 1.5, q - 3, q - 3);
  const k = C1.L.kernel.subarray(f * 9, f * 9 + 9), km = Math.max(...Array.from(k, Math.abs));
  let patch = "", kern = "";
  for (let dr = -1; dr <= 1; dr++)
    for (let dc = -1; dc <= 1; dc++) {
      const rr = r + dr, cc = c + dc, inside = rr >= 0 && rr < 32 && cc >= 0 && cc < 32, v = inside ? S.x[rr * 32 + cc] : 0;
      const w = k[(dr + 1) * 3 + dc + 1], col = DIV(w / km);
      patch += `<span class="${inside ? "" : "pad0"}" ${inside ? `style="background:${css(GRAY(v))};color:${v > 0.55 ? "#111" : "#fff"}"` : ""}>${inside ? v.toFixed(2) : "0"}</span>`;
      kern += `<span style="background:${css(col)};color:${lum(col) > 0.55 ? "#111" : "#fff"}">${w.toFixed(2)}</span>`;
    }
  $("#c-patch").innerHTML = patch; $("#c-kernel").innerHTML = kern;
  $("#c-pos").textContent = `row ${r}, column ${c}`;
  const i = f * 1024 + r * 32 + c, conv = act(C1.conv).data[i], bn = act(C1.bn).data[i], rl = out[i];
  $("#c-chain").innerHTML = `sum of the 9 products = <b>${conv.toFixed(3)}</b><br>batch norm → <b>${bn.toFixed(3)}</b><br>ReLU, max(0, ·) → <b>${rl.toFixed(3)}</b>`;
  $("#c-outcap").textContent = `feature map of filter ${f + 1} (after ReLU)`;
}
function winAt(canvas, e) {
  const b = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(31, Math.floor((e.clientY - b.top) / b.height * 32))), Math.max(0, Math.min(31, Math.floor((e.clientX - b.left) / b.width * 32)))];
}
for (const id of ["#c-in", "#c-out"]) {
  $(id).addEventListener("mousemove", e => { if (slideTimer) return; S.win = winAt($(id), e); drawConv(); });
  $(id).addEventListener("click", e => { stopSlide(); S.win = winAt($(id), e); drawConv(); });
}
function stopSlide() { if (slideTimer) { cancelAnimationFrame(slideTimer); slideTimer = null; } reveal = 1024; $("#c-slide").textContent = "▶ Slide the filter"; }
$("#c-slide").onclick = () => {
  if (slideTimer) { stopSlide(); drawConv(); return; }
  $("#c-slide").textContent = "❚❚ Stop"; reveal = 0;
  const step = () => {
    reveal = Math.min(1024, reveal + (reduced ? 1024 : 3));
    const p = Math.min(1023, reveal); S.win = [Math.floor(p / 32), p % 32]; drawConv();
    if (reveal >= 1024) { slideTimer = null; stopSlide(); drawConv(); } else slideTimer = requestAnimationFrame(step);
  };
  slideTimer = requestAnimationFrame(step);
};
views.push(drawConv);

// ---------------------------------------------------------------- section 4: batch norm histogram
function drawBN() {
  const f = S.filter, B = C1.BN, a = act(C1.conv).data.subarray(f * 1024, (f + 1) * 1024), b = act(C1.bn).data.subarray(f * 1024, (f + 1) * 1024);
  const sd = Math.sqrt(B.variance[f] + 1e-3), signed = v => (v < 0 ? "− " : "+ ") + f2(Math.abs(v));
  $("#bn-formula").innerHTML = `y = ${f2(B.gamma[f])} · (x ${signed(-B.mean[f])}) / ${sd.toFixed(3)} ${signed(B.beta[f])}`;
  // two small histograms, each on its own axis: the shape stays, the scale and the position change
  const bins = 40, W = 320, L = 8, pw = W - 16, ph = 44;
  const panel = (d, top, colour, label) => {
    const [lo0, hi0] = range(d, 0, 1024), lo = Math.min(lo0, 0), hi = Math.max(hi0, 0), X = v => L + (v - lo) / (hi - lo) * pw;
    const h = new Array(bins).fill(0); for (const v of d) h[Math.min(bins - 1, Math.floor((v - lo) / (hi - lo) * bins))]++;
    const peak = Math.max(...h);
    let p = `M${L},${top + ph}`; h.forEach((n, i) => { const y = top + ph - n / peak * ph; p += `L${L + i / bins * pw},${y}L${L + (i + 1) / bins * pw},${y}`; });
    const zeroNearEdge = X(0) - L < 30 || L + pw - X(0) < 30;
    return `<text x="${L}" y="${top - 5}" style="fill:var(--fg)">${label}</text>
      <path d="${p}L${L + pw},${top + ph}Z" fill="color-mix(in srgb, ${colour} 30%, transparent)" stroke="${colour}" stroke-width="1.5"/>
      <line class="axisl" x1="${L}" y1="${top + ph}" x2="${L + pw}" y2="${top + ph}"/>
      <line x1="${X(0)}" y1="${top}" x2="${X(0)}" y2="${top + ph + 3}" stroke="var(--fg2)" stroke-dasharray="2 3"/>
      <text x="${L}" y="${top + ph + 13}">${f2(lo0)}</text><text x="${L + pw}" y="${top + ph + 13}" text-anchor="end">${f2(hi0)}</text>
      ${zeroNearEdge ? "" : `<text x="${X(0)}" y="${top + ph + 13}" text-anchor="middle">0</text>`}`;
  };
  $("#bn-hist").innerHTML = panel(a, 16, "var(--k-conv)", `after convolution (filter ${f + 1}, 1,024 values)`) + panel(b, 96, "var(--k-bn)", "after batch norm");
}
views.push(drawBN);

// ---------------------------------------------------------------- section 4: ReLU sparsity
views.push(() => {
  const rows = CONVS.map(s => { const d = act(s.relu).data; let z = 0; for (const v of d) if (v === 0) z++; return { label: s.label, v: z / d.length, n: d.length }; });
  const L = 48, R = 44, rowH = 24, pw = 320 - L - R;
  $("#relu-bars").innerHTML = rows.map((r, i) => `<g data-i="${i}"><rect x="0" y="${i * rowH + 2}" width="320" height="${rowH}" fill="transparent"/>
    <text x="${L - 8}" y="${i * rowH + 18}" text-anchor="end" style="fill:var(--fg)">${r.label}</text>
    <rect x="${L}" y="${i * rowH + 7}" width="${pw}" height="14" rx="3" fill="var(--wash)"/>
    <path d="M${L},${i * rowH + 7}h${Math.max(r.v * pw - 4, 0)}a4,4 0 0 1 4,4v6a4,4 0 0 1 -4,4h${-Math.max(r.v * pw - 4, 0)}z" fill="var(--k-relu)"/>
    <text x="${L + pw + 6}" y="${i * rowH + 18}" class="mono" style="fill:var(--fg)">${pct(r.v, 0)}</text></g>`).join("")
    + `<line class="axisl" x1="${L}" y1="4" x2="${L}" y2="${5 * rowH + 6}"/>`;
  $$("#relu-bars g").forEach(g => {
    const r = rows[+g.dataset.i];
    g.addEventListener("mousemove", e => showTip(`<b>${r.label}</b><br>${fmt(r.v * r.n)} of ${fmt(r.n)} values are 0 after ReLU`, e));
    g.addEventListener("mouseleave", hideTip);
  });
});

// ---------------------------------------------------------------- section 4: max pooling
views.push(() => {
  const inp = act(LAST_POOL.from), out = act(LAST_POOL.out), C = out.C;
  let ch = 0, best = -1;
  for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < 16; i++) s += out.data[c * 16 + i]; if (s > best) { best = s; ch = c; } }
  const a = inp.data.subarray(ch * 64, ch * 64 + 64), b = out.data.subarray(ch * 16, ch * 16 + 16), hi = Math.max(...a) || 1;
  const cell = (v, extra) => { const col = SEQ(v / hi); return `<span ${extra} style="background:${css(col)};color:${lum(col) > 0.6 ? "#111" : "#fff"}">${v >= 10 ? v.toFixed(0) : v.toFixed(1)}</span>`; };
  const pin = $("#pool-in"), pout = $("#pool-out");
  pin.innerHTML = Array.from(a, (v, i) => cell(v, `data-i="${i}"`)).join("");
  pout.innerHTML = Array.from(b, (v, i) => cell(v, `data-o="${i}"`)).join("");
  const idle = `Map ${ch + 1} of ${C}, the one with the largest total after pooling. Left: 8×8 after the last ReLU. Right: 4×4 after pooling.`;
  $("#pool-note").innerHTML = idle;
  const mark = o => {
    $$("span", pin).forEach(s => s.classList.remove("hl", "win")); $$("span", pout).forEach(s => s.classList.remove("hl"));
    pin.classList.toggle("fade", o != null); pout.classList.toggle("fade", o != null);
    if (o == null) { $("#pool-note").innerHTML = idle; return; }
    const r = Math.floor(o / 4), c = o % 4, idx = [0, 1, 8, 9].map(d => (2 * r) * 8 + 2 * c + d), vals = idx.map(i => a[i]);
    const w = idx[vals.indexOf(Math.max(...vals))];
    idx.forEach(i => pin.children[i].classList.add(i === w ? "win" : "hl")); pout.children[o].classList.add("hl");
    $("#pool-note").innerHTML = `Output cell (row ${r}, column ${c})<br><span class="mono" style="color:var(--fg)">max(${vals.map(v => v.toFixed(2)).join(", ")}) = <b>${Math.max(...vals).toFixed(2)}</b></span><br>Only the winner (orange outline) is passed on. In training, only the winner receives a gradient.`;
  };
  pout.onmousemove = e => { const s = e.target.closest("span"); mark(s ? +s.dataset.o : null); };
  pin.onmousemove = e => { const s = e.target.closest("span"); if (!s) return mark(null); const i = +s.dataset.i; mark(Math.floor(Math.floor(i / 8) / 2) * 4 + Math.floor((i % 8) / 2)); };
  pout.onmouseleave = pin.onmouseleave = () => mark(null);
});

// ---------------------------------------------------------------- section 5: dropout
let dropMode = "train", dropMask = null;
function newMask() { dropMask = Uint8Array.from({ length: 2048 }, () => (Math.random() < 0.3 ? 0 : 1)); }
function drawDrop() {
  const flat = act("flatten").data, cv = $("#drop"), ctx = cv.getContext("2d"), train = dropMode === "train";
  const sorted = Float32Array.from(flat).sort(), hi = sorted[Math.floor(0.995 * 2047)] || 1;
  ctx.clearRect(0, 0, 384, 192);
  const used = new Float32Array(2048); let off = 0;
  for (let i = 0; i < 2048; i++) {
    const keep = !train || dropMask[i]; if (!keep) off++;
    used[i] = keep ? flat[i] * (train ? 1 / 0.7 : 1) : 0;
    const x = (i % 64) * 6, y = Math.floor(i / 64) * 6;
    if (keep) { ctx.fillStyle = css(SEQ(Math.min(1, used[i] / (hi / 0.7)))); ctx.fillRect(x, y, 5, 5); }
    else { ctx.fillStyle = "rgba(128,128,128,.28)"; ctx.fillRect(x, y, 5, 5); ctx.fillStyle = "rgb(224,72,72)"; ctx.fillRect(x + 1.5, y + 1.5, 2, 2); }
  }
  const { probs } = denseProbs(used), k = argmax(probs), k0 = argmax(S.out.probs);
  $("#dropnote").innerHTML = train
    ? `<b>${fmt(off)} of 2,048</b> features switched off in this step (${pct(off / 2048)}, grey with a red dot); the rest are multiplied by 1.43. With this mask the output is <b>${CL[k]}</b> at ${pct(probs[k])}. Press "Next batch" a few times: the answer wobbles, and the dense layer has to cope.`
    : `All 2,048 features pass unchanged. The output is <b>${CL[k0]}</b> at ${pct(S.out.probs[k0])}, the same every time.`;
  $("#dropnext").disabled = !train; $("#dropnext").style.opacity = train ? 1 : 0.4;
}
newMask();
seg($("#dropmode"), v => { dropMode = v; drawDrop(); });
$("#dropnext").onclick = () => { newMask(); drawDrop(); };
$("#drop").onclick = () => { if (dropMode === "train") { newMask(); drawDrop(); } };
views.push(drawDrop);

// ---------------------------------------------------------------- section 5: label smoothing
function drawSmooth() {
  const eps = +$("#eps").value, p = S.out.probs, s = S.sample != null ? DATA.samples[S.sample] : null;
  const known = s && !s.junk, t = known ? s.y : argmax(p);
  const target = Array.from({ length: 9 }, (_, k) => (k === t ? 1 - eps : 0) + eps / 9);
  $("#epsv").textContent = eps.toFixed(2);
  let loss = 0, floor = 0;
  target.forEach((q, k) => { if (q > 0) { loss -= q * Math.log(Math.max(p[k], 1e-12)); floor -= q * Math.log(q); } });
  $("#target").innerHTML = `<span></span><span class="hd">target</span><span class="hd">model's output</span>` + target.map((q, k) =>
    `<span><b>${CL[k]}</b> <span class="mut">· ${DG[CL[k]]}</span></span>
     <span class="track" title="${pct(q, 2)}"><span class="fill" style="display:block;width:${100 * q}%;background:var(--s3)"></span></span>
     <span class="track" title="${pct(p[k], 2)}"><span class="fill" style="display:block;width:${100 * p[k]}%;background:var(--s1)"></span></span>`).join("");
  $("#loss-v").textContent = loss.toFixed(3); $("#loss-floor").textContent = floor.toFixed(3);
  $("#loss-note").innerHTML = `Target for the true class: 1 − ε + ε/9 = <b>${(1 - eps + eps / 9).toFixed(4)}</b>; for each other class: ε/9 = <b>${(eps / 9).toFixed(4)}</b>. Loss = −Σ target · ln(output).
    ${known ? "" : `<br>No trustworthy label for this image, so the true class is taken to be the model's own answer, ${CL[t]}.`}
    ${eps > 0 ? `<br>With ε > 0 the loss can never reach 0: answering 100% is now slightly wrong. That is why our training loss ends near ${DATA.history.loss[DATA.history.loss.length - 1].toFixed(2)} and not near 0.` : "<br>With ε = 0 this is the ordinary one-hot target, and a 100% confident correct answer gives loss 0."}`;
}
$("#eps").addEventListener("input", drawSmooth);
views.push(drawSmooth);
