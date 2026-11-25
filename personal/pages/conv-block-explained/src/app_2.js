// ---------------------------------------------------------------- 3a: all 32 filters before and after batch norm
views.push(function drawBNAll() {
  const rows = [];
  for (let f = 0; f < 32; f++) {
    const v = Float32Array.from(CONV.subarray(f * 1024, (f + 1) * 1024)).sort(), q = p => v[Math.round(p * 1023)];
    const { a, b } = f === S.f ? Core.affine(BN1, f, gam(), bet()) : Core.affine(BN1, f), y = p => a * q(p) + b;
    rows.push({ conv: [q(0.05), q(0.5), q(0.95)], bn: a >= 0 ? [y(0.05), y(0.5), y(0.95)] : [y(0.95), y(0.5), y(0.05)] });
  }
  const panel = (key, x0, colour, title) => {
    const M = 1.1 * Math.max(...rows.map(r => Math.max(Math.abs(r[key][0]), Math.abs(r[key][2])))), top = 26, bot = 130, mid = (top + bot) / 2, w = 290;
    const Y = v => mid - v / M * (bot - top) / 2;
    let h = `<text class="fgt" x="${x0}" y="12">${title}</text><line class="axisl" x1="${x0}" y1="${mid}" x2="${x0 + w}" y2="${mid}"/>
      <text x="${x0 - 5}" y="${mid + 4}" text-anchor="end">0</text><text x="${x0 - 5}" y="${top + 6}" text-anchor="end">${sg(M, M < 1 ? 2 : 1)}</text><text x="${x0 - 5}" y="${bot + 2}" text-anchor="end">${sg(-M, M < 1 ? 2 : 1)}</text>`;
    rows.forEach((r, f) => {
      const x = x0 + (f + 0.5) * w / 32, on = f === S.f, [lo, med, hi] = r[key];
      h += `<g class="fbar" data-f="${f}"><rect x="${x - w / 64}" y="${top - 6}" width="${w / 32}" height="${bot - top + 12}" fill="${on ? "color-mix(in srgb, " + MARK + " 22%, transparent)" : "transparent"}"/>
        <line x1="${x}" y1="${Y(lo)}" x2="${x}" y2="${Y(hi)}" stroke="${colour}" stroke-width="${on ? 4 : 3}" stroke-linecap="round" opacity="${on ? 1 : 0.6}"/>
        <circle cx="${x}" cy="${Y(med)}" r="${on ? 3.2 : 2.2}" fill="var(--fg)"/></g>`;
    });
    return h + `<text x="${x0}" y="146">filter 1</text><text x="${x0 + w}" y="146" text-anchor="end">32</text>`;
  };
  $("#bn-all").innerHTML = panel("conv", 44, "var(--k-conv)", "after convolution: a different scale per filter") + panel("bn", 386, "var(--k-bn)", "after batch norm: one common scale");
  $$("#bn-all .fbar").forEach(g => {
    const f = +g.dataset.f;
    g.addEventListener("click", () => setFilter(f));
    g.addEventListener("mousemove", e => showTip(`<b>filter ${f + 1}</b><br>after convolution: ${sg(rows[f].conv[0], 3)} to ${sg(rows[f].conv[2], 3)}<br>after batch norm: ${sg(rows[f].bn[0])} to ${sg(rows[f].bn[2])}`, e));
    g.addEventListener("mouseleave", hideTip);
  });
});

// ---------------------------------------------------------------- 3b: the four steps for one filter
let bnStep = 4, bnState = null, bnRaf = null, bnPlay = null;
function bnTargets() { // every step is y = a * x + b; R is half the width of the axis
  const f = S.f, mu = BN1.mean[f], s = sd(f), g = gam(), b = bet(), g0 = BN1.gamma[f], b0 = BN1.beta[f];
  const T = [{ a: 1, b: 0 }, { a: 1, b: -mu }, { a: 1 / s, b: -mu / s }, { a: g / s, b: -g * mu / s }, { a: g / s, b: b - g * mu / s }];
  const [lo, hi] = range(cur.conv), ext = t => Math.max(Math.abs(t.a * lo + t.b), Math.abs(t.a * hi + t.b));
  const Rh = 1.08 * Math.max(ext(T[0]) / s, ext(T[1]) / s, ext(T[2]), ext({ a: g0 / s, b: -g0 * mu / s }), ext({ a: g0 / s, b: b0 - g0 * mu / s }), ext(T[3]), ext(T[4]));
  T.forEach((t, i) => { t.R = i < 2 ? Rh * s : Rh; }); // steps 0 and 1 are in the raw units: dividing by sigma only relabels the axis
  return T;
}
function drawBNHist() {
  const { a, b, R } = bnState, L = 20, pw = 640, base = 150, top = 24, ph = base - top, bins = 64, h = new Array(bins).fill(0);
  let sum = 0, sq = 0, neg = 0;
  for (const v of cur.conv) { const y = a * v + b; sum += y; sq += y * y; if (y < 0) neg++; h[Math.max(0, Math.min(bins - 1, Math.floor((y + R) / (2 * R) * bins)))]++; }
  const mean = sum / 1024, std = Math.sqrt(Math.max(0, sq / 1024 - mean * mean)), peak = Math.max(...h), X = v => L + (v + R) / (2 * R) * pw;
  const colour = bnStep < 2 ? "var(--k-conv)" : "var(--k-bn)", d = R < 1 ? 3 : 2;
  let p = `M${L},${base}`; h.forEach((n, i) => { const y = base - n / peak * ph; p += `L${L + i / bins * pw},${y}L${L + (i + 1) / bins * pw},${y}`; });
  let s = `<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="var(--k-relu)" stroke-width="2" opacity=".35"/></pattern></defs>`;
  if (bnStep === 4) s += `<rect x="${L}" y="${top - 8}" width="${X(0) - L}" height="${ph + 8}" fill="url(#hatch)"/><text x="${L + 4}" y="${top + 2}" style="fill:var(--k-relu)">the ReLU will set this side to 0</text>`;
  s += `<path d="${p}L${L + pw},${base}Z" fill="color-mix(in srgb, ${colour} 30%, transparent)" stroke="${colour}" stroke-width="1.5"/>
    <line class="axisl" x1="${L}" y1="${base}" x2="${L + pw}" y2="${base}"/><line x1="${X(0)}" y1="${top - 8}" x2="${X(0)}" y2="${base + 4}" stroke="var(--fg2)" stroke-dasharray="2 3"/>`;
  for (const fr of [-1, -0.5, 0, 0.5, 1]) s += `<line class="axisl" x1="${X(fr * R)}" y1="${base}" x2="${X(fr * R)}" y2="${base + 4}"/><text class="monot" x="${X(fr * R)}" y="${base + 16}" text-anchor="${fr === -1 ? "start" : fr === 1 ? "end" : "middle"}">${fr === 0 ? "0" : sg(fr * R, d)}</text>`;
  const x1 = Math.max(L, X(mean - std)), x2 = Math.min(L + pw, X(mean + std)), xm = Math.max(L, Math.min(L + pw, X(mean)));
  s += `<line x1="${x1}" y1="${base + 28}" x2="${x2}" y2="${base + 28}" stroke="var(--fg)" stroke-width="2"/><line x1="${x1}" y1="${base + 24}" x2="${x1}" y2="${base + 32}" stroke="var(--fg)" stroke-width="2"/><line x1="${x2}" y1="${base + 24}" x2="${x2}" y2="${base + 32}" stroke="var(--fg)" stroke-width="2"/>
    <circle cx="${xm}" cy="${base + 28}" r="4" fill="var(--fg)"/><text x="${xm}" y="${base + 46}" text-anchor="${xm < 120 ? "start" : xm > 560 ? "end" : "middle"}">mean, and one standard deviation to each side</text>`;
  $("#bn-hist").innerHTML = s;
  $("#bn-stats").innerHTML = `<span>mean <b>${sg(mean, d)}</b></span><span>standard deviation <b>${sg(std, d)}</b></span><span>below 0: <b>${pct(neg / 1024)}</b> of the 1,024 values</span>`;
}
function bnText() {
  const f = S.f, mu = BN1.mean[f], va = BN1.variance[f], s = sd(f), g = gam(), b = bet(), par = v => (v < 0 ? `(${sg(v, 3)})` : sg(v, 3));
  const cl = i => (bnStep === i ? "on" : bnStep < i ? "off" : "");
  $("#bn-formula").innerHTML = `y = <span class="${cl(3)}">γ ·</span> <span class="${cl(1)}">(x − μ)</span> <span class="${cl(2)}">/ σ</span> <span class="${cl(4)}">+ β</span>
    &nbsp; = &nbsp; <span class="${cl(3)}">${sg(g)} ·</span> <span class="${cl(1)}">(x − ${par(mu)})</span> <span class="${cl(2)}">/ ${s.toFixed(3)}</span> <span class="${cl(4)}">+ ${par(b)}</span>`;
  const share = Math.sqrt(va / (va + Core.EPS));
  $("#bn-note").innerHTML = [
    `<b>What the convolution produced</b> for this image with filter ${f + 1}: 1,024 numbers. Where they are centred and how wide they spread depends on the nine weights, and it changes every time the weights are updated.`,
    `<b>Subtract the stored mean</b> μ = ${sg(mu, 3)}. The values are now centred near 0 (for this image their mean is ${sg(cur.conv.reduce((a, v) => a + v, 0) / 1024 - mu, 3)}). μ is the average over all training images, so a single image need not land exactly on 0.`,
    `<b>Divide by σ</b> = √(stored variance + ε) = √(${va.toFixed(5)} + 0.001) = ${s.toFixed(3)}. The picture does not move: only the numbers on the axis change, so that a typical value is now about ${share > 0.9 ? "1" : sg(share, 1)} instead of about ${sg(Math.sqrt(va), 2)}.
      ${share > 0.9 ? "" : ` For this filter the variance is so small that the safety term ε = 0.001 matters: the spread ends near ${sg(share, 1)}, not 1.`}`,
    `<b>Multiply by γ</b> = ${sg(g)}${S.gamma == null ? ", a number the network learned" : " (your value)"}. It sets how wide the values are. γ above 1 stretches, below 1 squeezes.`,
    `<b>Add β</b> = ${sg(b)}${S.beta == null ? ", also learned" : " (your value)"}. It slides the whole histogram left or right, and so decides how much of it lies below 0, where the ReLU will remove it. This is why the convolution needs no bias of its own.`,
  ][bnStep];
  $("#bn-g").value = g; $("#bn-b").value = b; $("#bn-gv").textContent = sg(g); $("#bn-bv").textContent = sg(b);
  press($("#bn-steps"), bnStep);
}
function goBN(step, animate) {
  bnStep = step; bnText();
  const T = bnTargets()[step];
  cancelAnimationFrame(bnRaf);
  if (!animate || reduced || !bnState) { bnState = { a: T.a, b: T.b, R: T.R }; drawBNHist(); return; }
  const from = { ...bnState }, t0 = performance.now();
  const tick = now => {
    const t = Math.min(1, (now - t0) / 520), e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    bnState = { a: from.a + (T.a - from.a) * e, b: from.b + (T.b - from.b) * e, R: from.R + (T.R - from.R) * e };
    drawBNHist();
    if (t < 1) bnRaf = requestAnimationFrame(tick);
  };
  bnRaf = requestAnimationFrame(tick);
}
function stopPlay() { clearTimeout(bnPlay); bnPlay = null; $("#bn-play").textContent = "▶ Play the steps"; }
seg($("#bn-steps"), v => { stopPlay(); goBN(+v, true); });
$("#bn-play").onclick = () => {
  if (bnPlay) return stopPlay();
  $("#bn-play").textContent = "❚❚ Stop"; goBN(0, false);
  const next = () => { if (bnStep >= 4) return stopPlay(); goBN(bnStep + 1, true); bnPlay = setTimeout(next, 1700); };
  bnPlay = setTimeout(next, 1100);
};
function slide() { stopPlay(); bnStep = 4; setParams(+$("#bn-g").value, +$("#bn-b").value); }
$("#bn-g").addEventListener("input", slide); $("#bn-b").addEventListener("input", slide);
$("#bn-reset").onclick = () => setParams(null, null);
views.push(() => goBN(bnStep, false));

// ---------------------------------------------------------------- 3c: batch statistics against the stored ones
const BD = { n: 8, dots: [], f: -1 };
function drawOne() {
  const idx = Array.from({ length: NS }, (_, i) => i); let s = 0, q = 0;
  for (let j = 0; j < BD.n; j++) { const k = j + Math.floor(Math.random() * (NS - j)); [idx[j], idx[k]] = [idx[k], idx[j]]; s += STAT.sum[idx[j] * 32 + S.f]; q += STAT.sq[idx[j] * 32 + S.f]; }
  const mean = s / (BD.n * 1024);
  BD.dots.push({ n: BD.n, mean, std: Math.sqrt(Math.max(0, q / (BD.n * 1024) - mean * mean)) });
  if (BD.dots.length > 60) BD.dots.shift();
}
function drawBD(fresh) {
  const f = S.f, single = Array.from({ length: NS }, (_, i) => { const m = STAT.sum[i * 32 + f] / 1024; return { mean: m, std: Math.sqrt(Math.max(0, STAT.sq[i * 32 + f] / 1024 - m * m)) }; });
  const stored = { mean: BN1.mean[f], std: Math.sqrt(BN1.variance[f]) }, L = 96, pw = 560;
  const row = (key, y, label) => {
    const all = single.map(d => d[key]).concat(stored[key]); let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.08 || 0.01; lo -= pad; hi += pad;
    const X = v => L + (v - lo) / (hi - lo) * pw;
    let h = `<text class="fgt" x="${L - 10}" y="${y + 4}" text-anchor="end">${label}</text><line class="axisl" x1="${L}" y1="${y}" x2="${L + pw}" y2="${y}"/>
      <text class="monot" x="${L}" y="${y + 20}">${sg(lo, 4)}</text><text class="monot" x="${L + pw}" y="${y + 20}" text-anchor="end">${sg(hi, 4)}</text>
      <line x1="${X(stored[key])}" y1="${y - 20}" x2="${X(stored[key])}" y2="${y + 10}" stroke="var(--fg)" stroke-width="2"/>
      <text class="fgt" x="${X(stored[key])}" y="${y - 25}" text-anchor="${X(stored[key]) > L + pw - 90 ? "end" : X(stored[key]) < L + 90 ? "start" : "middle"}">stored in the model: ${sg(stored[key], 4)}</text>`;
    BD.dots.forEach((d, i) => {
      const last = i === BD.dots.length - 1, on = d.n === BD.n;
      h += `<circle class="dot ${last && fresh ? "new" : ""}" cx="${X(d[key])}" cy="${y - 7 + (i * 7) % 5 - 2}" r="${last ? 5 : 4}" fill="var(--k-bn)" opacity="${last ? 1 : on ? 0.5 : 0.15}" ${last ? `stroke="var(--fg)" stroke-width="1.5"` : ""}/>`;
    });
    return h;
  };
  $("#bd").innerHTML = row("mean", 42, "batch mean") + row("std", 104, "batch std");
  const mine = BD.dots.filter(d => d.n === BD.n).map(d => d.mean), lo = Math.min(...mine), hi = Math.max(...mine);
  $("#bd-note").innerHTML = mine.length < 2 ? `Draw a few batches of ${BD.n}.`
    : `${mine.length} batches of <b>${BD.n}</b> image${BD.n > 1 ? "s" : ""}: their means for filter ${f + 1} lie between ${sg(lo, 4)} and ${sg(hi, 4)}. ${BD.n <= 2 ? "Small batches jump around a lot: the normalised output of an image would depend on which other images happen to be in its batch." : BD.n >= 16 ? "Large batches agree closely with each other. Training used 128 images per batch, which is steadier still." : "Try a batch size of 1, then 32."}
      The little noise that remains during training acts as a mild regulariser. At prediction time there is none, because the stored value is used.
      The stored values were averaged over the training images, so they need not sit exactly in the middle of these validation batches.`;
}
seg($("#bd-n"), v => { BD.n = +v; for (let i = 0; i < 8; i++) drawOne(); drawBD(true); });
$("#bd-draw").onclick = () => { drawOne(); drawBD(true); };
$("#bd-draw10").onclick = () => { for (let i = 0; i < 10; i++) drawOne(); drawBD(true); };
$("#bd-clear").onclick = () => { BD.dots = []; drawBD(false); };
views.push(() => { if (BD.f !== S.f) { BD.f = S.f; BD.dots = []; for (let i = 0; i < 12; i++) drawOne(); } drawBD(false); });

// ---------------------------------------------------------------- 3d: batch norm merged into the kernel
views.push(function drawFold() {
  const f = S.f, { a, b } = Core.affine(BN1, f, gam(), bet()), k = kernel(f), k2 = Float32Array.from(k, v => v * a), km = maxAbs(k, 0, 9), km2 = maxAbs(k2, 0, 9);
  const par = v => (v < 0 ? `(${sg(v, 3)})` : sg(v, 3));
  $("#fold-formula").innerHTML = `a = γ / σ = ${sg(gam())} / ${sd(f).toFixed(3)} = <b>${sg(a)}</b> &nbsp;&nbsp; b = β − a · μ = ${par(bet())} − ${sg(a)} · ${par(BN1.mean[f])} = <b>${sg(b, 3)}</b>`;
  grid3($("#fold-k"), k, v => DIV(v / km), v => sg(v));
  grid3($("#fold-k2"), k2, v => DIV(v / km2), v => sg(v));
  $("#fold-klab").textContent = `filter ${f + 1}`; $("#fold-a").textContent = sg(a); $("#fold-b").textContent = sg(b, 3);
  const y = Core.conv3x3(X, 1, 32, 32, k2, 1); let worst = 0;
  for (let i = 0; i < 1024; i++) worst = Math.max(worst, Math.abs(y[i] + b - cur.bn[i]));
  $("#fold-note").innerHTML = `Checked just now on this image: convolving with the merged kernel and adding b gives the same 1,024 values as convolution followed by batch norm (largest difference ${worst.toExponential(1)}).
    Libraries that prepare a model for fast prediction do this merge, so BatchNorm then costs nothing. During training it cannot be merged, because the batch statistics change at every step.`;
});

// ---------------------------------------------------------------- 4a: ReLU on the selected filter
views.push(function drawReluStatic() {
  let neg = 0; for (const v of cur.bn) if (v <= 0) neg++;
  $("#relu-pct").textContent = pct(neg / 1024) + " set to 0";
  $("#relu-pctl").innerHTML = `${fmt(neg)} of the 1,024 values of filter ${S.f + 1} are not positive after batch norm. The other ${fmt(1024 - neg)} pass through unchanged.`;
});
pixelViews.push(function drawReluPlot() {
  const R = bnTargets()[4].R, L = 16, pw = 368, axisY = 168, topY = 14, hb = 252, hh = 54, bins = 48;
  const Xp = v => L + (v + R) / (2 * R) * pw, Yp = v => axisY - v / R * (axisY - topY);
  const h = new Array(bins).fill(0); for (const v of cur.bn) h[Math.max(0, Math.min(bins - 1, Math.floor((v + R) / (2 * R) * bins)))]++;
  const peak = Math.max(...h), [r, c] = P(), x = cur.bn[r * 32 + c], y = Math.max(0, x);
  let s = `<line class="axisl" x1="${L}" y1="${axisY}" x2="${L + pw}" y2="${axisY}"/><line class="axisl" x1="${Xp(0)}" y1="${axisY}" x2="${Xp(0)}" y2="${topY}"/>
    <text x="${L + pw}" y="${axisY - 6}" text-anchor="end">input (after batch norm)</text><text x="${Xp(0) - 6}" y="${topY + 8}" text-anchor="end">output</text>`;
  for (const fr of [-1, -0.5, 0.5, 1]) s += `<text class="monot" x="${Xp(fr * R)}" y="${axisY + 14}" text-anchor="${fr === -1 ? "start" : fr === 1 ? "end" : "middle"}">${sg(fr * R, 1)}</text>`;
  s += `<text class="monot" x="${Xp(0) - 6}" y="${Yp(R / 2) + 4}" text-anchor="end">${sg(R / 2, 1)}</text><line class="axisl" x1="${Xp(0) - 3}" y1="${Yp(R / 2)}" x2="${Xp(0)}" y2="${Yp(R / 2)}"/><text class="monot" x="${Xp(0)}" y="${axisY + 14}" text-anchor="middle">0</text>`;
  h.forEach((n, i) => {
    const v0 = -R + i * 2 * R / bins, bw = pw / bins, hgt = n / peak * hh, posBin = v0 + R / bins > 0;
    if (n) s += `<rect x="${L + i * bw + 0.5}" y="${hb - hgt}" width="${bw - 1}" height="${hgt}" rx="1" fill="${posBin ? "var(--k-relu)" : "var(--k-plain)"}" opacity="${posBin ? 1 : 0.55}"/>`;
  });
  s += `<line class="axisl" x1="${L}" y1="${hb}" x2="${L + pw}" y2="${hb}"/><text x="${L}" y="${hb + 14}">grey: becomes 0</text><text x="${L + pw}" y="${hb + 14}" text-anchor="end">orange: kept</text>
    <path d="M${Xp(-R)},${Yp(0)}L${Xp(0)},${Yp(0)}L${Xp(R)},${Yp(R)}" fill="none" stroke="var(--k-relu)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
    <line x1="${Xp(x)}" y1="${hb}" x2="${Xp(x)}" y2="${Yp(y)}" stroke="var(--fg)" stroke-dasharray="2 3"/><line x1="${Xp(x)}" y1="${Yp(y)}" x2="${Xp(0)}" y2="${Yp(y)}" stroke="var(--fg)" stroke-dasharray="2 3"/>
    <circle cx="${Xp(x)}" cy="${Yp(y)}" r="6" fill="${MARK}" stroke="var(--fg)" stroke-width="1.5"/>`;
  $("#relu-plot").innerHTML = s;
  $("#relu-pix").innerHTML = `Marked pixel (row ${r}, column ${c}): <span class="mono"><b>${sg(x, 3)}</b> → <b>${sg(y, 3)}</b></span><br><span class="mut small">${x > 0 ? "Positive, so it passes. The slope here is 1: in training, the gradient passes back unchanged." : "Not positive, so the output is 0. The slope here is 0: in training, no gradient passes back through this value."}</span>`;
});

// ---------------------------------------------------------------- 4b: how often each filter is on
const ACTIVE = Array.from({ length: 32 }, (_, f) => { let p = 0; for (let i = 0; i < NS; i++) p += STAT.pos[i * 32 + f]; return p / (NS * 1024); });
views.push(function drawReluFilters() {
  const L = 34, w = 612 / 32, top = 10, base = 96, Y = v => base - v * (base - top);
  let h = "";
  for (const t of [0, 0.5, 1]) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="646" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${pct(t)}</text>`;
  for (let f = 0; f < 32; f++) {
    const x = L + f * w, on = f === S.f, here = STAT.pos[S.sample * 32 + f] / 1024, hb = Math.max(ACTIVE[f] * (base - top), 1);
    h += `<g class="fbar" data-f="${f}"><rect x="${x}" y="${top}" width="${w}" height="${base - top + 12}" fill="${on ? "color-mix(in srgb, " + MARK + " 22%, transparent)" : "transparent"}"/>
      <path class="b" d="M${x + 3},${base}v${-(hb - 2)}a2,2 0 0 1 2,-2h${w - 10}a2,2 0 0 1 2,2v${hb - 2}z" fill="var(--k-relu)" opacity="${on ? 1 : 0.7}"/>
      <line x1="${x + 1}" y1="${Y(here)}" x2="${x + w - 1}" y2="${Y(here)}" stroke="var(--fg)" stroke-width="2"/></g>`;
  }
  h += `<line class="axisl" x1="${L}" y1="${base}" x2="646" y2="${base}"/><text x="${L}" y="${base + 16}">filter 1</text><text x="646" y="${base + 16}" text-anchor="end">32</text>`;
  $("#relu-filters").innerHTML = h;
  $$("#relu-filters .fbar").forEach(g => {
    const f = +g.dataset.f;
    g.addEventListener("click", () => setFilter(f));
    g.addEventListener("mousemove", e => showTip(`<b>filter ${f + 1}</b><br>positive in ${pct(ACTIVE[f], 1)} of all values (60 images)<br>this image: ${pct(STAT.pos[S.sample * 32 + f] / 1024, 1)}`, e));
    g.addEventListener("mouseleave", hideTip);
  });
});
const lowF = ACTIVE.indexOf(Math.min(...ACTIVE)), highF = ACTIVE.indexOf(Math.max(...ACTIVE)), deadN = ACTIVE.filter(v => v === 0).length;
$("#relu-dead").innerHTML = `Over the 60 images, the least active filter is ${lowF + 1} (positive in ${pct(ACTIVE[lowF], 1)} of its values) and the most active is ${highF + 1} (${pct(ACTIVE[highF], 1)}).
  ${deadN ? `<b>${deadN} filter${deadN > 1 ? "s are" : " is"} never positive</b> on these images.` : `<b>No filter is dead</b> in this block: every one fires somewhere.`}
  On average ${pct(ACTIVE.reduce((a, b) => a + b, 0) / 32)} of the block's output is non-zero.`;

// ---------------------------------------------------------------- 4c: why a non-linearity (toy)
const TOY = { act: "relu", t: [-1.5, 0, 1.5], col: ["var(--s1)", "var(--s3)", "#8a6fe0"] };
function drawToy() {
  const v = [1, 2, 3].map(i => +$("#toy-" + i).value), relu = TOY.act === "relu", L = 12, pw = 296, top = 8, bot = 182;
  v.forEach((x, i) => { $(`#toy-${i + 1}v`).textContent = sg(x, 1); });
  const Xp = x => L + (x + 3) / 6 * pw, Yp = y => (top + bot) / 2 - y / 4 * (bot - top) / 2, act = z => (relu ? Math.max(0, z) : z);
  const unit = (i, x) => v[i] * act(x - TOY.t[i]), total = x => unit(0, x) + unit(1, x) + unit(2, x);
  const line = fn => { let p = ""; for (let i = 0; i <= 120; i++) { const x = -3 + i / 20; p += (i ? "L" : "M") + Xp(x).toFixed(1) + "," + Yp(fn(x)).toFixed(1); } return p; };
  let s = `<defs><clipPath id="toyclip"><rect x="${L}" y="${top}" width="${pw}" height="${bot - top}"/></clipPath></defs>
    <line class="axisl" x1="${L}" y1="${Yp(0)}" x2="${L + pw}" y2="${Yp(0)}"/><line class="axisl" x1="${Xp(0)}" y1="${top}" x2="${Xp(0)}" y2="${bot}"/>
    <text x="${L + pw}" y="${Yp(0) - 5}" text-anchor="end">x</text><text x="${Xp(0) + 5}" y="${top + 9}">y</text><g clip-path="url(#toyclip)">`;
  for (let i = 0; i < 3; i++) s += `<path d="${line(x => unit(i, x))}" fill="none" stroke="${TOY.col[i]}" stroke-width="1.5" opacity=".75"/>`;
  s += `<path d="${line(total)}" fill="none" stroke="var(--fg)" stroke-width="2.8" stroke-linejoin="round"/>`;
  if (relu) TOY.t.forEach((t, i) => { if (v[i] !== 0) s += `<circle cx="${Xp(t)}" cy="${Yp(total(t))}" r="4.5" fill="${TOY.col[i]}" stroke="var(--fg)" stroke-width="1.5"/>`; });
  $("#toy").innerHTML = s + "</g>";
  const slope = v[0] + v[1] + v[2], c0 = -(v[0] * TOY.t[0] + v[1] * TOY.t[1] + v[2] * TOY.t[2]), bends = v.filter(x => x !== 0).length;
  $("#toy-note").innerHTML = relu
    ? `Thin lines: the three units, each switching on at its own threshold (dots). Thick line: their sum, a line with <b>${bends} bend${bends === 1 ? "" : "s"}</b>. More units give more bends, and enough bends can follow any curve.`
    : `Without ReLU each unit is just x − tᵢ, so the sum is y = (v₁ + v₂ + v₃) · x + c = <b>${sg(slope, 1)} · x ${c0 < 0 ? "−" : "+"} ${Math.abs(c0).toFixed(1)}</b>: one straight line, whatever the weights are. A stack of such layers would still be one straight line, and five conv blocks could do no more than one.`;
}
seg($("#toy-act"), v => { TOY.act = v; drawToy(); });
[1, 2, 3].forEach(i => $("#toy-" + i).addEventListener("input", drawToy));
drawToy();

// ---------------------------------------------------------------- 4d: ReLU against sigmoid and tanh
const ACT = {
  kind: "relu", x: null,
  relu: { f: x => Math.max(0, x), d: x => (x > 0 ? 1 : 0), note: `The slope is exactly <b>1</b> for every positive input and 0 for every negative one. On an active path the ReLU does not shrink the gradient at all, so even the first of our five blocks still learns. It is also the cheapest of the three: one comparison per value.` },
  sigmoid: { f: x => 1 / (1 + Math.exp(-x)), d: x => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }, note: `The slope is never more than <b>0.25</b>, and close to 0 once |x| is above about 4. Five such layers multiply the gradient by at most 0.25⁵ ≈ 0.001, so the early layers almost stop learning (the vanishing gradient). Sigmoid is still the right choice for an output that must lie between 0 and 1.` },
  tanh: { f: Math.tanh, d: x => 1 - Math.tanh(x) ** 2, note: `Centred on 0, with slope up to <b>1</b>, but only near x = 0: at x = 2 the slope is already 0.07. Better than sigmoid, but it still flattens on both sides, so large activations stop passing gradient.` },
};
function drawAct() {
  const A = ACT[ACT.kind], L = 12, pw = 296, top = 8, bot = 182, y0 = -1.3, y1 = 2.3;
  const Xp = x => L + (x + 5) / 10 * pw, Yp = y => bot - (y - y0) / (y1 - y0) * (bot - top);
  const line = fn => { let p = "", pen = false, prev = null; for (let i = 0; i <= 200; i++) { const x = -5 + i / 20, y = fn(x); p += (pen && Math.abs(y - prev) < 0.5 ? "L" : "M") + Xp(x).toFixed(1) + "," + Yp(y).toFixed(1); pen = true; prev = y; } return p; };
  let s = `<defs><clipPath id="actclip"><rect x="${L}" y="${top}" width="${pw}" height="${bot - top}"/></clipPath></defs>
    <line class="axisl" x1="${L}" y1="${Yp(0)}" x2="${L + pw}" y2="${Yp(0)}"/><line class="axisl" x1="${Xp(0)}" y1="${top}" x2="${Xp(0)}" y2="${bot}"/>
    <line class="gridl" x1="${L}" y1="${Yp(1)}" x2="${L + pw}" y2="${Yp(1)}"/><text x="${L + 2}" y="${Yp(1) - 4}">1</text><text x="${L + 2}" y="${Yp(0) - 4}">0</text>
    <text x="${L + pw}" y="${Yp(0) + 13}" text-anchor="end">x = 5</text><text x="${L}" y="${Yp(0) + 13}">−5</text>
    <g clip-path="url(#actclip)"><path d="${line(A.d)}" fill="none" stroke="var(--s2)" stroke-width="2" stroke-dasharray="5 4"/><path d="${line(A.f)}" fill="none" stroke="var(--s1)" stroke-width="2.6" stroke-linejoin="round"/>`;
  if (ACT.x != null) s += `<line x1="${Xp(ACT.x)}" y1="${top}" x2="${Xp(ACT.x)}" y2="${bot}" stroke="var(--fg2)" stroke-dasharray="2 3"/>
    <circle cx="${Xp(ACT.x)}" cy="${Yp(A.f(ACT.x))}" r="4.5" fill="var(--s1)" stroke="var(--fg)" stroke-width="1.5"/><circle cx="${Xp(ACT.x)}" cy="${Yp(A.d(ACT.x))}" r="4.5" fill="var(--s2)" stroke="var(--fg)" stroke-width="1.5"/>`;
  $("#act").innerHTML = s + "</g>";
  const x = ACT.x == null ? 2 : ACT.x;
  $("#act-read").innerHTML = `<span>x = <b>${sg(x, 1)}</b></span><span style="color:var(--s1)">value <b>${sg(A.f(x))}</b></span><span style="color:var(--s2)">slope <b>${sg(A.d(x))}</b></span>`;
  $("#act-note").innerHTML = A.note;
}
seg($("#act-kind"), v => { ACT.kind = v; drawAct(); });
$("#act").addEventListener("mousemove", e => { const b = $("#act").getBoundingClientRect(); ACT.x = Math.max(-5, Math.min(5, Math.round((((e.clientX - b.left) / b.width * 320 - 12) / 296 * 10 - 5) * 10) / 10)); drawAct(); });
$("#act").addEventListener("mouseleave", () => { ACT.x = null; drawAct(); });
drawAct();
