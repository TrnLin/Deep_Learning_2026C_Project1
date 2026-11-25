// ---------------------------------------------------------------- section 3: phase retrieval, live
const PH = DATA.phase, N_IT = PH.n_hio + PH.n_er;
(function loopDiagram() {
  const nodes = [["estimate", "starts as random noise", "inside the box"], ["FFT", "keep its phase,", "use the given magnitude"],
    ["inverse FFT", "gives a new image", ""], ["repair", "where it is outside the box", "or negative: push it back"]];
  const w = 160, gap = (720 - 4 * w - 12) / 3, x = i => 6 + i * (w + gap), mid = i => x(i) + w / 2;
  let h = `<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L8,4L0,8z" style="fill:var(--fg2)"/></marker></defs>`;
  nodes.forEach(([t, a, b], i) => {
    h += `<rect x="${x(i)}" y="4" width="${w}" height="58" rx="6"/><text class="t" x="${mid(i)}" y="22" text-anchor="middle">${t}</text>
      <text x="${mid(i)}" y="38" text-anchor="middle" style="font-size:10.5px">${a}</text><text x="${mid(i)}" y="51" text-anchor="middle" style="font-size:10.5px">${b}</text>`;
    if (i < 3) h += `<path class="arrow" d="M${x(i) + w + 2},33H${x(i + 1) - 3}" marker-end="url(#ah)"/>`;
  });
  h += `<path class="arrow" d="M${mid(3)},63V84H${mid(0)}V66" marker-end="url(#ah)"/><text x="360" y="80" text-anchor="middle" style="font-size:10.5px">${PH.n_hio} times, then ${PH.n_er} plain clean-up steps</text>`;
  if (!reduced) h += `<circle class="dot" r="4"><animateMotion dur="5s" repeatCount="indefinite" path="M${mid(0)},63H${mid(3)}V84H${mid(0)}Z"/></circle>`;
  $("#hio-loop").innerHTML = h;
})();

const HC = { L: 38, R: 10, T: 8, B: 20, W: 300, H: 150 };
HC.pw = HC.W - HC.L - HC.R; HC.ph = HC.H - HC.T - HC.B;
HC.X = it => HC.L + it / N_IT * HC.pw;
HC.Y = v => HC.T + HC.ph * (-Math.log10(Math.max(1e-3, Math.min(1, v)))) / 3;
(function hioChartFrame() {
  let h = "";
  for (const t of [1, 0.1, 0.01, 0.001]) h += `<line class="gridl" x1="${HC.L}" y1="${HC.Y(t)}" x2="${HC.L + HC.pw}" y2="${HC.Y(t)}"/><text x="${HC.L - 6}" y="${HC.Y(t) + 4}" text-anchor="end">${t}</text>`;
  for (const t of [0, 300, 600, 900]) h += `<text x="${HC.X(t)}" y="${HC.H - 5}" text-anchor="middle">${t}</text>`;
  h += `<line x1="${HC.X(PH.n_hio)}" x2="${HC.X(PH.n_hio)}" y1="${HC.T}" y2="${HC.T + HC.ph}" stroke="var(--line)" stroke-dasharray="2 3"/>
    <text x="${HC.X(PH.n_hio) - 4}" y="${HC.T + 10}" text-anchor="end" style="font-size:10px">clean-up →</text>
    <line x1="${HC.L}" x2="${HC.L + HC.pw}" y1="${HC.Y(PH.tolerance)}" y2="${HC.Y(PH.tolerance)}" stroke="var(--good)" stroke-dasharray="4 3"/>
    <text x="${HC.L + 4}" y="${HC.Y(PH.tolerance) + 12}" style="fill:var(--good);font-size:10px">trusted below ${PH.tolerance}</text>
    <path id="hio-path" class="ln" stroke="var(--s1)" d=""/><circle id="hio-dot" r="4" fill="var(--s1)" stroke="var(--cardc)" stroke-width="2"/>`;
  $("#hio-chart").innerHTML = h;
})();

const H = { st: null, seed: 1, pts: [], raf: 0, running: false, visible: false, x: null };
function hioDraw() {
  const g = Aug.positive(H.st.g), sp = Aug.spectrum(g), err = Aug.rms(sp, H.x);
  if (!H.pts.length || H.pts[H.pts.length - 1][0] !== H.st.it) H.pts.push([H.st.it, err]);
  paintDigit($("#hio-est"), g); paintSpec($("#hio-spec"), sp);
  $("#hio-path").setAttribute("d", path(H.pts.map(([it, e]) => [HC.X(it), HC.Y(e)])));
  $("#hio-dot").setAttribute("cx", HC.X(H.st.it)); $("#hio-dot").setAttribute("cy", HC.Y(err));
  $("#hio-it").textContent = `iteration ${H.st.it} / ${N_IT} · error ${err.toFixed(4)}`;
  return { g, err };
}
function hioFinish() {
  H.running = false; $("#hio-play").textContent = "Run again";
  const { g, err } = hioDraw(), ref = source(S.i), limit = 0.1 * peakOf(ref), c = Aug.centre(g);
  const near = a => { let m = Infinity; for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) m = Math.min(m, Aug.rms(Aug.roll(a, dr, dc), ref)); return m; };
  const same = near(c) < limit, turned = !same && near(Aug.centre(Aug.turn180(c))) < limit, el = $("#hio-status");
  if (err > PH.tolerance) el.innerHTML = `<b>This start got stuck at ${err.toFixed(3)}, above ${PH.tolerance}.</b> That happens with about one random start in four. It is why the project runs ${PH.restarts} starts per image and keeps the one that fits best. Press "New random start".`;
  else if (turned) el.innerHTML = `<b>Round-trip error ${err.toFixed(4)}: it fits. But the digit came out turned by 180°.</b> The spectrum cannot tell a digit from its 180° turn (section 7). For the augmentation this does not matter: a turned digit that is slanted or bent gives the same spectra as the upright one.`;
  else if (same) el.innerHTML = `<b>Round-trip error ${err.toFixed(4)}, ${err < PH.tolerance / 4 ? "far below" : "below"} ${PH.tolerance}.</b> Starting from noise and using only the given spectrum, the loop arrived at the digit that the project stored for this image. The label was never used.`;
  else el.innerHTML = `<b>Round-trip error ${err.toFixed(4)}: it fits.</b> The picture is a shifted copy of the stored digit; a shift does not change the spectrum, and the project centres every digit afterwards.`;
}
function hioFrame() {
  if (!H.running) return;
  const it = H.st.it, n = Math.min(N_IT - it, it < 40 ? 1 : it < 160 ? 3 : 14);
  Aug.hioStep(H.st, n, PH.n_hio, PH.beta);
  if (H.st.it >= N_IT) return hioFinish();
  hioDraw(); H.raf = requestAnimationFrame(hioFrame);
}
function hioReset(run) {
  cancelAnimationFrame(H.raf); H.running = false;
  H.x = given(S.i); H.pts = [];
  H.st = Aug.hioStart(H.x, DATA.samples[S.i].M, Aug.rng(1000 * S.i + H.seed));
  paintSpec($("#hio-given"), H.x); hioDraw();
  $("#hio-status").innerHTML = `The estimate starts as random noise inside the box. Press "Run retrieval" and watch a digit appear.`;
  $("#hio-play").textContent = "Run retrieval";
  if (run) hioRun();
}
function hioRun() {
  if (H.st.it >= N_IT) return hioReset(true);
  if (reduced) { Aug.hioStep(H.st, N_IT - H.st.it, PH.n_hio, PH.beta); H.pts.push([N_IT / 2, Aug.rms(Aug.spectrum(Aug.positive(H.st.g)), H.x)]); return hioFinish(); }
  H.running = true; $("#hio-play").textContent = "Pause";
  $("#hio-status").innerHTML = `Each round keeps what the last estimate got right and repairs what cannot be true.`;
  H.raf = requestAnimationFrame(hioFrame);
}
$("#hio-play").onclick = () => {
  if (H.running) { H.running = false; cancelAnimationFrame(H.raf); $("#hio-play").textContent = "Continue"; } else hioRun();
};
$("#hio-new").onclick = () => { H.seed++; hioReset(true); };
onSample(() => hioReset(H.visible && H.auto && !reduced));
whenVisible($("#hio-chart"), v => { H.visible = v; if (v && !H.auto && !reduced && H.st && H.st.it === 0) { H.auto = true; hioRun(); } });

// ---- control experiment: the same retrieval on things that are not spectra of a small image
(function controls() {
  const C = DATA.controls, E = C.edges, W = 340, Hh = 190, L = 36, Rm = 8, T = 16, B = 34, pw = W - L - Rm, ph = Hh - T - B, top = 0.55;
  const lx = v => Math.log10(v), X = v => L + (lx(v) - lx(E[0])) / (lx(E[E.length - 1]) - lx(E[0])) * pw, Y = s => T + ph - s / top * ph;
  const sets = [["real spectra", "var(--s1)", "real spectra", "middle"], ["blend of two spectra", "var(--s2)", "mean of two spectra", "end"], ["ring shuffle", "var(--s3)", "shuffled in rings", "start"]];
  let h = "";
  for (const t of [0, 0.25, 0.5]) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${100 * t}%</text>`;
  for (const t of [0.001, 0.01, 0.1]) h += `<text x="${X(t)}" y="${Hh - 18}" text-anchor="middle">${t}</text>`;
  h += `<text x="${L + pw / 2}" y="${Hh - 3}" text-anchor="middle">round-trip error (log scale)</text><line class="axisl" x1="${L}" y1="${T + ph}" x2="${L + pw}" y2="${T + ph}"/>
    <line x1="${X(PH.tolerance)}" x2="${X(PH.tolerance)}" y1="${T}" y2="${T + ph}" stroke="var(--good)" stroke-dasharray="4 3"/>
    <text x="${X(PH.tolerance) + 4}" y="${T + 9}" style="fill:var(--good);font-size:10px">${PH.tolerance}</text>`;
  sets.forEach(([key, color, label, anchor]) => {
    const counts = C.sets[key].counts; let d = `M${X(E[0])},${Y(0)}`, peak = 0;
    counts.forEach((n, i) => { d += `L${X(E[i]).toFixed(1)},${Y(n / C.n).toFixed(1)}L${X(E[i + 1]).toFixed(1)},${Y(n / C.n).toFixed(1)}`; if (n > counts[peak]) peak = i; });
    const px = (X(E[peak]) + X(E[peak + 1])) / 2 + (anchor === "end" ? -8 : anchor === "start" ? 8 : 0), py = Y(counts[peak] / C.n) - (anchor === "middle" ? 6 : -8);
    h += `<path d="${d}L${X(E[E.length - 1])},${Y(0)}Z" fill="color-mix(in srgb, ${color} 28%, transparent)" stroke="${color}" stroke-width="1.5" stroke-linejoin="round"/>
      <text x="${px}" y="${py}" text-anchor="${anchor}" style="fill:var(--fg)">${label}</text>`;
  });
  h += `<rect class="hit" x="${L}" y="${T}" width="${pw}" height="${ph}" fill="transparent"/>`;
  const svg = $("#ch-controls"); svg.innerHTML = h;
  const hit = $(".hit", svg);
  hit.addEventListener("mousemove", e => {
    const b = hit.getBoundingClientRect(), i = Math.max(0, Math.min(E.length - 2, Math.floor((e.clientX - b.left) / b.width * (E.length - 1))));
    showTip(`<b>error ${E[i].toFixed(4)} to ${E[i + 1].toFixed(4)}</b><br>` + sets.map(([key, , label]) => `${label}: ${C.sets[key].counts[i]} of ${fmt(C.n)}`).join("<br>"), e);
  });
  hit.addEventListener("mouseleave", hideTip);
  const s = k => C.sets[k];
  $("#controls-note").innerHTML = `If the method could find "a digit" in any image, the idea would be worthless. So it was run on ${fmt(C.n)} real spectra and on two kinds of look-alikes.
    Real: median error ${s("real spectra").median.toFixed(4)}, all below ${PH.tolerance}. The mean of two real spectra fits ${(s("blend of two spectra").median / s("real spectra").median).toFixed(1)} times worse (median ${s("blend of two spectra").median.toFixed(4)}; ${pct(s("blend of two spectra").within, 0)} still pass the limit).
    Values shuffled within rings never fit (median ${s("ring shuffle").median.toFixed(4)}). A digit uses about ${C.ink.median.toFixed(0)} ink pixels to explain ${C.ink.independent_spectrum_values} independent spectrum values, so a good fit is not an accident.`;
})();
(function logRange() {
  const O = DATA.controls.offsets, W = 340, Hh = 190, L = 40, Rm = 10, T = 12, B = 34, pw = W - L - Rm, ph = Hh - T - B, top = 0.04;
  const X = o => L + (o + 0.6) / 1.2 * pw, Y = v => T + ph - Math.min(v, top) / top * ph;
  let h = "";
  for (const t of [0, 0.01, 0.02, 0.03, 0.04]) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${t}</text>`;
  for (const t of [-0.6, -0.3, 0, 0.3, 0.6]) h += `<text x="${X(t)}" y="${Hh - 18}" text-anchor="middle">${t ? sg(t, 1) : "best"}</text>`;
  h += `<text x="${L + pw / 2}" y="${Hh - 3}" text-anchor="middle">log range, offset from the best value</text><line class="axisl" x1="${L}" y1="${T + ph}" x2="${L + pw}" y2="${T + ph}"/>
    <path class="ln" stroke="var(--s1)" stroke-dasharray="4 4" style="stroke-width:1.5;opacity:.7" d="${path(O.map(o => [X(o.offset), Y(o.p90)]))}"/>
    <path class="ln" stroke="var(--s1)" d="${path(O.map(o => [X(o.offset), Y(o.median)]))}"/>
    <text x="${X(-0.6) + 6}" y="${Y(O[0].median) + 14}" style="fill:var(--fg)">median</text><text x="${X(-0.6) + 6}" y="${Y(O[0].p90) - 6}" style="fill:var(--fg)">90th percentile</text>`;
  O.forEach((o, i) => { h += `<g data-i="${i}"><rect x="${X(o.offset) - 14}" y="${T}" width="28" height="${ph}" fill="transparent"/><circle cx="${X(o.offset)}" cy="${Y(o.median)}" r="${o.offset ? 3.5 : 5.5}" fill="var(--s1)" stroke="var(--cardc)" stroke-width="2"/></g>`; });
  const svg = $("#ch-range"); svg.innerHTML = h;
  $$("g", svg).forEach(g => {
    const o = O[+g.dataset.i];
    g.addEventListener("mousemove", e => showTip(`<b>log range ${o.offset ? sg(o.offset, 1) + " from the best value" : "at the best value"}</b><br>median error ${o.median.toFixed(4)}<br>90th percentile ${o.p90.toFixed(4)}`, e));
    g.addEventListener("mouseleave", hideTip);
  });
  const at = v => O.find(o => Math.abs(o.offset - v) < 1e-9).median.toFixed(4);
  $("#range-note").innerHTML = `Min-max scaling threw away the true scale of the log magnitudes. That scale is one number per image, the log range M = log(1 + total ink). With a wrong M no image in the box fits:
    the median error is ${at(0)} at the best value, ${at(-0.2)} at 0.2 below and ${at(0.2)} at 0.2 above. So M is searched per image: ${PH.coarse[0]} to ${PH.coarse[1]} in steps of ${PH.coarse[2]}, then ±0.1 and ±0.05, keeping the best fit.`;
})();
$("#phase-facts").innerHTML = [
  [`${PH.restarts} random starts per image`, "the start whose magnitudes fit best is kept"],
  [`${PH.n_hio} + ${PH.n_er} rounds`, "hybrid input-output, then plain clean-up steps"],
  [`${PH.box}×${PH.box} box, nothing negative`, "the two things we know about the hidden digit"],
  ["median error 0.0026", "99th percentile 0.0102; two images of one class differ by about 0.13"],
  ["99.94% trusted", `error ≤ ${PH.tolerance}; the other 12 of 21,000 training images are never transformed`],
  ["5 minutes, once", "21,000 images on one GPU, saved to disk; labels are not used"],
].map(([b, t]) => `<div><b>${b}</b>${t}</div>`).join("");
