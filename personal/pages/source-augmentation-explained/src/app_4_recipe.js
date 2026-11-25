// ---------------------------------------------------------------- section 4: the five changes
const lim = { theta: FULL.src_rotate * RAD, shear: FULL.src_shear, size: Math.log1p(FULL.src_scale), aspect: Math.log1p(FULL.src_aspect), amp: FULL.src_elastic };
const KNOBS = [
  { key: "theta", code: `rotate ${FULL.src_rotate}`, name: "Turn", show: v => `${sg(v / RAD, 1)}°`,
    text: `An angle between −${FULL.src_rotate}° and +${FULL.src_rotate}°, every value equally likely. Paper and hand are never perfectly straight.` },
  { key: "shear", code: `shear ${FULL.src_shear}`, name: "Slant", show: v => `u = ${sg(v, 2)}`,
    text: `Each row moves sideways by u × its height, u between −${FULL.src_shear} and +${FULL.src_shear} (about ±${(Math.atan(FULL.src_shear) / RAD).toFixed(0)}°). Handwriting leans.` },
  { key: "size", code: `scale ${FULL.src_scale}`, name: "Size", show: v => `×${Math.exp(v).toFixed(3)}`,
    text: `A factor between 1/${1 + FULL.src_scale} and ${1 + FULL.src_scale}: up to ${100 * FULL.src_scale}% larger or smaller. People write big or small.` },
  { key: "aspect", code: `aspect ${FULL.src_aspect}`, name: "Stretch", show: v => `width/height ×${Math.exp(v).toFixed(3)}`,
    text: `Width against height, a factor between 1/${1 + FULL.src_aspect} and ${1 + FULL.src_aspect}. Narrow or wide digits.` },
  { key: "amp", code: `elastic ${FULL.src_elastic}`, name: "Bend", show: v => `${v.toFixed(2)} px`,
    text: `Every pixel is pushed a little by a smooth random pattern (blurred noise, σ = ${Aug.SIGMA} px). Its average size is between 0 and ${FULL.src_elastic} px. Wobbly strokes.` },
];
$("#knobs").innerHTML = KNOBS.map((k, i) => `<div class="knob"><canvas class="paper" id="kn-${i}" width="32" height="32"></canvas><code>${k.code}</code><span class="nm">${k.name}</span><span class="vv" id="knv-${i}"></span><p>${k.text}</p></div>`).join("");
const KN = { visible: false, raf: 0, t0: performance.now(), last: 0, field: Aug.makeField(Aug.rng(3)), rng: Aug.rng(5), cycle: 0 };
function knobsDraw(phase) {
  const s = Math.sin(2 * Math.PI * phase), cyc = Math.floor(phase);
  if (cyc !== KN.cycle) { KN.cycle = cyc; KN.field = Aug.makeField(KN.rng); } // a new bend pattern each time the bend is back at zero
  KNOBS.forEach((k, i) => {
    const p = { ...ZERO };
    p[k.key] = k.key === "amp" ? lim.amp * (1 - Math.cos(2 * Math.PI * phase)) / 2 : lim[k.key] * s;
    paintDigit($("#kn-" + i), Aug.redraw(source(S.i), p, KN.field), base(S.i).peak);
    $("#knv-" + i).textContent = k.show(p[k.key]);
  });
}
function knobsLoop(now) {
  if (!KN.visible) { KN.raf = 0; return; }
  if (now - KN.last > 45) { KN.last = now; knobsDraw((now - KN.t0) / 3200); }
  KN.raf = requestAnimationFrame(knobsLoop);
}
whenVisible($("#knobs"), v => { KN.visible = v; if (v && !KN.raf && !reduced) KN.raf = requestAnimationFrame(knobsLoop); });
onSample(() => { if (reduced || !KN.visible) knobsDraw(0.25); });

// ---- one digit, twelve epochs
const VG = { k: 1, rng: Aug.rng(23), job: 0 };
function variants() {
  const job = ++VG.job, y = DATA.samples[S.i].y, cells = [];
  $("#vgrid").innerHTML = Array.from({ length: 12 }, (_, n) => `<div class="vcell" data-n="${n}"><div class="two"><canvas class="paper" width="32" height="32"></canvas><canvas width="32" height="32"></canvas></div><span class="ans">epoch ${n + 1}</span></div>`).join("");
  $$("#vgrid .vcell").forEach(cell => {
    const p = Aug.draw(VG.rng, FULL, VG.k), d = Aug.redraw(source(S.i), p, Aug.makeField(VG.rng)), x = Aug.spectrum(d), [a, b] = $$("canvas", cell);
    paintDigit(a, d, base(S.i).peak); paintSpec(b, x);
    cells.push({ cell, p, x });
  });
  let n = 0, right = 0;
  $("#vg-note").textContent = "Asking the final model about each one…";
  (function ask() { // a few per tick, so the page stays responsive
    if (job !== VG.job) return;
    for (let stop = Math.min(cells.length, n + 3); n < stop; n++) {
      const c = cells[n], out = predict(NET.source, c.x), ok = out.k === y; right += ok;
      c.out = out; $(".ans", c.cell).className = "ans" + (ok ? "" : " no");
      $(".ans", c.cell).innerHTML = `reads <b>${DG[CL[out.k]]}</b> · ${pct(out.p[out.k], 0)}`;
    }
    if (n < cells.length) return setTimeout(ask, 0);
    $("#vg-note").innerHTML = `Left: the digit. Right: the spectrum the network receives. Under each pair: what the final model reads and how sure it is. Here it gets <b>${right} of 12</b> right at strength ×${VG.k}.`
      + (VG.k > 1 ? " Beyond ×1 the model meets changes larger than anything it trained on." : VG.k === 1 ? " Training makes a new set like this for every digit in every epoch." : "");
  })();
  $("#vgrid").onmousemove = e => {
    const el = e.target.closest(".vcell"); if (!el) return hideTip();
    const c = cells[+el.dataset.n];
    showTip(`<b>epoch ${+el.dataset.n + 1}</b><br>${describe(c.p).replace(/ · /g, "<br>")}${c.out ? `<br><span class="n">final model: ${cls(c.out.k)}, ${pct(c.out.p[c.out.k])}</span>` : ""}`, e);
  };
  $("#vgrid").onmouseleave = hideTip;
}
seg($("#vg-k"), v => { VG.k = +v; variants(); });
$("#vg-again").onclick = variants;
onSample(variants);

// ---- drawing the digit again: plain interpolation against fine grid + new ink
const RD = { mode: "ink", p: { theta: 10 * RAD, shear: 0.12, size: 0, aspect: 0, amp: 0 }, avg: null, started: false };
function redrawDemo() {
  const d = Aug.redraw(source(S.i), RD.p, null, { plain: RD.mode === "plain" });
  paintDigit($("#rd-digit"), d, base(S.i).peak); paintSpec($("#rd-spec"), Aug.spectrum(d));
  const el = $("#rd-ratio"), a = RD.avg;
  el.textContent = a ? "×" + a[RD.mode].toFixed(2) : "…";
  el.style.color = a && Math.abs(a[RD.mode] - 1) > 0.08 ? "var(--k-relu)" : "";
  $("#rd-note").innerHTML = (a ? `Measured just now on the 36 digits in this page, ${RD.draws} random training draws each (turn, slant, size, stretch): plain interpolation ×${a.plain.toFixed(2)}, fine grid + new ink ×${a.ink.toFixed(2)}. ` : "Measuring on the 36 digits in this page… ")
    + `The project measured ×0.82 for plain interpolation over 2,048 training images, and within 1.5% of real images in every ring for our method.
    A network trained on blurred digits would learn a cue ("dark outer ring") that no test image has.`;
}
RD.draws = 4;
function redrawAverage() { // outer brightness of redrawn digits against the given images, in small chunks
  if (RD.started) return; RD.started = true;
  const rng = Aug.rng(5), cfg = { ...FULL, src_elastic: 0 }, sum = { given: 0, plain: 0, ink: 0 };
  let i = 0;
  (function chunk() {
    for (let stop = Math.min(DATA.samples.length, i + 3); i < stop; i++) {
      sum.given += Aug.outer(given(i));
      for (let d = 0; d < RD.draws; d++) {
        const p = Aug.draw(rng, cfg);
        sum.plain += Aug.outer(Aug.spectrum(Aug.redraw(source(i), p, null, { plain: true }))) / RD.draws;
        sum.ink += Aug.outer(Aug.spectrum(Aug.redraw(source(i), p, null))) / RD.draws;
      }
    }
    if (i < DATA.samples.length) return setTimeout(chunk, 0);
    RD.avg = { plain: sum.plain / sum.given, ink: sum.ink / sum.given }; redrawDemo();
  })();
}
seg($("#rd-mode"), v => { RD.mode = v; redrawDemo(); });
onSample(redrawDemo);
whenVisible($("#rd-digit"), v => { if (v) redrawAverage(); });

// ---------------------------------------------------------------- section 5: where it sits in training
const STEPS = Math.ceil(R.n_train / R.batch_size);
$("#t-ntrain").textContent = fmt(R.n_train); $("#ep-n").textContent = fmt(R.n_train); $("#ep-steps").textContent = STEPS;
$("#t-seen").textContent = (R.n_train * R.epochs / 1e6).toFixed(2) + " M";
const EP = { e: 1, playing: !reduced, visible: false, timer: 0 };
function epochShow() {
  $("#ep-count").textContent = EP.e; $("#ep-bar").style.width = EP.e / R.epochs * 100 + "%";
  $("#ep-text").textContent = `${fmt(EP.e * R.n_train)} different images made so far · ${fmt(EP.e * STEPS)} weight updates`;
}
function epochTick() {
  clearTimeout(EP.timer);
  if (!EP.playing || !EP.visible) return;
  EP.e = EP.e >= R.epochs ? 1 : EP.e + 1; epochShow();
  EP.timer = setTimeout(epochTick, EP.e === R.epochs ? 2200 : 170);
}
$("#ep-play").onclick = () => { EP.playing = !EP.playing; $("#ep-play").textContent = EP.playing ? "Pause" : "Play"; $("#ep-play").setAttribute("aria-pressed", EP.playing); epochTick(); };
if (reduced) { EP.e = R.epochs; $("#ep-play").textContent = "Play"; $("#ep-play").setAttribute("aria-pressed", "false"); }
whenVisible($("#ep-bar"), v => { EP.visible = v; epochTick(); });
epochShow();
$("#train-facts").innerHTML = [
  ["The label never changes", "a turned, slanted, bent 3 is still a 3"],
  [`${fmt(R.n_train)} new images per epoch`, "each digit gets its own five random numbers; no image is ever repeated"],
  ["Repeatable", "the random numbers come from the seed (19), the epoch and the chunk number"],
  ["Validation and test untouched", "they are scored on the given spectra, as stored"],
  ["Same model file", `${fmt(R.params_trainable)} parameters and the same prediction time, with or without it`],
  [`${DATA.seconds.source.toFixed(0)} s to train`, `for 100 epochs; ${DATA.seconds.none.toFixed(0)} s without augmentation`],
].map(([b, t]) => `<div><b>${b}</b>${t}</div>`).join("");

// ---- training curves: no augmentation against source-domain augmentation
const TC = { metric: "accuracy" };
function trainChart() {
  const acc = TC.metric === "accuracy", HN = DATA.history.none, HS = DATA.history.source;
  const series = [
    { name: "no augmentation, training", color: REG.none.color, dash: true, v: HN[acc ? "accuracy" : "loss"] },
    { name: "no augmentation, validation", color: REG.none.color, v: HN[acc ? "val_accuracy" : "val_loss"] },
    { name: "source-domain, training", color: REG.source.color, dash: true, v: HS[acc ? "accuracy" : "loss"] },
    { name: "source-domain, validation", color: REG.source.color, v: HS[acc ? "val_accuracy" : "val_loss"] },
  ];
  const W = 700, Hh = 260, L = 44, Rm = 150, T = 10, B = 24, pw = W - L - Rm, ph = Hh - T - B, n = HN.accuracy.length;
  const [y0, y1] = acc ? [0.8, 1] : [0.2, 1], ticks = acc ? [0.8, 0.85, 0.9, 0.95, 1] : [0.2, 0.4, 0.6, 0.8, 1], show = v => (acc ? pct(v) : v.toFixed(3));
  const X = e => L + e / (n - 1) * pw, Y = v => T + ph - (Math.max(y0, Math.min(y1, v)) - y0) / (y1 - y0) * ph;
  let h = `<defs><clipPath id="tc-clip"><rect x="${L}" y="${T}" width="${pw}" height="${ph}"/></clipPath></defs>`;
  for (const t of ticks) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${acc ? 100 * t + "%" : t.toFixed(1)}</text>`;
  for (const e of [1, 25, 50, 75, 100]) h += `<text x="${X(e - 1)}" y="${Hh - 6}" text-anchor="middle">${e === 1 ? "epoch 1" : e}</text>`;
  h += `<line class="axisl" x1="${L}" y1="${T + ph}" x2="${L + pw}" y2="${T + ph}"/><g clip-path="url(#tc-clip)">`;
  for (const s of series) h += `<path class="ln" stroke="${s.color}" ${s.dash ? 'stroke-dasharray="5 4" style="stroke-width:1.6"' : ""} d="${path(s.v.map((v, e) => [X(e), T + ph - (v - y0) / (y1 - y0) * ph]))}"/>`;
  h += "</g>";
  for (const s of series) h += `<text class="dl" x="${L + pw + 8}" y="${Y(s.v[n - 1]) + 4}"><tspan style="font-weight:600">${show(s.v[n - 1])}</tspan> ${s.name.replace("no augmentation", "none").replace("source-domain", "source")}</text>`;
  h += `<g class="cross" style="display:none"><line class="axisl" y1="${T}" y2="${T + ph}"/>${series.map(s => `<circle r="4" fill="${s.color}" stroke="var(--cardc)" stroke-width="2"/>`).join("")}</g>
    <rect class="hit" x="${L}" y="${T}" width="${pw}" height="${ph}" fill="transparent"/>`;
  const svg = $("#ch-train"); svg.innerHTML = h;
  const cross = $(".cross", svg), hit = $(".hit", svg);
  hit.onmousemove = ev => {
    const b = hit.getBoundingClientRect(), e = Math.max(0, Math.min(n - 1, Math.round((ev.clientX - b.left) / b.width * (n - 1))));
    cross.style.display = ""; $("line", cross).setAttribute("x1", X(e)); $("line", cross).setAttribute("x2", X(e));
    $$("circle", cross).forEach((c, i) => { c.setAttribute("cx", X(e)); c.setAttribute("cy", Y(series[i].v[e])); });
    showTip(`<b>Epoch ${e + 1}</b><br>` + series.map(s => `<span class="n">${s.name}</span> ${show(s.v[e])}`).join("<br>"), ev);
  };
  hit.onmouseleave = () => { cross.style.display = "none"; hideTip(); };
}
seg($("#tc-metric"), v => { TC.metric = v; trainChart(); });
trainChart();
$("#tc-key").innerHTML = keyHTML([[REG.none.color, "no augmentation"], [REG.source.color, "source-domain augmentation"], ["var(--fg2)", "dashed = training images, solid = validation images", true]]);
(function trainNote() {
  const HN = DATA.history.none, HS = DATA.history.source, last = HN.accuracy.length - 1, full = HN.accuracy.findIndex(v => v >= 0.999) + 1;
  $("#tc-note").innerHTML = `<b>How to read it.</b> Without augmentation the network is right on ${pct(HN.accuracy[full - 1])} of its training images from epoch ${full} on: it has learned those exact pictures by heart, and validation ends at ${pct(HN.val_accuracy[last], 2)}.
    With source-domain augmentation it never meets the same picture twice, so learning by heart is not possible. Training accuracy ends at ${pct(HS.accuracy[last])}, validation at ${pct(HS.val_accuracy[last], 2)}, and the validation loss is lower (${HS.val_loss[last].toFixed(3)} against ${HN.val_loss[last].toFixed(3)}).
    The two dashed lines are not measured on the same images (one on fixed pictures, one on freshly changed ones), so compare the solid lines. Both validation sets still contain the junk images, which no model can get right. In the accuracy view the first epochs fall below 80% and are cut off.`;
})();
