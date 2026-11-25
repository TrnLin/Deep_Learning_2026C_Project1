// ---------------------------------------------------------------- section 1: the loop, one epoch after another
const ZERO = { theta: 0, shear: 0, size: 0, aspect: 0, amp: 0 };
// Blend two draws (their matrices' numbers and their displacement fields), so the digit can morph between epochs.
function mix(a, b, t) {
  const p = { amp: 1 };
  for (const k of ["theta", "shear", "size", "aspect"]) p[k] = a.p[k] + (b.p[k] - a.p[k]) * t;
  const row = new Float32Array(1024), col = new Float32Array(1024), wa = (1 - t) * a.p.amp, wb = t * b.p.amp;
  for (let i = 0; i < 1024; i++) {
    row[i] = (a.f ? wa * a.f.row[i] : 0) + (b.f ? wb * b.f.row[i] : 0);
    col[i] = (a.f ? wa * a.f.col[i] : 0) + (b.f ? wb * b.f.col[i] : 0);
  }
  return { p, field: { row, col } };
}
const hero = { rng: Aug.rng(19), cur: { p: ZERO, f: null }, epoch: 0, playing: !reduced, visible: false, timer: 0, raf: 0, busy: false };
function heroShow(m) {
  const d = Aug.redraw(source(S.i), m.p, m.field), x = Aug.spectrum(d);
  paintDigit($("#h-new"), d, base(S.i).peak); paintSpec($("#h-spec"), x);
  return { d, x };
}
function heroDone(to, shown) {
  hero.cur = to; hero.busy = false;
  $("#h-epoch").textContent = `epoch ${hero.epoch}`;
  $("#h-values").textContent = describe(to.p);
  const cell = document.createElement("div");
  cell.className = "pairv"; cell.dataset.tip = `<b>epoch ${hero.epoch}</b><br>${describe(to.p).replace(/ · /g, "<br>")}`;
  cell.innerHTML = `<canvas class="paper" width="32" height="32"></canvas><canvas width="32" height="32"></canvas><span>ep ${hero.epoch}</span>`;
  const [a, b] = $$("canvas", cell);
  paintDigit(a, shown.d, base(S.i).peak); paintSpec(b, shown.x);
  const strip = $("#h-strip"); strip.appendChild(cell);
  while (strip.children.length > 12) strip.firstChild.remove();
  heroSchedule();
}
function heroStep() {
  if (hero.busy) return;
  clearTimeout(hero.timer);
  hero.busy = true; hero.epoch++;
  const from = hero.cur, to = { p: Aug.draw(hero.rng, FULL), f: Aug.makeField(hero.rng) }, t0 = performance.now();
  const end = { p: to.p, field: to.f };
  if (reduced) return heroDone(to, heroShow(end));
  const frame = now => {
    const t = Math.max(0, Math.min(1, (now - t0) / 480)); // a frame can start before t0
    if (t < 1) { heroShow(mix(from, to, ease(t))); hero.raf = requestAnimationFrame(frame); } else heroDone(to, heroShow(end));
  };
  hero.raf = requestAnimationFrame(frame);
}
function heroSchedule() {
  clearTimeout(hero.timer);
  if (hero.playing && hero.visible) hero.timer = setTimeout(heroStep, 1300);
}
function heroReset() {
  cancelAnimationFrame(hero.raf); clearTimeout(hero.timer);
  hero.busy = false; hero.epoch = 0; hero.cur = { p: ZERO, f: null };
  $("#h-strip").innerHTML = "";
  paintSpec($("#h-given"), given(S.i)); paintDigit($("#h-digit"), source(S.i));
  $("#h-label").textContent = `class ${CL[DATA.samples[S.i].y]}`;
  heroStep();
}
$("#h-next").onclick = heroStep;
$("#h-play").onclick = () => {
  hero.playing = !hero.playing;
  $("#h-play").textContent = hero.playing ? "Pause" : "Play"; $("#h-play").setAttribute("aria-pressed", hero.playing);
  heroSchedule();
};
if (reduced) { $("#h-play").textContent = "Play"; $("#h-play").setAttribute("aria-pressed", "false"); }
$("#h-strip").addEventListener("mousemove", e => { const c = e.target.closest(".pairv"); if (c) showTip(c.dataset.tip, e); else hideTip(); });
$("#h-strip").addEventListener("mouseleave", hideTip);
whenVisible($("#h-strip"), v => { hero.visible = v; heroSchedule(); });
onSample(heroReset);

// ---------------------------------------------------------------- section 2: what a change of the digit does to the spectrum
const CTL = [
  { k: "turn", label: "Turn", min: -40, max: 40, step: 1, band: [-FULL.src_rotate, FULL.src_rotate], show: v => sg(v) + "°", group: "turn" },
  { k: "slant", label: "Slant", min: -0.6, max: 0.6, step: 0.02, band: [-FULL.src_shear, FULL.src_shear], show: v => sg(v, 2), group: "slant" },
  { k: "size", label: "Size", min: -25, max: 25, step: 1, band: [100 / (1 + FULL.src_scale) - 100, 100 * FULL.src_scale], show: v => sg(v) + "%", group: "size" },
  { k: "stretch", label: "Stretch", min: -25, max: 25, step: 1, band: [100 / (1 + FULL.src_aspect) - 100, 100 * FULL.src_aspect], show: v => sg(v) + "%", group: "stretch" },
  { k: "bend", label: "Bend", min: 0, max: 3, step: 0.1, band: [0, FULL.src_elastic], show: v => v.toFixed(1) + " px", group: "bend" },
  { k: "dx", label: "Move →", min: -4, max: 4, step: 1, band: null, show: v => sg(v) + " px", group: "move" },
  { k: "dy", label: "Move ↓", min: -4, max: 4, step: 1, band: null, show: v => sg(v) + " px", group: "move" },
];
const RULES = {
  none: `<b>Pick a change.</b>Move a slider or press a "Show me" button. The third picture shows what changed in the spectrum: red is brighter, blue is darker.`,
  move: `<b>Moving the digit changes nothing.</b>Where the digit sits is stored in the phase, and the dataset keeps only the magnitude. So shifting is useless as augmentation here. Shifting the spectrum image instead would move the bright centre away from pixel (16, 16), which never happens in real data.`,
  turn: `<b>The spectrum turns with the digit, by the same angle.</b>This is why our earlier method, rotating the spectrum image by up to 10°, already helped (+0.88 points). It is the only change with a simple twin on the spectrum side.`,
  size: `<b>Sizes invert.</b>A larger digit has a smaller, tighter spectrum; a smaller digit a wider one. Zooming the 32×32 spectrum image cannot copy this without blurring it or losing its edges.`,
  stretch: `<b>Same rule, in one direction.</b>A wider digit gives a spectrum that is narrower from left to right, and the other way round.`,
  slant: `<b>The spectrum slants too, the other way and along the other axis.</b>Lean the strokes sideways and the stripes of the spectrum tilt up or down.`,
  bend: `<b>Everything changes a little, with no simple rule.</b>A bend moves each part of a stroke differently, so no operation on the spectrum image can copy it. Only the digit route can make this change. It gave the last gain: 87.13% → 87.47% (seed 19).`,
  random: `<b>A random draw, exactly as in training.</b>All five numbers at once, each inside its shaded range. The change of the spectrum is real but small, and the digit is still clearly the same digit.`,
};
const PG = { v: {}, field: Aug.makeField(Aug.rng(7)), rng: Aug.rng(11), last: "none", raf: 0, anim: 0 };
CTL.forEach(c => { PG.v[c.k] = 0; });
$("#pg-sliders").innerHTML = CTL.map(c => {
  const f = v => (v - c.min) / (c.max - c.min);
  const band = c.band ? `<span class="band" style="left:calc(8px + (100% - 16px) * ${f(c.band[0]).toFixed(4)});width:calc((100% - 16px) * ${(f(c.band[1]) - f(c.band[0])).toFixed(4)})"></span>` : "";
  return `<label for="pg-${c.k}">${c.label}</label><div class="rng">${band}<input type="range" id="pg-${c.k}" data-k="${c.k}" min="${c.min}" max="${c.max}" step="${c.step}" value="0"></div><span class="val mono" id="pgv-${c.k}"></span>`;
}).join("");
function pgRender() {
  PG.raf = 0;
  const v = PG.v, p = { theta: v.turn * RAD, shear: v.slant, size: Math.log(1 + v.size / 100), aspect: Math.log(1 + v.stretch / 100), amp: v.bend, dx: v.dx, dy: v.dy };
  const b = base(S.i), d = Aug.redraw(source(S.i), p, PG.field), x = Aug.spectrum(d), diff = new Float32Array(1024);
  for (let i = 0; i < 1024; i++) diff[i] = x[i] - b.x[i];
  paintDigit($("#pg-digit"), d, b.peak); paintSpec($("#pg-spec"), x);
  paint($("#pg-diff"), diff, t => DIV(2 * t - 1), -0.25, 0.25);
  $("#pg-rms").textContent = Aug.rms(x, b.x).toFixed(3);
  const out = predict(NET.source, x), y = DATA.samples[S.i].y;
  $("#pg-model").innerHTML = `final model: <b>${CL[out.k]}</b> (digit ${DG[CL[out.k]]}), ${pct(out.p[out.k], 0)}<span class="pill ${out.k === y ? "ok" : "no"}">${out.k === y ? "right" : "wrong"}</span>`;
  CTL.forEach(c => {
    const el = $("#pgv-" + c.k), val = v[c.k];
    el.textContent = c.show(val); el.classList.toggle("out", !!c.band && (val < c.band[0] - 1e-9 || val > c.band[1] + 1e-9));
    $("#pg-" + c.k).value = val;
  });
  $("#pg-rule").innerHTML = RULES[PG.last];
  $$("#pg-guide button").forEach(bt => bt.setAttribute("aria-pressed", bt.dataset.v === PG.last || (bt.dataset.v === "size" && PG.last === "stretch")));
}
const pgDraw = () => { if (!PG.raf) PG.raf = requestAnimationFrame(pgRender); };
const pgStop = () => { cancelAnimationFrame(PG.anim); PG.anim = 0; };
$("#pg-sliders").addEventListener("input", e => {
  const c = CTL.find(x => x.k === e.target.dataset.k); if (!c) return;
  pgStop(); PG.v[c.k] = +e.target.value; PG.last = c.group; pgDraw();
});
const GUIDE = { move: ["dx", [0, 4, -4, 3]], turn: ["turn", [0, 30, -30, 20]], size: ["size", [0, 22, -22, 15]], slant: ["slant", [0, 0.5, -0.5, 0.3]], bend: ["bend", [0, 3, 0.4, 2]] };
$("#pg-guide").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  const [k, stops] = GUIDE[b.dataset.v], c = CTL.find(x => x.k === k), t0 = performance.now(), each = 650;
  pgStop(); CTL.forEach(x => { PG.v[x.k] = 0; }); PG.last = c.group;
  const snap = v => Math.round(v / c.step) * c.step;
  if (reduced) { PG.v[k] = stops[stops.length - 1]; return pgDraw(); }
  const frame = now => {
    const s = Math.max(0, (now - t0) / each), i = Math.min(stops.length - 2, Math.floor(s)), t = Math.min(1, s - i);
    PG.v[k] = snap(stops[i] + (stops[i + 1] - stops[i]) * ease(t));
    pgRender();
    PG.anim = s < stops.length - 1 ? requestAnimationFrame(frame) : 0;
  };
  PG.anim = requestAnimationFrame(frame);
});
$("#pg-random").onclick = () => {
  pgStop();
  const p = Aug.draw(PG.rng, FULL);
  PG.field = Aug.makeField(PG.rng);
  Object.assign(PG.v, { turn: Math.round(p.theta / RAD), slant: Math.round(p.shear * 50) / 50, size: Math.round(100 * (Math.exp(p.size) - 1)),
    stretch: Math.round(100 * (Math.exp(p.aspect) - 1)), bend: Math.round(p.amp * 10) / 10, dx: 0, dy: 0 });
  PG.last = "random"; pgDraw();
};
$("#pg-field").onclick = () => { pgStop(); PG.field = Aug.makeField(PG.rng); if (!PG.v.bend) PG.v.bend = 1.5; PG.last = "bend"; pgDraw(); };
$("#pg-reset").onclick = () => { pgStop(); CTL.forEach(c => { PG.v[c.k] = 0; }); PG.last = "none"; pgDraw(); };
onSample(pgDraw);
