// ================================================================ 7 · results
const COL_B2 = "var(--st3)", COL_CNN = "var(--k-plain)";
const meanOf = a => a.reduce((s, v) => s + v, 0) / a.length;
(function seeds() {
  const svg = $("#seeds"), W = 700, H = 170, L = 112, Rr = 130, T = 14, B = 26;
  function draw(mode) {
    svg.innerHTML = "";
    const b2 = R.b2_seeds.map(r => mode === "all" ? r.acc_all : r.acc_nonjunk), cnn = mode === "all" ? R.cnn_seeds.acc_all : R.cnn_seeds.acc_nonjunk;
    const all = [...b2, ...cnn], lo = Math.floor(Math.min(...all) * 200 - 1) / 200, hi = Math.ceil(Math.max(...all) * 200 + 1) / 200;
    const X = v => L + (W - L - Rr) * (v - lo) / (hi - lo);
    const grid = svgEl("g", { class: "grid" }, svg);
    for (let v = lo; v <= hi + 1e-9; v += 0.0025) { svgEl("line", { x1: X(v), x2: X(v), y1: T, y2: H - B }, grid); svgText(svg, X(v), H - 8, pct(v, 2), { "text-anchor": "middle", class: "lbl2" }); }
    const rows = [["B2", b2, COL_B2], ["submitted CNN", cnn, COL_CNN]];
    rows.forEach(([n, v, c], j) => {
      const y = T + 30 + j * 58;
      svgText(svg, L - 8, y + 4, n, { "text-anchor": "end", class: "lbl" });
      const m = meanOf(v);
      svgEl("line", { x1: X(m), x2: X(m), y1: y - 16, y2: y + 16, stroke: c, "stroke-width": 3 }, svg);
      v.forEach((a, i) => {
        const dot = svgEl("circle", { cx: X(a), cy: y + (i - 1) * 7, r: 6, fill: c, stroke: "var(--cardc)", "stroke-width": 1.5 }, svg);
        tipOn(dot, `<b>${n}</b>, seed ${R.cnn_seeds.seeds[i]}: ${pct(a, 2)}`);
      });
      svgText(svg, W - Rr + 10, y + 4, `mean ${pct(m, 2)}`, { class: "lbl", style: `fill:${c}` });
    });
    const d = mode === "all" ? R.delta_all : R.delta_nj;
    $("#seeds-note").innerHTML = `B2 is ahead at every seed. Mean difference <b>+${d.mean_pp.toFixed(2)} points</b> (95% interval ${d.lo_pp.toFixed(2)} to ${d.hi_pp.toFixed(2)}, which excludes 0).
      The CNN's seed-19 run is the submitted model. Three seeds is a small sample, so treat the interval as a rough guide.`;
  }
  seg($("#seed-seg"), draw); draw("all");
})();

(function h2h() {
  const a = DATA.agreement;
  const cell = (n, bg, l) => `<div class="c" style="background:color-mix(in srgb, ${bg} 22%, transparent)"><b>${fmt(n)}</b>${l}</div>`;
  $("#h2h").innerHTML = `<div class="h2h"><div></div><div class="hd">B2 right</div><div class="hd">B2 wrong</div>
    <div class="rh">CNN right</div>${cell(a.both_right, "var(--good)", "both right")}${cell(a.cnn_only, "var(--bad)", "only the CNN")}
    <div class="rh">CNN wrong</div>${cell(a.b2_only, COL_B2, "only B2")}${cell(a.both_wrong, "var(--k-plain)", "both wrong")}</div>
    <p class="small mut" style="margin-top:8px">Out of ${fmt(DATA.n_val)}: B2 fixes ${a.b2_only} of the CNN's mistakes and makes ${a.cnn_only} new ones, for a net gain of <b>+${a.b2_only - a.cnn_only}</b>
    (${fmt(DATA.b2_correct)} against ${fmt(DATA.cnn_correct)} correct). The ${fmt(DATA.n_val - DATA.n_clean)} junk images have random labels, so any model is right on them only by chance (about 1 in 9).</p>`;
})();

(function perClass() {
  const svg = $("#perclass"), W = 330, H = 220, L = 74, Rr = 40, T = 14, rowH = 21;
  const lo = 0.88, hi = 1, X = v => L + (W - L - Rr) * (Math.max(v, lo) - lo) / (hi - lo);
  const grid = svgEl("g", { class: "grid" }, svg);
  [0.9, 0.95, 1].forEach(v => { svgEl("line", { x1: X(v), x2: X(v), y1: T, y2: T + 9 * rowH }, grid); svgText(svg, X(v), T + 9 * rowH + 12, pct(v, 0), { "text-anchor": "middle", class: "lbl2" }); });
  DATA.per_class.forEach((c, k) => {
    const y = T + k * rowH;
    svgText(svg, L - 6, y + 14, `${CL[k]} · ${DG[CL[k]]}`, { "text-anchor": "end", class: "lbl" });
    const r1 = svgEl("rect", { x: L, y: y + 3, width: X(c.b2) - L, height: 7, fill: COL_B2, rx: 2 }, svg);
    const r2 = svgEl("rect", { x: L, y: y + 11, width: X(c.cnn) - L, height: 7, fill: COL_CNN, rx: 2 }, svg);
    const d = (c.b2 - c.cnn) * 100;
    svgText(svg, W - Rr + 4, y + 14, (d >= 0 ? "+" : "") + d.toFixed(1), { class: "lbl2", style: d > 0.5 ? `fill:${COL_B2}` : "" });
    [r1, r2].forEach(r => tipOn(r, `<b>${clsName(k)}</b> (${c.n} non-junk images)<br>B2 ${pct(c.b2)} · CNN ${pct(c.cnn)}`));
  });
  svgText(svg, W - Rr + 4, 9, "B2 − CNN", { class: "lbl2" });
})();

(function bucketsChart() {
  const svg = $("#buckets"), W = 700, H = 220, L = 50, Rr = 12, T = 14, B = 40;
  const bs = DATA.buckets.filter(b => b.n > 0), lo = 0.8, hi = 1;
  const gw = (W - L - Rr) / bs.length, Y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const grid = svgEl("g", { class: "grid" }, svg);
  [0.8, 0.85, 0.9, 0.95, 1].forEach(v => { svgEl("line", { x1: L, x2: W - Rr, y1: Y(v), y2: Y(v) }, grid); svgText(svg, L - 6, Y(v) + 4, pct(v, 0), { "text-anchor": "end", class: "lbl2" }); });
  bs.forEach((b, i) => {
    const x = L + i * gw + gw * 0.2, bw = gw * 0.28;
    [[b.b2, COL_B2, "B2"], [b.cnn, COL_CNN, "CNN"]].forEach(([v, c, n], j) => {
      const r = svgEl("rect", { x: x + j * (bw + 3), y: Y(v), width: bw, height: Y(lo) - Y(v), fill: c, rx: 2 }, svg);
      tipOn(r, `<b>${n}</b>, fit score ${b.lo}–${b.hi}: ${pct(v)} of ${b.n} images`);
      svgText(svg, x + j * (bw + 3) + bw / 2, Y(v) - 4, pct(v, 1), { "text-anchor": "middle", class: "lbl2" });
    });
    svgText(svg, L + i * gw + gw / 2, H - 22, `${b.lo}–${b.hi >= 1 ? "…" : b.hi}`, { "text-anchor": "middle", class: "lbl" });
    svgText(svg, L + i * gw + gw / 2, H - 8, `${fmt(b.n)} images`, { "text-anchor": "middle", class: "lbl2" });
  });
  const last = bs[bs.length - 1];
  $("#buckets-note").innerHTML = `<span style="color:${COL_B2}">■</span> B2 &nbsp; <span style="color:${COL_CNN}">■</span> submitted CNN.
    When the rebuild fits well (most images), B2 is clearly better. In the worst group (fit score ${last.lo}–${last.hi}, ${last.n} images) B2 falls to <b>${pct(last.b2)}</b>, while the CNN stays at <b>${pct(last.cnn)}</b>:
    a bad rebuild misleads the picture eye, and the gates do not shift enough weight to the spectrum eye.`;
})();

(function shift() {
  const rows = R.shift, svg = $("#shift"), rowH = 17, T = 18, L = 150, Rr = 70, W = 700, H = T + rows.length * rowH + 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const lo = 0.6, hi = 1, X = v => L + (W - L - Rr) * (v - lo) / (hi - lo);
  const grid = svgEl("g", { class: "grid" }, svg);
  [0.6, 0.7, 0.8, 0.9, 1].forEach(v => { svgEl("line", { x1: X(v), x2: X(v), y1: T - 6, y2: T + rows.length * rowH }, grid); svgText(svg, X(v), T + rows.length * rowH + 14, pct(v, 0), { "text-anchor": "middle", class: "lbl2" }); });
  svgText(svg, X(0.6), 10, "", {});
  rows.forEach((r, i) => {
    const y = T + i * rowH + 6, better = r.b2 >= r.cnn;
    svgText(svg, L - 8, y + 4, r.name, { "text-anchor": "end", class: "lbl" });
    svgEl("line", { x1: X(r.cnn), x2: X(r.b2), y1: y, y2: y, stroke: better ? COL_B2 : "var(--bad)", "stroke-width": 3, opacity: 0.6 }, svg);
    const c1 = svgEl("circle", { cx: X(r.cnn), cy: y, r: 5, fill: COL_CNN }, svg);
    const c0 = r.b2_orig != null ? svgEl("circle", { cx: X(r.b2_orig), cy: y, r: 4, fill: "none", stroke: COL_B2, "stroke-width": 1.5, "stroke-dasharray": "2 1.5" }, svg) : null;
    const c2 = svgEl("circle", { cx: X(r.b2), cy: y, r: 5, fill: COL_B2 }, svg);
    [c0, c1, c2].filter(Boolean).forEach(c => tipOn(c, `<b>${r.name}</b><br>B2 ${pct(r.b2)} · CNN ${pct(r.cnn)}${r.b2_orig != null ? `<br><span class="n">B2 before the fine-tune ${pct(r.b2_orig)}</span>` : ""}`));
    const d = (r.b2 - r.cnn) * 100;
    svgText(svg, W - Rr + 8, y + 4, (d >= 0 ? "+" : "") + d.toFixed(1), { class: "lbl2", style: d < 0 ? "fill:var(--bad)" : `fill:${COL_B2}` });
  });
  $("#sh-n").textContent = fmt(R.shift_n);
  const g3 = rows.find(r => r.name === "geometry x3"), n05 = rows.find(r => r.name === "noise sigma 0.05");
  const ahead = rows.filter(r => r.b2 >= r.cnn).length, up = rows.filter(r => r.b2_orig != null && r.b2 > r.b2_orig).length;
  $("#shift-note").innerHTML = `<span style="color:${COL_B2}">●</span> B2 &nbsp; <span style="color:${COL_B2}">◌</span> B2 before the fine-tune &nbsp; <span style="color:${COL_CNN}">●</span> submitted CNN; the number on the right is B2 minus CNN in points.
    The fine-tune raised B2 on ${up} of ${rows.length} conditions. B2 is now ahead of the CNN on ${ahead} of ${rows.length}, including the strongest handwriting change (geometry ×3: ${pct(g3.b2)} against ${pct(g3.cnn)}).
    <b>Noise</b> is still its weak spot: σ = 0.05 gives <b>${pct(n05.b2)}</b> (before the fine-tune ${pct(n05.b2_orig)}) against ${pct(n05.cnn)}, because noise corrupts the measured magnitudes that the Fixer relies on.
    (B2 was not trained with noise.)`;
})();

(function cost() {
  const b = TIM[0], c = TIM[1];
  const cpuB2 = R.cpu_ms_b2.length ? `${(Math.min(...R.cpu_ms_b2) / 1000).toFixed(0)}–${(Math.max(...R.cpu_ms_b2) / 1000).toFixed(0)} s` : "–";
  const m = DATA.mode_check, mk = Object.keys(m);
  const rows = [
    ["trainable weights", fmt(P.total), "157,609"],
    ["GPU, 4,500 images, warm", warm(b).toFixed(2) + " s", warm(c).toFixed(3) + " s"],
    ["GPU, first call (builds the graph)", b.calls_s[0].toFixed(1) + " s", c.calls_s[0].toFixed(1) + " s"],
    ["GPU, one image, warm", (b.one_image_s * 1000).toFixed(0) + " ms", (c.one_image_s * 1000).toFixed(0) + " ms"],
    ["CPU, 4,500 images", cpuB2 + " <span class='mut'>(research log, same architecture)</span>", "≈ 0.6 s"],
    ["training on one GPU", `${Math.round(Math.min(...R.b2_seeds.map(r => r.train_seconds)) / 60)}–${Math.round(Math.max(...R.b2_seeds.map(r => r.train_seconds)) / 60)} min + phase retrieval + teachers + a 12-epoch Reader fine-tune`, "≈ 5 min"],
    ["extra code needed to load", "the Fixer layer class (and its helpers)", "none"],
    ["same labels every run", `no: ${mk.map(k => `${k}: ${fmt(m[k].correct)}`).join("; ")}`, "yes"],
  ];
  $("#cost").innerHTML = `<tr><th class="l"></th><th class="l">B2</th><th class="l">submitted CNN</th></tr>` + rows.map(r => `<tr><td class="l">${r[0]}</td><td class="l">${r[1]}</td><td class="l">${r[2]}</td></tr>`).join("");
})();

// ================================================================ 8 · weak spots
(function weak() {
  const n05 = R.shift.find(r => r.name === "noise sigma 0.05"), g2 = R.shift.find(r => r.name === "geometry x2");
  const last = DATA.buckets.filter(b => b.n > 0).pop(), m = DATA.mode_check, mk = Object.keys(m);
  const items = [
    ["Fragile to noise.", `With mild noise added to the spectrum (σ = 0.05), accuracy on non-junk images drops to ${pct(n05.b2)}, against ${pct(n05.cnn)} for the submitted CNN. The fine-tune narrowed this gap (it was ${pct(n05.b2_orig)}) but did not close it. If the hidden test set has noise the validation set did not, B2 could still lose more than it gains.`],
    ["Close on unusual handwriting.", `Beyond the augmentation strength the two models are close (geometry ×2: B2 ${pct(g2.b2)}, CNN ${pct(g2.cnn)}). Before the fine-tune B2 was behind here (${pct(g2.b2_orig)}).`],
    ["A bad rebuild misleads it.", `On the ${last.n} images with the worst fit, B2 scores ${pct(last.b2)} and the CNN ${pct(last.cnn)}.`],
    ["Not exactly repeatable.", `HIO amplifies tiny rounding differences, so the same model on the same images gives slightly different labels depending on batch size and execution mode (${mk.map(k => `${k}: ${fmt(m[k].correct)} correct, ${m[k].labels_vs_1024} labels changed`).join("; ")}). Two GPU runs at batch 1,024 also differed by one image.`],
    ["Slow and heavy to start.", `About ${(warm(TIM[0]) / warm(TIM[1])).toFixed(0)}× slower than the CNN when warm and ${TIM[0].calls_s[0].toFixed(0)} s on the first call. On a CPU, about 20 s for 4,500 images.`],
    ["Hard to put in the three-cell notebook.", "Cell 2 must define the Fixer layer before loading the file. Cell 1 must recompute the recovered training digits, train two teacher networks (about 1.8 million weights), train the Guesser and then the Reader. Each step can fail on the marking machine."],
    ["Validation numbers are optimistic.", "B2's validation numbers were chosen after many research runs, so they are slightly optimistic. Its pre-registered hold-out score, read on 1 Dec 2026, is 87.69% (the CNN's was 87.07%); the test part was read four times in all (decision/ADR-later-holdout-reads.md)."],
    ["Harder to explain.", "Phase retrieval, twin images, gates and privileged teachers each need their own explanation in the report and the Q&A."],
  ];
  $("#weak").innerHTML = items.map(([h, t], i) => `<div class="weak-item"><span class="n">${i + 1}</span><div><b>${h}</b> ${t}</div></div>`).join("");
})();

// ================================================================ 9 · Q&A
const QA = [
  ["What does B2 do, in one sentence?", "It rebuilds the handwritten digit from its spectrum, then classifies the rebuilt digit together with the spectrum.",
    "Three stages: a small CNN guesses the digit and its brightness, a fixed phase-retrieval algorithm (HIO) sharpens the guess, and a two-branch CNN reads the result."],
  ["Why not classify the spectrum directly, like the CNN?", "Shapes are easier to read in a picture than in a spectrum, and the rebuild turns the problem back into ordinary digit recognition.",
    `With a well-fitting rebuild, B2 gets ${pct(DATA.buckets[0].b2)} right on non-junk images against ${pct(DATA.buckets[0].cnn)} for the CNN (best fit group, ${fmt(DATA.buckets[0].n)} images).`],
  ["What is the phase problem?", "The spectrum stores how strong each stripe pattern is but not where it sits, so the inverse Fourier transform alone cannot give the digit back.",
    "Recovering the missing phase is called phase retrieval. It is only possible because we know extra rules about the picture: ink is never negative, and it lies in a 22×22 box."],
  ["How does HIO work?", "It alternates between the spectrum, where it enforces the measured magnitudes, and the picture, where it enforces positive ink inside the box, until both agree.",
    `Where a pixel breaks a rule, HIO pushes it back (old − 0.9 × new) instead of zeroing it, which avoids getting stuck. B2 runs ${3 * (DATA.hio_cfg.n_hio1 + DATA.hio_cfg.n_er1) + DATA.hio_cfg.r2 * (DATA.hio_cfg.n_hio2 + DATA.hio_cfg.n_er2)} iterations in two rounds and keeps the best attempt.`],
  ["Does the HIO layer have weights? Is it trained?", "No: it is a fixed algorithm with zero weights. Gradients do not flow through it, because the stages were trained separately.",
    "The Guesser was trained first and frozen. The Fixer was run on the training data, and the Reader was trained on its output."],
  ["What does the Guesser learn?", "To draw a rough version of the digit and estimate the brightness scale M, so that HIO starts near the right answer.",
    `Its loss has three parts: picture (either orientation), spectrum consistency (×2) and brightness (×5). Its M is off by ${DATA.m_mae.toFixed(3)} on average, and HIO brings the drawing about ${Math.round(DATA.guess_err_median / DATA.recon_err_median)}× closer to the recovered digit.`],
  ["Why does the Reader look at the digit twice?", "Because a digit and its 180° turn have the same spectrum, so the rebuild may come out upside down.",
    `The same CNN reads both views, and mean plus absolute difference of the features does not change when the views swap. Measured: flipping the input changes the output by ${DATA.flip_maxdiff}.`],
  ["What are the gates for?", "They let the fit score decide how much to trust the rebuilt picture versus the raw spectrum.",
    `In practice they barely move: the picture gate averages ${DATA.gate_pic_mean.toFixed(2)} and the spectrum gate ${DATA.gate_spec_mean.toFixed(2)}. Both rise a little with a worse fit, the spectrum gate more. Six weights in total.`],
  ["What are the teachers, and is that cheating?", "Two larger CNNs that see the recovered training digits; they only produce soft training targets, and they are not part of the model or its inputs at test time.",
    `This is learning using privileged information (Vapnik) or distillation (Hinton). They have ${DATA.teachers.map(t => fmt(t.params)).join(" and ")} weights, were trained on the training part only, and use no outside data. Target = 55% smoothed label + 45% teacher opinion.`],
  ["How many parameters?", `${fmt(P.total)} trainable, about 1% more than the submitted CNN (157,609).`,
    `Guesser ${fmt(P.init)}, picture eye ${fmt(P.encoder)}, spectrum eye ${fmt(P.spec)}, gates ${P.gates}, head ${fmt(P.head)}. The Fixer adds none. The teachers are not part of the model.`],
  ["How much better is it?", `On three seeds, ${pct(meanOf(R.b2_seeds.map(r => r.acc_all)), 2)} against ${pct(meanOf(R.cnn_seeds.acc_all), 2)} on all validation images, a gain of about ${R.delta_all.mean_pp.toFixed(2)} points.`,
    `Non-junk: ${pct(meanOf(R.b2_seeds.map(r => r.acc_nonjunk)), 2)} against ${pct(meanOf(R.cnn_seeds.acc_nonjunk), 2)}. Seed 19: ${fmt(DATA.b2_correct)} against ${fmt(DATA.cnn_correct)} correct out of 4,500.`],
  ["Where does it fail?", "With noise in the spectrum, and on images whose rebuild does not fit.",
    `Noise σ 0.05: ${pct(R.shift.find(r => r.name === "noise sigma 0.05").b2)} against ${pct(R.shift.find(r => r.name === "noise sigma 0.05").cnn)} for the CNN.`],
  ["Why is it slow?", "Every image goes through 1,290 rounds of two Fourier transforms before the Reader sees it.",
    `${warm(TIM[0]).toFixed(2)} s against ${warm(TIM[1]).toFixed(3)} s for 4,500 images on the GPU, once warm. The first call takes ${TIM[0].calls_s[0].toFixed(0)} s because TensorFlow builds the loop.`],
  ["Is the result reproducible?", "Not bit for bit: HIO amplifies rounding differences, so a few labels change with batch size or execution mode.",
    `${Object.entries(DATA.mode_check).map(([k, v]) => `${k}: ${fmt(v.correct)}`).join("; ")}. The accuracy stays within about 0.4 points.`],
  ["Where do the 'recovered digits' come from?", "From our own slow phase retrieval, run once on the training spectra; a digit is trusted only when its spectrum matches the input with an error of at most 0.02.",
    "That retrieval uses 12 brightness trials × 8 random starts × 900 iterations = 86,400 iterations per image. B2 starts mainly from a learned guess, so it needs only 1,290."],
  ["Did you test it on the hold-out set?", "Yes, once for B2, after it was chosen: 87.69% on GPU (the CNN scored 87.07%). The test part was read four times in all: the CNN, B2 and two later experiments that were not submitted.",
    "B2 was chosen on validation first and scored once afterwards, under a plan fixed in advance, so its hold-out score stays unbiased."],
];
$("#qa-list").innerHTML = QA.map(([q, short, more]) => `<details class="qa"><summary><span class="q">${q}</span></summary><div class="a"><p class="short">${short}</p><p>${more}</p></div></details>`).join("");
$("#qa-q").addEventListener("input", () => { const q = $("#qa-q").value.trim().toLowerCase(); $$("#qa-list .qa").forEach(d => { d.hidden = q && !d.textContent.toLowerCase().includes(q); }); });
$("#qa-all").onclick = () => { const open = $$("#qa-list .qa:not([hidden])").some(d => !d.open); $$("#qa-list .qa:not([hidden])").forEach(d => { d.open = open; }); $("#qa-all").textContent = open ? "Close all" : "Open all"; };
$("#qa-quiz").onclick = () => {
  const shown = $$("#qa-list .qa:not([hidden])"); if (!shown.length) return;
  shown.forEach(d => { d.open = false; d.style.outline = ""; });
  const d = shown[Math.floor(Math.random() * shown.length)];
  d.style.outline = "2px solid var(--st3)"; d.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  $("#qa-quiz").textContent = "Ask me another";
};

// ================================================================ 10 · glossary
$("#gloss").innerHTML = [
  ["spectrum", "The input image: log of the Fourier magnitude of the digit, centred and scaled to 0…1."],
  ["magnitude / phase", "Each Fourier coefficient is a strength (magnitude) and a shift (phase). The dataset keeps only the magnitude."],
  ["phase retrieval", "Recovering the lost phase, and with it the picture, from the magnitude plus known rules about the picture."],
  ["HIO", "Hybrid input-output (Fienup, 1982): the phase-retrieval loop used by the Fixer."],
  ["ER", "Error reduction: like HIO, but pixels that break a rule are set to 0. It is used for the last clean-up rounds."],
  ["support / box", "The 22×22 area in the middle where ink may be. Everything outside it must be 0."],
  ["twin image", "The digit turned 180°. It has exactly the same spectrum."],
  ["M (log range)", "The overall brightness scale that the 0…1 squeeze removed; |G| = e^(M·x) − 1."],
  ["fit score (round-trip error)", "RMS difference between the spectrum of the rebuilt digit and the input spectrum. Lower is better; the 'trusted' limit is 0.02."],
  ["Patterson map", "The inverse Fourier transform of the squared magnitude: a map of all distances between pairs of ink pixels. It is computable without the phase."],
  ["cepstrum", "The inverse Fourier transform of the log spectrum. It highlights repeating structure."],
  ["recovered digit", "A digit rebuilt from a training spectrum by our slow phase retrieval, used as a target and by the teachers."],
  ["LUPI / distillation", "Training with information that is only available during training (here, the recovered digits) through a teacher's soft targets."],
  ["SE block", "Squeeze-and-excitation: a small branch that rescales each feature map by a learned importance."],
  ["swish", "The activation x · sigmoid(x), a smooth ReLU."],
  ["EMA", "Exponential moving average of the weights during training. The averaged weights are the ones saved."],
  ["gate", "A learned number between 0 and 1 that multiplies a group of features."],
].map(([t, d]) => `<dt>${t}</dt><dd>${d}</dd>`).join("");

$("#f-date").textContent = new Date(document.lastModified).toISOString().slice(0, 10);

// ================================================================ start
pick(EX.findIndex(e => e.why === "typical" && CL[e.label] === "c"));
