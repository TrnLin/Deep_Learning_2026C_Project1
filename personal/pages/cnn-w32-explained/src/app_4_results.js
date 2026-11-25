// ---------------------------------------------------------------- section 6: training recipe and curves
const R = DATA.run, HIS = DATA.history, VAL = R.val, EX = DATA.extras;
const steps = Math.ceil(R.n_train / R.batch_size);
$("#t-params").textContent = fmt(R.params_trainable);
$("#t-acc").textContent = pct(VAL.acc_all, 2); $("#t-accnj").textContent = pct(VAL.acc_nonjunk, 2);
$("#t-ceil").textContent = (100 * VAL.ceiling).toFixed(1);
$("#f-run").textContent = DATA.run_id;
$("#recipe").innerHTML = [
  [`${fmt(R.n_train)} training images`, `21,000 minus ${fmt(R.n_removed)} flagged as junk`],
  [`batch ${R.batch_size} → ${steps} steps per epoch`, `${fmt(steps * R.epochs)} weight updates in ${R.epochs} epochs`],
  [`AdamW, learning rate ${R.learning_rate} → 0`, `cosine decay; weight decay ${R.weight_decay} on conv and dense kernels`],
  [`label smoothing ${R.label_smoothing}`, "categorical cross-entropy on softened targets"],
  ["source-domain augmentation", `rotate ±${R.augment.src_rotate}°, shear ±${R.augment.src_shear}, scale and aspect ±${100 * R.augment.src_scale}%, elastic up to ${R.augment.src_elastic} px; new variants every epoch`],
  [`seed ${R.seed}`, "fixes the initial weights, shuffling, dropout masks and augmentation draws"],
  [`${R.epochs} epochs, final weights kept`, "no early stopping; validation only measures"],
  ["dropout 0.3", "on the 2,048 flattened features, training only"],
  [`${R.train_seconds.toFixed(0)} s to train`, `on one ${R.gpu.replace("NVIDIA ", "")}`],
].map(([b, t]) => `<div><b>${b}</b>${t}</div>`).join("");

const charts = [];
function lineChart(id, o) {
  const svg = $(id), [, , W, H] = svg.getAttribute("viewBox").split(" ").map(Number);
  const L = o.L || 36, Rm = 12, T = 8, B = 22, pw = W - L - Rm, ph = H - T - B, n = o.series[0].values.length;
  const X = e => L + e / (n - 1) * pw, Y = v => T + ph - (Math.min(v, o.y1) - o.y0) / (o.y1 - o.y0) * ph;
  let h = "";
  for (const t of o.ticks) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${o.fmt(t)}</text>`;
  for (const e of [1, 25, 50, 75, 100]) h += `<text x="${X(e - 1)}" y="${H - 6}" text-anchor="middle">${e}</text>`;
  h += `<line class="axisl" x1="${L}" y1="${T + ph}" x2="${L + pw}" y2="${T + ph}"/>`;
  for (const s of o.series) h += `<path class="ln" stroke="${s.color}" d="${s.values.map((v, e) => (e ? "L" : "M") + X(e).toFixed(1) + "," + Y(v).toFixed(1)).join("")}"/>`;
  h += `<g class="cross" style="display:none"><line class="axisl" y1="${T}" y2="${T + ph}"/>${o.series.map(s => `<circle r="4" fill="${s.color}" stroke="var(--cardc)" stroke-width="2"/>`).join("")}</g>`;
  h += `<rect class="hit" x="${L}" y="${T}" width="${pw}" height="${ph}" fill="transparent"/>`;
  svg.innerHTML = h;
  const cross = $(".cross", svg), hit = $(".hit", svg);
  const chart = { show(e) {
    if (e == null) { cross.style.display = "none"; return; }
    cross.style.display = ""; const line = $("line", cross); line.setAttribute("x1", X(e)); line.setAttribute("x2", X(e));
    $$("circle", cross).forEach((c, i) => { c.setAttribute("cx", X(e)); c.setAttribute("cy", Y(o.series[i].values[e])); });
  } };
  charts.push(chart);
  hit.addEventListener("mousemove", ev => {
    const b = hit.getBoundingClientRect(), e = Math.max(0, Math.min(n - 1, Math.round((ev.clientX - b.left) / b.width * (n - 1))));
    charts.forEach(c => c.show(e));
    showTip(`<b>Epoch ${e + 1}</b><br><span class="n">accuracy</span> train ${pct(HIS.accuracy[e])} · val ${pct(HIS.val_accuracy[e])}<br><span class="n">loss</span> train ${HIS.loss[e].toFixed(3)} · val ${HIS.val_loss[e].toFixed(3)}<br><span class="n">learning rate</span> ${HIS.learning_rate[e].toExponential(2)}`, ev);
  });
  hit.addEventListener("mouseleave", () => { charts.forEach(c => c.show(null)); hideTip(); });
}
lineChart("#ch-acc", { y0: 0, y1: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: v => 100 * v + "%", series: [{ color: "var(--s1)", values: HIS.accuracy }, { color: "var(--s2)", values: HIS.val_accuracy }] });
lineChart("#ch-loss", { y0: 0, y1: 1.6, ticks: [0, 0.4, 0.8, 1.2, 1.6], fmt: v => v.toFixed(1), series: [{ color: "var(--s1)", values: HIS.loss }, { color: "var(--s2)", values: HIS.val_loss }] });
lineChart("#ch-lr", { L: 46, y0: 0, y1: 0.001, ticks: [0, 0.0005, 0.001], fmt: v => (v ? v.toString() : "0"), series: [{ color: "var(--fg2)", values: HIS.learning_rate }] });
(function trainNote() {
  const last = HIS.accuracy.length - 1, slow = HIS.val_accuracy.findIndex(v => v > 0.2);
  const vmin = Math.min(...HIS.val_loss), at = HIS.val_loss.indexOf(vmin) + 1;
  $("#train-note").innerHTML = `<b>How to read it.</b> Training accuracy ends at ${pct(HIS.accuracy[last])} and validation at ${pct(HIS.val_accuracy[last])}. The gap is not overfitting: validation still contains the junk images (${pct(VAL.junk_share)} of it), which no model can get right. On the non-junk validation images the accuracy is ${pct(VAL.acc_nonjunk)}, the same level as in training.
    Validation loss is lowest at epoch ${at} (${vmin.toFixed(3)}) and ends at ${HIS.val_loss[last].toFixed(3)}, so it stays flat instead of turning upwards.
    Validation loss above 1.6 in the first ${slow} epochs is cut off (it peaks at ${Math.max(...HIS.val_loss).toFixed(1)}). In those epochs validation accuracy is ${pct(HIS.val_accuracy[0], 0)}, one class for every image, although training is already at ${pct(HIS.accuracy[0], 0)}–${pct(HIS.accuracy[slow - 1], 0)}. The most likely reason is BatchNorm: at inference it uses running averages, which start at mean 0 and variance 1 and catch up slowly (momentum 0.99).`;
})();

// ---------------------------------------------------------------- section 7: results
(function ladder() {
  const rows = DATA.ladder, labels = ["width 16 (first CNN)", "width 32", "+ label smoothing 0.05", "+ spectrum rotation ±10°", "source-domain augmentation instead"];
  const W = 700, L = 270, Rm = 100, T = 6, rowH = 34, pw = W - L - Rm, lo = 84, hi = 88, X = v => L + (v - lo) / (hi - lo) * pw, bottom = T + rows.length * rowH;
  let h = "";
  for (let t = lo; t <= hi; t++) h += `<line class="gridl" x1="${X(t)}" y1="${T}" x2="${X(t)}" y2="${bottom}"/><text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${t}%</text>`;
  rows.forEach((r, i) => {
    const y = T + i * rowH + rowH / 2, d = i ? r.mean_all - rows[i - 1].mean_all : null;
    h += `<g data-i="${i}"><rect x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent"/>
      <text x="${L - 14}" y="${y + 4}" text-anchor="end" style="fill:var(--fg);font-size:12px${i === rows.length - 1 ? ";font-weight:650" : ""}">${labels[i]}</text>
      <line x1="${X(Math.min(...r.all))}" x2="${X(Math.max(...r.all))}" y1="${y}" y2="${y}" stroke="var(--fg2)" stroke-width="1"/>
      ${r.all.map(v => `<circle cx="${X(v)}" cy="${y}" r="3" fill="var(--fg2)" opacity=".7"/>`).join("")}
      <circle cx="${X(r.mean_all)}" cy="${y}" r="5.5" fill="var(--s1)" stroke="var(--cardc)" stroke-width="2"/>
      <text x="${X(Math.max(...r.all)) + 10}" y="${y + 4}" class="mono" style="fill:var(--fg);font-size:12px">${r.mean_all.toFixed(2)}${d != null ? `<tspan style="fill:var(--fg2)">  ${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(2)}</tspan>` : ""}</text></g>`;
  });
  const svg = $("#ch-ladder"); svg.innerHTML = h;
  $$("g", svg).forEach(g => {
    const r = rows[+g.dataset.i];
    g.addEventListener("mousemove", e => showTip(`<b>${labels[+g.dataset.i]}</b><br>${r.seeds.map((s, j) => `seed ${s}: ${r.all[j].toFixed(2)}%`).join("<br>")}<br><span class="n">mean ${r.mean_all.toFixed(2)}% · non-junk only ${r.mean_nonjunk.toFixed(2)}%</span>`, e));
    g.addEventListener("mouseleave", hideTip);
  });
  const d = i => (rows[i].mean_all - rows[i - 1].mean_all).toFixed(2);
  $("#ladder-note").innerHTML = `Blue dot = mean, grey dots = seeds 19, 20, 21. Each row changes one thing: doubling the width +${d(1)}, label smoothing +${d(2)}, rotating the spectrum +${d(3)}, transforming the digit instead +${d(4)} points.
    Seeds of one setting differ by up to about 0.6 points, so the two augmentation steps are clear and label smoothing is a small gain. On the non-junk images alone the same chain reads ${rows.map(r => r.mean_nonjunk.toFixed(2)).join(" → ")}%.`;
})();
const paramsAt = w => 9 * w + 135 * w * w + 20 * w + 576 * w + 9;
(function widths() {
  const pts = DATA.widths.map(w => ({ w: w.width, v: w.width === 32 ? w.all[w.seeds.indexOf(19)] : w.all[0] }));
  const W = 320, H = 190, L = 50, Rm = 10, T = 22, B = 40, pw = W - L - Rm, ph = H - T - B, lo = 84.5, hi = 88;
  const X = i => L + (i + 0.5) / pts.length * pw, Y = v => T + ph - (v - lo) / (hi - lo) * ph;
  let h = "";
  for (const t of [85, 86, 87, 88]) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${t}%</text>`;
  h += `<text x="${L - 6}" y="${H - 22}" text-anchor="end">width</text><text x="${L - 6}" y="${H - 8}" text-anchor="end">weights</text>`;
  h += `<path class="ln" stroke="var(--s1)" d="${pts.map((p, i) => (i ? "L" : "M") + X(i) + "," + Y(p.v)).join("")}"/>`;
  pts.forEach((p, i) => {
    h += `<g data-i="${i}"><rect x="${X(i) - pw / 8}" y="${T - 16}" width="${pw / 4}" height="${ph + 16 + B}" fill="transparent"/>
      <circle cx="${X(i)}" cy="${Y(p.v)}" r="${p.w === 32 ? 6 : 4.5}" fill="var(--s1)" stroke="var(--cardc)" stroke-width="2"/>
      <text x="${X(i)}" y="${Y(p.v) - 11}" text-anchor="middle" class="mono" style="fill:var(--fg)">${p.v.toFixed(2)}</text>
      <text x="${X(i)}" y="${H - 22}" text-anchor="middle" style="fill:var(--fg);${p.w === 32 ? "font-weight:700" : ""}">${p.w}</text>
      <text x="${X(i)}" y="${H - 8}" text-anchor="middle">${fmt(paramsAt(p.w) / 1000)}k</text></g>`;
  });
  const svg = $("#ch-width"); svg.innerHTML = h;
  $$("g", svg).forEach(g => {
    const p = pts[+g.dataset.i];
    g.addEventListener("mousemove", e => showTip(`<b>width ${p.w}</b>: filters ${p.w}, ${2 * p.w}, ${4 * p.w}<br>${fmt(paramsAt(p.w))} trainable parameters<br>validation accuracy ${p.v.toFixed(2)}% (seed 19)`, e));
    g.addEventListener("mouseleave", hideTip);
  });
  const v = w => pts.find(p => p.w === w).v;
  $("#width-note").innerHTML = `Same recipe, only the width changes. 8 → 16 → 32 keeps helping (+${(v(16) - v(8)).toFixed(2)}, +${(v(32) - v(16)).toFixed(2)}). Width 48 has ${(paramsAt(48) / paramsAt(32)).toFixed(1)}× the weights and gains nothing (${v(48).toFixed(2)} vs ${v(32).toFixed(2)}). One seed each, so differences under about 0.3 mean little. Training for 200 epochs instead of 100 gave ${DATA.epochs200.all[0].toFixed(2)}%, also inside that noise.`;
})();
(function confusion() {
  const M = VAL.confusion_nonjunk; let total = 0, wrong = 0, mx = 0;
  M.forEach((row, i) => row.forEach((n, j) => { total += n; if (i !== j) { wrong += n; mx = Math.max(mx, n); } }));
  let h = `<span class="h"></span>` + CL.map(c => `<span class="h">${c}</span>`).join("");
  M.forEach((row, i) => {
    h += `<span class="h">${CL[i]}</span>` + row.map((n, j) => {
      if (i === j) return `<span class="c diag" data-i="${i}" data-j="${j}">${n}</span>`;
      const t = n ? Math.round(6 + 94 * n / mx) : 0;
      return `<span class="c" data-i="${i}" data-j="${j}" style="background:color-mix(in srgb, var(--seq1) ${t}%, var(--seq0));color:${t > 55 ? "var(--pagebg)" : "var(--fg)"}">${n || ""}</span>`;
    }).join("");
  });
  const el = $("#cm"); el.innerHTML = h;
  el.addEventListener("mousemove", e => {
    const c = e.target.closest(".c"); if (!c) return hideTip();
    const i = +c.dataset.i, j = +c.dataset.j, n = M[i][j], rowSum = M[i].reduce((a, b) => a + b, 0);
    showTip(i === j ? `<b>${cls(i)}</b>: ${n} of ${rowSum} correct (${pct(n / rowSum)})` : `true <b>${cls(i)}</b><br>predicted <b>${cls(j)}</b><br>${n} image${n === 1 ? "" : "s"} (${pct(n / rowSum)} of that class)`, e);
  });
  el.addEventListener("mouseleave", hideTip);
  const f = CL.indexOf("f"), k = CL.indexOf("k"), fk = M[f][k] + M[k][f];
  $("#cm-note").innerHTML = `${fmt(total)} non-junk images, ${wrong} mistakes. <b>${fk} of them (${pct(fk / wrong, 0)}) are f ↔ k, the digits 6 and 9.</b> A 6 turned by 180° is a 9, and that turn leaves the magnitude of the Fourier spectrum unchanged, so the two classes look almost the same to any model that only sees this input. Recall for f is ${pct(VAL.recall_nonjunk.f)} and for k ${pct(VAL.recall_nonjunk.k)}; every other class is above 96%.`;
})();

// ---------------------------------------------------------------- section 8: questions and answers
const lad = DATA.ladder, book = n => `<span class="chip book">book ch. ${n}</span>`, extra = t => `<span class="chip extra">${t}</span>`;
const QA = [
  ["architecture", "Describe your model in one minute.", `It is a plain convolutional network: five blocks of Conv 3×3 → BatchNorm → ReLU in three stages with 32, 64 and 128 filters, max pooling after each stage, then Flatten → Dropout 0.3 → Dense with softmax over the 9 classes.`,
    `Input 32×32×1, feature maps 32×32×32 → 16×16×64 → 8×8×128 → 4×4×128, flattened to 2,048 features. ${fmt(R.params_trainable)} trainable parameters, 28.6 million multiply-adds per image. It reaches ${pct(VAL.acc_all, 2)} on validation, ${pct(VAL.acc_nonjunk, 2)} on the images that are not junk. ${book(8)}`],
  ["architecture", "Why a CNN and not a network of Dense layers?", `A convolution learns a small local pattern once and reuses it at every position, so it needs far fewer weights and generalises better from the same data.`,
    `Measured here: a dense network (Flatten → Dense 64 → Dense 9, 66,249 parameters) reaches ${EX.mlp.toFixed(2)}%. The CNN at width 16 has fewer parameters (44,249) and reaches ${EX.flat16.toFixed(2)}%. The book's two reasons are that conv layers learn local, reusable patterns and build a hierarchy from simple to complex ones. One caveat for our data: a spectrum is always centred, so where a pattern sits also matters, which is why the head keeps positions (Flatten). ${book(8)}`],
  ["architecture", "Why 3×3 filters?", `Two stacked 3×3 layers see the same 5×5 area as one 5×5 layer, with 18 instead of 25 weights per channel pair and two ReLUs instead of one.`,
    `Small filters stacked deep are cheaper and more expressive than one large filter. The receptive field still grows with every layer and every pooling: 3, 5, 6, 10, 14, 16, 24, 28 input pixels along our stack. ${book(8)}`],
  ["architecture", "Why does the number of filters double, 32 → 64 → 128?", `Each pooling leaves a quarter of the positions, so doubling the filters keeps the layer's capacity while the features get more abstract.`,
    `Early layers need few filters because there are few simple patterns (edges, ring fragments). Deeper layers combine them into many more specific patterns. Smaller maps with more channels is the standard pyramid shape of a convnet. ${book(8)}`],
  ["architecture", "What does \"width 32\" mean, and why 32?", `Width is the number of filters in the first stage; the stages have width, 2×width and 4×width filters. 32 is where the gain stopped.`,
    `With this exact recipe on seed 19: width 8 → ${DATA.widths[0].all[0].toFixed(2)}%, 16 → ${DATA.widths[1].all[0].toFixed(2)}%, 32 → ${DATA.widths[2].all[0].toFixed(2)}%, 48 → ${DATA.widths[3].all[0].toFixed(2)}%. Width 48 has ${fmt(paramsAt(48))} parameters, ${(paramsAt(48) / paramsAt(32)).toFixed(1)} times as many, for no gain. Parameters grow with the square of the width because a conv layer has (inputs × outputs × 9) weights.`],
  ["architecture", "Why does stage 3 have one conv layer when stages 1 and 2 have two?", `It is the most expensive place to add a layer: a second 128 → 128 convolution would add 147,456 weights and almost double the model.`,
    `After the fifth convolution a cell already sees 24×24 of the 32×32 input, and 28×28 after the last pooling, so the head sees nearly the whole spectrum. The (2, 2, 1) layout is the design of <code>cnn_base</code>; this run did not test other layouts.`],
  ["architecture", "Why Flatten and not global average pooling?", `In a centred spectrum the position of a value is its frequency and direction, so we keep the 4×4 grid instead of averaging it away.`,
    `Flatten gives the dense layer 2,048 inputs (4·4·128), which costs 18,441 weights; global average pooling would give 128 inputs and 1,161 weights. We did test it at width 16: ${EX.gap16.toFixed(2)}% with average pooling against ${EX.flat16.toFixed(2)}% with Flatten, a difference inside seed noise. So the honest answer is that the argument favours Flatten and the measurement shows the choice is not critical. ${book(9)}`],
  ["architecture", "What is the receptive field of your network?", `It is the patch of input pixels that one output cell depends on. After the last pooling it is 28×28 of the 32×32 input.`,
    `Each 3×3 convolution adds 2 pixels times the current spacing; each pooling doubles the spacing. That gives 3, 5 (stage 1), 6 after pooling, 10, 14 (stage 2), 16 after pooling, 24 (stage 3), 28 after the last pooling. Click a Conv stage in the diagram of section 2 to see one value traced back to the image (1 → 3×3 → 5×5 in stage 1); section 3 draws it for any cell you hover. Stage 1 has no pooling before it because the rings near the centre of a spectrum are only a few pixels apart.`],
  ["layers", "How do you count the parameters?", `Conv: 3·3·(input channels)·(filters). BatchNorm: 2 trainable per channel. Dense: inputs·outputs + outputs.`,
    `Convolutions (no bias): 3·3·1·32 = 288, 3·3·32·32 = 9,216, 3·3·32·64 = 18,432, 3·3·64·64 = 36,864, 3·3·64·128 = 73,728, together 138,528. BatchNorm γ and β: 2·(32+32+64+64+128) = 640. Dense: 2,048·9 + 9 = 18,441. Total 138,528 + 640 + 18,441 = <b>${fmt(R.params_trainable)}</b>. The 640 running means and variances of BatchNorm are stored too but are not trained. ${book(8)}`],
  ["layers", "What are padding and stride in your convolutions?", `Padding is "same": a border of zeros so the output keeps the input's height and width. Stride is 1: the filter moves one pixel at a time.`,
    `Without padding a 3×3 filter would shrink 32×32 to 30×30 at every layer. The network never uses a stride of 2; all down-sampling is done by max pooling. ${book(8)}`],
  ["layers", "What does BatchNormalization do, and why is there no bias in the conv layers?", `It rescales every channel to a steady range, which makes training faster and more stable. Its own shift β replaces the bias.`,
    `Per channel: y = γ·(x − μ)/√(σ² + ε) + β. In training μ and σ² are computed from the current batch; at inference the layer uses running averages collected during training. γ and β are learned. A bias added before BatchNorm would be removed again by subtracting the mean, so <code>use_bias=False</code> saves parameters at no cost. We place it between the convolution and the ReLU. ${book(9)}`],
  ["layers", "Why ReLU?", `It is the non-linearity. Without it the five convolutions would add up to one linear filter, and the network could not learn anything a linear model cannot.`,
    `ReLU is max(0, x): cheap, and its gradient is 1 wherever the unit is active, so gradients pass through many layers without shrinking. Section 4 shows how many values it sets to zero for the current image. ${book(2)}`],
  ["layers", "What is max pooling for? Why not average pooling or a strided convolution?", `It halves the map so later layers are cheaper and see a larger part of the input, and it keeps the strongest response in each 2×2 block.`,
    `A feature map says where a pattern is present; the maximum keeps "it is present here" while an average would dilute it. Pooling has no weights. It also makes the result a little less sensitive to exactly where a pattern is. ${book(8)}`],
  ["layers", "What is dropout, and why 0.3 before the dense layer?", `During training it sets a random 30% of the 2,048 features to zero at every step, so the classifier cannot depend on any single feature. At inference it does nothing.`,
    `The remaining features are multiplied by 1/0.7 so the expected total stays the same. It sits in front of the dense layer because that layer reads 2,048 features with 18,441 weights and is the easiest place to overfit; the conv layers are already regularised by BatchNorm, weight decay and augmentation. 0.3 is the value fixed in <code>cnn_base</code>; this run did not tune it. ${book(5)}`],
  ["layers", "What do softmax and cross-entropy do?", `Softmax turns the nine scores into probabilities that add to 1. Cross-entropy is the loss: minus the log of the probability given to the true class.`,
    `p<sub>k</sub> = e<sup>z<sub>k</sub></sup> / Σ e<sup>z</sup>. With a one-hot target the loss is −ln p<sub>true</sub>: 0 when the model is certain and right, large when it is certain and wrong. We use the categorical form because label smoothing needs targets that are not one-hot. ${book(4)}`],
  ["layers", "What is the difference between parameters and MACs?", `Parameters are how many numbers are stored (file size). MACs are how many multiply-adds one image costs (speed). A conv weight is reused at every position.`,
    `Conv 2 has only 9,216 weights but costs 32·32·9,216 = 9.4 million MACs, because it is applied at 1,024 positions. The dense layer has 18,441 weights and costs 18,432 MACs, because each weight is used once. Total: ${fmt(R.macs)} MACs.`],
  ["training", "How does the network learn its weights?", `By gradient descent: run a batch forward, measure the loss, use backpropagation to get the gradient of the loss for every weight, and move each weight a small step against its gradient.`,
    `Here one step uses ${R.batch_size} images, and training makes ${fmt(steps * R.epochs)} such steps. Backpropagation applies the chain rule layer by layer from the loss back to the first convolution. The optimiser (AdamW) decides the size of each step. ${book(2)}`],
  ["training", "What are an epoch, a batch and a step here?", `A batch is ${R.batch_size} images; a step is one weight update on one batch; an epoch is one pass over all ${fmt(R.n_train)} training images, which is ${steps} steps.`,
    `${R.epochs} epochs × ${steps} steps = ${fmt(steps * R.epochs)} updates. The images are reshuffled and re-augmented every epoch, so the network never sees exactly the same picture twice. ${book(2)}`],
  ["training", "Which optimiser and learning rate, and why a cosine schedule?", `AdamW with learning rate 0.001 that falls to 0 along a cosine curve over the 100 epochs.`,
    `Adam adapts the step size per weight from running averages of the gradient and its square. The "W" is decoupled weight decay (${R.weight_decay}), which shrinks the conv and dense kernels a little every step as regularisation; it is not applied to biases or BatchNorm's γ and β. The cosine keeps steps large early and very small at the end, so the final weights settle, and it needs no decision based on validation data. ${book(5)} ${extra("AdamW, cosine: beyond the book")}`],
  ["training", "What is label smoothing, and why 0.05?", `The target for the true class becomes 0.956 instead of 1, and each other class gets 0.0056. It stops the network from becoming over-confident, which matters because some labels in this data are wrong.`,
    `Formula: target = (1 − ε)·one-hot + ε/9. About 10% of the data are junk with random labels and the detector cannot remove all of them, so pushing every training answer to 100% would mean memorising noise. Measured on three seeds at width 32: ${lad[1].mean_all.toFixed(2)}% → ${lad[2].mean_all.toFixed(2)}% (+${(lad[2].mean_all - lad[1].mean_all).toFixed(2)}), a small gain. 0.05 is a mild setting; try the slider in section 5. ${extra("beyond the book: Szegedy et al., 2016")}`],
  ["training", "What is source-domain augmentation, and why not the book's RandomFlip and RandomRotation?", `We rebuild the handwritten digit behind each spectrum, deform the digit (rotate, slant, resize, bend), and take its spectrum again. Every training image is a new, valid spectrum each epoch.`,
    `The book augments natural photos, where a flipped cat is still a cat. Our inputs are spectra: frequency zero must stay at the centre and the picture has a fixed symmetry, so shifting or zooming the spectrum itself would produce images that no digit can create. Rotating the spectrum is valid, because rotating a digit rotates its spectrum, and it gave ${lad[3].mean_all.toFixed(2)}%. Deforming the digit covers real handwriting variation and gave ${lad[4].mean_all.toFixed(2)}%. A 3-fold cross-validation confirmed it: 87.02% against 86.26% for rotation and 85.02% for none, better in every fold. The settings are rotate ±12°, shear ±0.2, scale and aspect ±8%, elastic up to 1 px. Augmentation happens only in training; the saved model is unchanged. ${book(8)} ${extra("elastic: Simard et al., 2003")}`],
  ["training", "Why 100 epochs and no early stopping?", `Every model in the project gets the same fixed budget, and the validation set is only used to measure, never to pick the stopping point.`,
    `If we stopped at the best validation epoch, the reported validation score would be selected on the validation set and would look better than it is. The cosine schedule ends at learning rate 0, so the last weights are the ones to keep. Training twice as long (200 epochs) gave ${DATA.epochs200.all[0].toFixed(2)}% against ${DATA.widths[2].all[0].toFixed(2)}%, inside seed noise, so 100 is enough. ${book(5)}`],
  ["training", "Is the model overfitting?", `Very little. Training accuracy is ${pct(HIS.accuracy[99])} and accuracy on the non-junk validation images is ${pct(VAL.acc_nonjunk)}.`,
    `The headline validation number (${pct(VAL.acc_all, 2)}) is lower only because validation keeps the junk images, about ${pct(VAL.junk_share, 0)} of it, which have random labels. Validation loss flattens and does not rise at the end. Four things hold overfitting back: augmentation, dropout, weight decay and label smoothing. ${book(5)}`],
  ["training", "Why is validation accuracy only 11% in the first epochs?", `11% is one class for every image. The most likely cause is BatchNorm's running averages, which are used at inference and need a few hundred steps to catch up.`,
    `In training BatchNorm normalises with the current batch, so training accuracy is already ${pct(HIS.accuracy[0], 0)} in epoch 1. At validation it uses running averages that start at mean 0 and variance 1 and move 1% per step (momentum 0.99). After one epoch of ${steps} steps they have covered about 77% of the way, and from epoch 4 on validation accuracy jumps to ${pct(HIS.val_accuracy[3], 0)} and higher. ${book(9)}`],
  ["training", "What is the seed, and how much does it matter?", `The seed fixes every random choice (initial weights, shuffling, dropout masks, augmentation), so the run can be repeated exactly. Different seeds give slightly different models.`,
    `This recipe on seeds 19, 20, 21: ${lad[4].all.map(v => v.toFixed(2) + "%").join(", ")}, mean ${lad[4].mean_all.toFixed(2)}%. So differences of a few tenths of a point between two single runs mean nothing. 19 is simply the project's first seed; it was not chosen for its score.`],
  ["results", "How good is it, and why can it not reach 100%?", `${pct(VAL.acc_all, 2)} of all validation images, ${pct(VAL.acc_nonjunk, 2)} of the ones that are real classes. About ${pct(VAL.junk_share, 0)} of the data are junk with random labels, so the ceiling is near ${pct(VAL.ceiling, 1)}.`,
    `The junk images are spectra of the digit 1 with labels assigned at random. Nobody can predict a random label better than 1 in 9, so the ceiling is (share of real images) + (junk share)/9. The model gets ${pct(VAL.acc_junk, 0)} of the flagged junk "right", which is chance level, as it should be.`],
  ["results", "Which classes does it confuse, and why?", `f and k, the digits 6 and 9. They are the same shape turned by 180°, and that turn does not change the magnitude of the Fourier spectrum.`,
    `Recall is ${pct(VAL.recall_nonjunk.f)} for f and ${pct(VAL.recall_nonjunk.k)} for k, and above 96% for every other class. The spectrum keeps the magnitude and drops the phase; a 180° turn only changes the phase. What is left to separate them is how people write a 6 differently from an upside-down 9.`],
  ["results", "How do you know each ingredient really helped?", `Each change was measured on the same validation split with three seeds, and the augmentation was checked again with 3-fold cross-validation.`,
    `Width 16 → 32: ${lad[0].mean_all.toFixed(2)} → ${lad[1].mean_all.toFixed(2)}. Label smoothing: → ${lad[2].mean_all.toFixed(2)}. Spectrum rotation: → ${lad[3].mean_all.toFixed(2)}. Source-domain augmentation instead: → ${lad[4].mean_all.toFixed(2)}. Seeds of one setting spread by up to 0.6 points, so the augmentation steps are clear and label smoothing is small. The hold-out test split was not used for any of these decisions. ${book(5)}`],
  ["results", "How big and how fast is the model?", `${fmt(R.params_trainable + R.params_frozen)} stored numbers, about 0.63 MB as 32-bit floats, and ${R.cpu_ms_per_image.toFixed(2)} ms per image on the CPU in batches.`,
    `Timed on 4,500 images in batches of 1,024: ${R.cpu_ms_per_image.toFixed(3)} ms per image on the ${R.cpu.replace(/ \d+-Core Processor/, "")} CPU and ${R.gpu_ms_per_image.toFixed(4)} ms on the ${R.gpu.replace("NVIDIA ", "")}. This page runs the same network in plain JavaScript in roughly 20 ms per image.`],
  ["results", "What would you try next?", `Average the predictions of the three seeds (an ensemble), and work on f against k, where most of the remaining mistakes are.`,
    `An ensemble averages out the seed-to-seed differences and usually beats each member. For f and k the input itself carries little information, so a specialist model or features aimed at that pair is the only route. A wider or deeper network is not the answer: width 48 and 200 epochs gave nothing. ${book(18)}`],
  ["results", "Is the demo on this page really your trained model?", `Yes. The page holds the ${fmt(DATA.n_weights)} numbers of the saved Keras model and repeats its arithmetic in JavaScript.`,
    `<span id="qa-selftest">A check runs when the page loads.</span> The spectrum of a drawn digit is computed with the dataset's own formula, min-max(log(1 + |FFT|)), which reproduces the stored images from the recovered digits.`],
];
const QTAGS = ["all", "architecture", "layers", "training", "results"];
let qaTag = "all";
$("#qa-tags").innerHTML = QTAGS.map(t => `<button data-v="${t}" aria-pressed="${t === "all"}">${t}</button>`).join("");
$("#qa-list").innerHTML = QA.map(([tag, q, short, more], i) => `<details class="qa" data-tag="${tag}" data-i="${i}"><summary><span class="q">${q}</span><span class="chip">${tag}</span></summary><div class="a"><p class="short">${short}</p><p>${more}</p></div></details>`).join("");
function filterQA() {
  const q = $("#qa-q").value.trim().toLowerCase();
  $$("#qa-list .qa").forEach(d => { d.hidden = !((qaTag === "all" || d.dataset.tag === qaTag) && (!q || d.textContent.toLowerCase().includes(q))); });
}
seg($("#qa-tags"), v => { qaTag = v; filterQA(); });
$("#qa-q").addEventListener("input", filterQA);
$("#qa-all").onclick = () => { const open = $$("#qa-list .qa:not([hidden])").some(d => !d.open); $$("#qa-list .qa:not([hidden])").forEach(d => { d.open = open; }); $("#qa-all").textContent = open ? "Close all" : "Open all"; };
$("#qa-quiz").onclick = () => {
  const shown = $$("#qa-list .qa:not([hidden])"); if (!shown.length) return;
  shown.forEach(d => { d.open = false; d.style.outline = ""; });
  const d = shown[Math.floor(Math.random() * shown.length)];
  d.style.outline = "2px solid var(--s1)"; d.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  $("#qa-quiz").textContent = "Ask me another";
};

// ---------------------------------------------------------------- section 9: book map
$("#book tbody").innerHTML = [
  ["2", "Tensors and their shapes; ReLU; gradient descent and backpropagation", "Every row of the layer table is a tensor shape. Training is 14,700 gradient steps on batches of 128."],
  ["4", "Multi-class classification: softmax output, categorical cross-entropy", "Dense(9, softmax) and the loss in section 5."],
  ["5", "Generalisation and overfitting; validation and hold-out sets; noisy labels; regularisation: dropout, weight decay", "Junk labels and the accuracy ceiling; the 70/15/15 split; Dropout 0.3; weight decay 1e-4; reading the curves in section 6."],
  ["6", "The universal workflow: understand the data, beat a baseline, scale up, regularise", "Width 16 baseline → width 32 → regularisation and augmentation (section 7)."],
  ["7", "Keras APIs: Functional model, compile, fit, callbacks", "<code>cnn_base</code> is built with the Functional API; <code>compile</code> with AdamW and cross-entropy."],
  ["8", "The convolution operation, padding, strides, max pooling, feature-map pyramid; data augmentation; dropout in convnets", "The whole of sections 2 to 4. Our augmentation applies the same idea to the digit behind the spectrum."],
  ["9", "Architecture patterns: batch normalisation, where to put it, why the conv has no bias; global average pooling; ablation studies", "Conv → BatchNorm → ReLU with <code>use_bias=False</code>; the Flatten against average-pooling test; changing one thing at a time."],
  ["10", "Visualising intermediate activations and filters", "Section 3 is that visualisation, live for any image."],
  ["18", "Getting the most out of a model: ensembling, tuning", "Three seeds per setting; ensembling as the next step."],
  ["–", "Outside the book: label smoothing (Szegedy et al., 2016), AdamW and cosine decay (Loshchilov &amp; Hutter, 2017, 2019), elastic deformation (Simard et al., 2003), phase retrieval (Fienup, 1982)", "Label smoothing 0.05, the optimiser and schedule, and the source-domain augmentation."],
].map(r => `<tr><td class="l" style="white-space:nowrap">${r[0] === "–" ? "–" : "ch. " + r[0]}</td><td class="l">${r[1]}</td><td class="l mut">${r[2]}</td></tr>`).join("");

// ---------------------------------------------------------------- start, then check the engine against Keras
pickSample(DATA.samples.findIndex(s => !s.junk && CL[s.y] === "c"));
(function strongestFilter() {
  const d = act(C1.relu).data; let best = 0, bs = -1;
  for (let f = 0; f < C1.L.cout; f++) { let t = 0; for (let i = 0; i < 1024; i++) t += d[f * 1024 + i]; if (t > bs) { bs = t; best = f; } }
  S.filter = best; S.win = [13, 18];
  $$("#kstrip button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.f === best));
  drawConv(); drawBN();
})();
(function selfCheck() {
  let i = 0, same = 0, worst = 0; const times = [];
  const done = () => {
    times.sort((a, b) => a - b);
    const msg = `Check at load: this page gives the same top class as Keras on ${same} of ${DATA.samples.length} sample images; the largest difference in any probability is ${worst.toFixed(5)}. Median forward pass ${times[times.length >> 1].toFixed(0)} ms.`;
    $("#f-test").textContent = msg + " "; const q = $("#qa-selftest"); if (q) q.textContent = msg;
    window.__check = { same, worst, n: DATA.samples.length };
    if (location.hash === "#selftest") runSelfTest();
  };
  const chunk = () => {
    for (let n = 0; n < 4 && i < DATA.samples.length; n++, i++) {
      const out = Engine.forward(net, sampleImage(i)), s = DATA.samples[i];
      times.push(out.ms); if (argmax(out.probs) === argmax(s.p)) same++;
      s.p.forEach((p, k) => { worst = Math.max(worst, Math.abs(p - out.probs[k])); });
    }
    if (i < DATA.samples.length) setTimeout(chunk, 30); else done();
  };
  setTimeout(chunk, 400);
})();
// Open with #view=head or #view=draw to start on that view (used for screenshots).
if (location.hash === "#view=head") setStage(STAGES.length - 1);
if (location.hash === "#view=draw") {
  [[[0.3, 0.25], [0.5, 0.2], [0.68, 0.3], [0.6, 0.45], [0.45, 0.5], [0.62, 0.55], [0.7, 0.7], [0.5, 0.8], [0.3, 0.75]]].forEach(s => strokes.push(s));
  drawPad(); $("#tab-draw").click(); setStage(3);
}
// #view=inside-<block index in the diagram>-<block>[-s]: open a conv stage (used for screenshots).
const hv = /^#view=inside-(\d)-(\d)(-s)?$/.exec(location.hash);
if (hv) { openVol(+hv[1], +hv[2]); if (hv[3]) { IN.sub = [IN.cell[0] - 1, IN.cell[1] + 1]; drawInside(); } }
// Headless test (open with #selftest): draws simple shapes on the pad and reports what the network says.
function runSelfTest() {
  const shapes = {
    zero: [Array.from({ length: 41 }, (_, i) => [0.5 + 0.2 * Math.cos(i / 40 * 2 * Math.PI), 0.5 + 0.32 * Math.sin(i / 40 * 2 * Math.PI)])],
    seven: [[[0.3, 0.2], [0.7, 0.2], [0.45, 0.8]]],
    four: [[[0.6, 0.8], [0.6, 0.2], [0.3, 0.6], [0.75, 0.6]]],
  };
  const res = { check: window.__check };
  for (const name in shapes) {
    strokes.length = 0; shapes[name].forEach(s => strokes.push(s)); drawPad(); runDrawing();
    res[name] = { says: CL[argmax(S.out.probs)], digit: DG[CL[argmax(S.out.probs)]], p: +S.out.probs[argmax(S.out.probs)].toFixed(3) };
  }
  res.inside = [];
  for (const vi of [1, 3, 5]) for (let b = 0; b < stageOf(vi).blocks.length; b++) {
    openVol(vi, b);
    for (const cell of [[0, 0], [stageOf(vi).H - 1, 0], IN.cell.slice()]) { IN.cell = cell; IN.picked = true; if (IN.panels.length >= 3) { const m = IN.panels[IN.panels.length - 2].main; IN.sub = [Math.max(0, m.r), Math.max(0, m.c)]; } drawInside(); }
    res.inside.push(IN.panels.map(p => p.main.n).join(">"));
  }
  closeInside();
  for (let s = 0; s < STAGES.length; s++) { setStage(s); for (const sub of ["conv", "bn", "relu"]) { S.sub = sub; renderStage(false); } }
  const pre = document.createElement("pre"); pre.id = "selftest"; pre.textContent = JSON.stringify(res); document.body.appendChild(pre);
}
