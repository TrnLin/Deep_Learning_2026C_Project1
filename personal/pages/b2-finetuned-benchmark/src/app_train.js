// ---------------------------------------------------------------- 5 train vs validation (appended after app.js)
const TV = DATA.tv, CV = DATA.curves;

// line chart with a hover crosshair; series = [{name, color, dash, pts: [[x, y], ...]}]
function lineChart(el, { series, title, yfmt = v => v.toFixed(2), ylo, yhi, xlabel = "epoch", note }) {
  el.innerHTML = "";
  // a fixed range drops points outside it (e.g. the 11% of epoch 1) so the interesting part is readable
  series = series.map(s => ({ ...s, pts: s.pts.filter(p => (ylo === undefined || p[1] >= ylo) && (yhi === undefined || p[1] <= yhi)) }))
    .filter(s => s.pts.length);
  const W = 340, H = 220, L = 46, R = 10, T = 8, B = 30;
  const xs = [...new Set(series.flatMap(s => s.pts.map(p => p[0])))].sort((a, b) => a - b);
  const ys = series.flatMap(s => s.pts.map(p => p[1]));
  let lo = ylo ?? Math.min(...ys), hi = yhi ?? Math.max(...ys);
  const pad = (hi - lo) * 0.06 || 0.01; if (ylo === undefined) lo -= pad; if (yhi === undefined) hi += pad;
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const X = v => L + (W - L - R) * (v - x0) / (x1 - x0 || 1), Y = v => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const t = document.createElement("div"); t.className = "title"; t.textContent = title; el.appendChild(t);
  const key = document.createElement("div"); key.className = "key";
  key.innerHTML = series.map(s => `<span><i style="border-color:${s.color};${s.dash ? "border-top-style:dashed" : ""}"></i>${s.name}</span>`).join("");
  el.appendChild(key);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title }, el);
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4;
    svgEl("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: "gridl" }, svg);
    svgText(svg, L - 5, Y(v) + 4, yfmt(v), { "text-anchor": "end" });
  }
  const ticks = x1 - x0 > 50 ? [0, 25, 50, 75, 100] : x1 - x0 > 10 ? [0, 3, 6, 9, 12] : xs;
  ticks.filter(v => v >= x0 && v <= x1).forEach(v => svgText(svg, X(v), H - B + 14, v, { "text-anchor": "middle" }));
  svgText(svg, (L + W - R) / 2, H - 3, xlabel, { "text-anchor": "middle" });
  series.forEach(s => {
    const path = svgEl("path", { d: s.pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(""), class: "ln",
      stroke: s.color, "stroke-dasharray": s.dash ? "4 3" : "", fill: "none" }, svg);
    const last = s.pts[s.pts.length - 1];
    svgEl("circle", { cx: X(last[0]), cy: Y(last[1]), r: 3, fill: s.color }, svg);
  });
  const cross = svgEl("line", { y1: T, y2: H - B, stroke: "var(--fg2)", "stroke-width": 1, opacity: 0 }, svg);
  const hit = svgEl("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
  hit.addEventListener("mousemove", e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const xv = xs.reduce((a, b) => Math.abs(X(b) - px) < Math.abs(X(a) - px) ? b : a);
    cross.setAttribute("x1", X(xv)); cross.setAttribute("x2", X(xv)); cross.setAttribute("opacity", 0.6);
    const rows = series.map(s => { const p = s.pts.find(q => q[0] === xv); return p ? `<span style="color:${s.color}">●</span> ${s.name}: <b>${yfmt(p[1])}</b>` : ""; }).filter(Boolean);
    showTip(`<b>${xlabel} ${xv}</b><br>${rows.join("<br>")}`, e);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("opacity", 0); hideTip(); });
}

// ---- data funnel
(function funnel() {
  const nTr = TV.n_train, nj = TV.ft19.train.nj.n, junkTr = TV.ft19.train.junk.n;
  const reader = (CV.ft && CV.ft.n_train) || (CV.stages && CV.stages.n.stage2_train) || 18653;
  const guess = CV.stages ? CV.stages.n.stage1_train : null;
  const rows = [
    { name: "Training part", n: nTr, sub: `${fmt(nj)} non-junk + ${fmt(junkTr)} junk`, junk: junkTr, color: "var(--fg2)" },
    guess && { name: "Stage 1 · Guesser", n: guess, sub: "recovered digits whose rebuild fits their spectrum; redrawn in every batch", color: "var(--k-plain)" },
    { name: "Stage 2 · Reader", n: reader, sub: "non-junk, not thin · each epoch 75% fresh redraws (fake fit score) + 25% real Fixer output", color: "var(--k-conv)" },
    { name: "Reader fine-tune", n: reader, sub: "same images · each epoch: the original or one of 2 fixed redraws, always through the real Fixer", color: "var(--s1)" },
    { name: "Validation part", n: TV.n_val, sub: `${fmt(TV.ft19.val.nj.n)} non-junk + ${fmt(TV.ft19.val.junk.n)} junk · never trained on`, junk: TV.ft19.val.junk.n, color: "var(--s2)" },
  ].filter(Boolean);
  $("#funnel").innerHTML = rows.map(r => {
    const w = 100 * r.n / nTr, jw = r.junk ? 100 * r.junk / r.n : 0;
    return `<div class="fn"><div class="fn-h"><b>${r.name}</b><span>${fmt(r.n)} images</span></div>` +
      `<div class="fn-bar"><div class="fn-fill" style="width:0;background:${r.color}" data-w="${w}">${jw ? `<i style="width:${jw}%"></i>` : ""}</div></div>` +
      `<div class="fn-s">${r.sub}</div></div>`;
  }).join("");
  later(() => $$("#funnel .fn-fill").forEach(f => { f.style.width = f.dataset.w + "%"; }));
})();

// ---- dumbbells: training vs validation per model
(function dumbbells() {
  const models = [["ft19", "B2 fine-tuned · seed 19 ★", "var(--s1)"], ["ft20", "B2 fine-tuned · seed 20", "var(--s1)"], ["ft21", "B2 fine-tuned · seed 21", "var(--s1)"],
    ["old19", "B2 before fine-tune · 19", "var(--k-plain)"], ["cnn", "submitted CNN · 19", "var(--s2)"]];
  const modes = {
    nj: { get: (m, p) => TV[m][p].nj.acc, lo: 0.94, hi: 1.0, fmt: v => pct(v), gap: (tr, va) => `${sgn(100 * (va - tr))} pt`, ticks: [0.94, 0.96, 0.98] },
    all: { get: (m, p) => TV[m][p].all.acc, lo: 0.86, hi: 0.92, fmt: v => pct(v), gap: (tr, va) => `${sgn(100 * (va - tr))} pt`, ticks: [0.86, 0.88, 0.9] },
    ce: { get: (m, p) => TV[m][p].nj.ce, lo: 0, hi: 0.2, fmt: v => v.toFixed(3), gap: (tr, va) => `×${(va / tr).toFixed(1)}`, ticks: [0, 0.05, 0.1, 0.15] },
  };
  function render(k) {
    const md = modes[k], X = v => 100 * Math.max(0, Math.min(1, (v - md.lo) / (md.hi - md.lo)));
    $("#tv").innerHTML = models.map(([m, name, col]) => {
      const tr = md.get(m, "train"), va = md.get(m, "val"), a = Math.min(X(tr), X(va)), b = Math.max(X(tr), X(va));
      return `<div class="sr tvr" data-m="${m}"><span class="nm">${name}</span><div class="trk"><div class="ln" style="left:${a}%;width:${b - a}%;background:${col};opacity:.45;height:3px"></div>` +
        `<div class="d o" style="left:${X(tr)}%;border-color:${col}"></div><div class="d" style="left:${X(va)}%;background:${col}"></div></div>` +
        `<span class="vv">${md.fmt(tr)} → <b>${md.fmt(va)}</b></span></div>`;
    }).join("") + `<div class="srax"><span></span><div>${md.ticks.map(v => `<span style="left:${X(v)}%">${md.fmt(v).replace(/\.00%$/, "%")}</span>`).join("")}</div><span>train → val</span></div>`;
    $$("#tv .tvr").forEach(r => {
      const m = r.dataset.m, tr = md.get(m, "train"), va = md.get(m, "val"), T = TV[m];
      tipOn(r, `<b>${models.find(x => x[0] === m)[1]}</b><br>training: ${md.fmt(tr)} <span class="n">(${fmt(T.train.nj.correct)} / ${fmt(T.train.nj.n)} non-junk)</span><br>` +
        `validation: ${md.fmt(va)} <span class="n">(${fmt(T.val.nj.correct)} / ${fmt(T.val.nj.n)})</span><br>gap: ${md.gap(tr, va)}`);
    });
    const g = m => 100 * (TV[m].train.nj.acc - TV[m].val.nj.acc);
    const gb = mean(["ft19", "ft20", "ft21"].map(g));
    $("#tvnote").innerHTML = k === "ce"
      ? `Loss on validation is about ${(TV.ft19.val.nj.ce / TV.ft19.train.nj.ce).toFixed(1)}× the training loss for B2 and ${(TV.cnn.val.nj.ce / TV.cnn.train.nj.ce).toFixed(1)}× for the CNN, but B2's validation loss (${TV.ft19.val.nj.ce.toFixed(3)}) is still lower than the CNN's (${TV.cnn.val.nj.ce.toFixed(3)}).`
      : k === "all"
      ? `On all images both models sit near 90% on training and 88% on validation: about 10% of each part is junk, which no model learns (B2 gets ${pct(TV.ft19.train.junk.acc, 1)} of training junk right, close to the 11% of guessing).`
      : `Non-junk gap: B2 fine-tuned <b>${gb.toFixed(2)} pt</b> on average (seeds 19–21), the submitted CNN <b>${g("cnn").toFixed(2)} pt</b>. B2 fits its training images better (${pct(TV.ft19.train.nj.acc)} vs ${pct(TV.cnn.train.nj.acc)}) and generalises by the same margin, so the extra fit is not memorisation. ` +
        `The fine-tune left the training fit unchanged (${pct(TV.old19.train.nj.acc)} → ${pct(TV.ft19.train.nj.acc)}): it changed how the Reader reads real Fixer output, not how much it memorises.`;
  }
  seg($("#tvm"), render); render("nj");
})();

// ---- per-letter gap
(function perLetter() {
  const b = TV.ft19, c = TV.cnn, maxGap = 0.12;
  const bar = (g, col) => `<span class="gapb"><span class="trk"><i style="width:${100 * Math.min(1, Math.max(0, g) / maxGap)}%;background:${col}"></i></span><span>${sgn(100 * g, 1)}</span></span>`;
  const rows = CL.map((k, i) => ({ cls: k === "f" || k === "k" ? "hl" : "", cells: [`<b>${k}</b>`,
    pct(b.train.recall_nj[i], 1), pct(b.val.recall_nj[i], 1), bar(b.train.recall_nj[i] - b.val.recall_nj[i], "var(--s1)"),
    pct(c.train.recall_nj[i], 1), pct(c.val.recall_nj[i], 1), bar(c.train.recall_nj[i] - c.val.recall_nj[i], "var(--s2)")] }));
  table($("#tvclass"), ["", "B2 train", "B2 val", "B2 gap (pt)", "CNN train", "CNN val", "CNN gap (pt)"], rows,
    { hcls: ["l", "sep", "", "", "sep", "", ""], ccls: ["l", "sep", "", "", "sep", "", ""] });
  $("#tvclass").classList.add("nw");
  const gi = CL.map((k, i) => b.train.recall_nj[i] - b.val.recall_nj[i]);
  const worst = CL.map((k, i) => [k, gi[i]]).sort((x, y) => y[1] - x[1]).slice(0, 2);
  $("#tvcnote").innerHTML = `The gap is concentrated in <b>${worst.map(w => w[0]).join("</b> and <b>")}</b> (${worst.map(w => sgn(100 * w[1], 1)).join(", ")} pt): the model nearly memorises the training f's and k's ` +
    `(${pct(b.train.recall_nj[5], 1)} and ${pct(b.train.recall_nj[8], 1)}) but gets ${pct(b.val.recall_nj[5], 1)} and ${pct(b.val.recall_nj[8], 1)} on new ones. ` +
    `The other letters lose ${(100 * Math.min(...gi.filter((_, i) => i !== 5 && i !== 8))).toFixed(1)}–${(100 * Math.max(...gi.filter((_, i) => i !== 5 && i !== 8))).toFixed(1)} points. ` +
    `The CNN shows the same pattern with a smaller f gap, because it fits its training f's less tightly (${pct(c.train.recall_nj[5], 1)}).`;
})();

// ---- learning curves
(function curves() {
  const S = CV.stages, F = CV.ft, C = CV.cnn;
  const P = v => (100 * v).toFixed(1) + "%";
  const views = {
    s2: () => {
      if (!S) return null;
      const r = S.stage2, e = r.map(x => x.epoch);
      const fin = r[r.length - 1];
      const best = r.reduce((a, b) => b.val_ce_nj < a.val_ce_nj ? b : a), peak = r.reduce((a, b) => b.val_acc_nj > a.val_acc_nj ? b : a);
      return { a: { title: "Accuracy", yfmt: P, ylo: 0.9, yhi: 1.0, series: [
        { name: "training images (real Fixer output)", color: "var(--s1)", pts: r.map(x => [x.epoch, x.train_acc]) },
        { name: "validation, non-junk", color: "var(--s2)", pts: r.map(x => [x.epoch, x.val_acc_nj]) },
        { name: "training batches (augmented, soft targets)", color: "var(--fg2)", dash: true, pts: r.map(x => [x.epoch, x.accuracy]) }] },
        b: { title: "Loss (cross-entropy)", yfmt: v => v.toFixed(2), ylo: 0, yhi: 0.5, series: [
        { name: "training images", color: "var(--s1)", pts: r.map(x => [x.epoch, x.train_ce]) },
        { name: "validation, non-junk", color: "var(--s2)", pts: r.map(x => [x.epoch, x.val_ce_nj]) },
        { name: "training batches (soft targets)", color: "var(--fg2)", dash: true, pts: r.map(x => [x.epoch, x.loss]) }] },
        note: `Reader, 100 epochs, Guesser frozen. Final epoch: training images ${P(fin.train_acc)}, validation non-junk ${P(fin.val_acc_nj)} (all ${P(fin.val_acc)}). ` +
          `Validation accuracy levels off and does not fall (peak ${P(peak.val_acc_nj)} at epoch ${peak.epoch}, ${P(fin.val_acc_nj)} at the end). ` +
          `Validation <i>loss</i> is lowest at epoch ${best.epoch} (${best.val_ce_nj.toFixed(3)}) and ends at ${fin.val_ce_nj.toFixed(3)} while training loss keeps falling to ${fin.train_ce.toFixed(3)}: ` +
          `the late epochs make the Reader slightly over-confident on images it gets wrong, without costing accuracy. Stopping early would not have raised the score. ` +
          `The dashed batch curves sit lower because those batches are mostly fresh, distorted redraws scored against soft targets (55% label + 45% teachers), which no model can match exactly. ` +
          `The training-image accuracy uses the real training spectra, but the Reader is trained on non-junk, non-thin images only (${fmt(S.n.stage2_train)}).` };
    },
    ft: () => {
      if (!F) return null;
      const r = F.log, f0 = r[0], f1 = r[r.length - 1];
      return { a: { title: "Accuracy", yfmt: P, ylo: 0.75, yhi: 1.0, series: [
        { name: "training images", color: "var(--s1)", pts: r.map(x => [x.epoch, x.train_acc]) },
        { name: "validation, non-junk", color: "var(--s2)", pts: r.map(x => [x.epoch, x.val_acc_nj]) },
        { name: "noisy spectra (σ 0.05)", color: "var(--s3)", pts: r.map(x => [x.epoch, x.noisy_acc]) }] },
        b: { title: "Loss (cross-entropy)", yfmt: v => v.toFixed(3), series: [
        { name: "training images", color: "var(--s1)", pts: r.map(x => [x.epoch, x.train_ce]) },
        { name: "validation, non-junk", color: "var(--s2)", pts: r.map(x => [x.epoch, x.val_ce_nj]) },
        { name: "training batches (soft targets)", color: "var(--fg2)", dash: true, pts: r.filter(x => x.train_soft_loss !== null).map(x => [x.epoch, x.train_soft_loss]) }] },
        note: `Epoch 0 is the checkpoint before the fine-tune. Over 12 epochs: training images ${P(f0.train_acc)} → ${P(f1.train_acc)}, validation non-junk ${P(f0.val_acc_nj)} → ${P(f1.val_acc_nj)}, ` +
          `noisy spectra ${P(f0.noisy_acc)} → ${P(f1.noisy_acc)}. The fine-tune barely moves training or ordinary validation accuracy; what it changes is the noisy set, ` +
          `which is the shift it was designed for. This re-run was not saved; it reproduces the recipe of the exported file.` };
    },
    s1: () => {
      if (!S) return null;
      const r = S.stage1.filter(x => x.fit_err_val !== undefined), fin = r[r.length - 1];
      return { a: { title: "Fixer fit error after HIO (median, lower is better)", yfmt: v => v.toFixed(4), ylo: 0.003, yhi: 0.0075, series: [
        { name: "training spectra", color: "var(--s1)", pts: r.map(x => [x.epoch, x.fit_err_train]) },
        { name: "validation spectra", color: "var(--s2)", pts: r.map(x => [x.epoch, x.fit_err_val]) }] },
        b: { title: "Error of the predicted scale M (mean abs.)", yfmt: v => v.toFixed(3), ylo: 0, series: [
        { name: "training spectra", color: "var(--s1)", pts: r.map(x => [x.epoch, x.m_mae_train]) },
        { name: "validation spectra", color: "var(--s2)", pts: r.map(x => [x.epoch, x.m_mae_val]) },
        { name: "training batches (augmented)", color: "var(--fg2)", dash: true, pts: S.stage1.map(x => [x.epoch, x.m_mae]) }] },
        note: `The Guesser has no accuracy of its own: its job is a good starting drawing and scale M for the Fixer. ` +
          `After 100 epochs the median fit error is ${fin.fit_err_train.toFixed(4)} on training spectra and ${fin.fit_err_val.toFixed(4)} on validation spectra, and the M error ${fin.m_mae_train.toFixed(3)} vs ${fin.m_mae_val.toFixed(3)}: ` +
          `the Guesser works as well on new spectra as on the ones it trained on. Training spectra here are a fixed sample of 4,500 of the ${fmt(S.n.stage1_train)} it trained on.` };
    },
    cnn: () => {
      if (!C) return null;
      const e = C.accuracy.map((_, i) => i + 1);
      return { a: { title: "Accuracy", yfmt: P, ylo: 0.5, yhi: 1.0, series: [
        { name: "training batches (source-augmented)", color: "var(--fg2)", dash: true, pts: e.map((x, i) => [x, C.accuracy[i]]) },
        { name: "validation, all images", color: "var(--s2)", pts: e.map((x, i) => [x, C.val_accuracy[i]]).filter(p => p[1] >= 0.5) }] },
        b: { title: "Loss", yfmt: v => v.toFixed(2), ylo: 0, yhi: 1.5, series: [
        { name: "training batches", color: "var(--fg2)", dash: true, pts: e.map((x, i) => [x, Math.min(1.5, C.loss[i])]) },
        { name: "validation, all images", color: "var(--s2)", pts: e.map((x, i) => [x, Math.min(1.5, C.val_loss[i])]) }] },
        note: `The submitted CNN's own Keras history (run 20261120-172448, seed 19), for comparison. Its training curve is measured on augmented batches, not on the clean training spectra, ` +
          `and its validation curve includes junk, so the two are not on the same footing as the B2 curves. Measured the same way as B2: training non-junk ${pct(TV.cnn.train.nj.acc)}, validation non-junk ${pct(TV.cnn.val.nj.acc)}. ` +
          `Early validation epochs below 50% are cut off (BatchNorm statistics settle in the first epochs).` };
    },
  };
  function render(k) {
    const v = views[k]();
    if (!v) { $("#lc1").innerHTML = `<p class="mut small">This curve is not available yet.</p>`; $("#lc2").innerHTML = ""; $("#lcnote").textContent = ""; return; }
    lineChart($("#lc1"), v.a); lineChart($("#lc2"), v.b); $("#lcnote").innerHTML = v.note;
  }
  seg($("#lcset"), render); render("s2");
})();
