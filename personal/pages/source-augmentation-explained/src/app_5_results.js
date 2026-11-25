// ---------------------------------------------------------------- section 6: results
const RG = DATA.regimes, CV = DATA.cv, f2 = v => v.toFixed(2);
const gainNone = RG.source.mean_all - RG.none.mean_all, gainRot = RG.source.mean_all - RG.rotation.mean_all;
$("#t-acc").textContent = f2(RG.source.mean_all) + "%"; $("#t-none").textContent = f2(RG.none.mean_all) + "%";
$("#t-gain").textContent = sg(gainNone, 2); $("#t-gain2").textContent = sg(gainRot, 2);

let rgWhich = "all";
function regimesChart() {
  const key = rgWhich, mean = r => (key === "all" ? r.mean_all : r.mean_nonjunk), [lo, hi] = key === "all" ? [84.5, 88] : [93.5, 96.5];
  const W = 700, L = 230, Rm = 110, T = 6, rowH = 38, pw = W - L - Rm, X = v => L + (v - lo) / (hi - lo) * pw, bottom = T + 3 * rowH;
  let h = "";
  for (let t = Math.ceil(lo); t <= hi; t++) h += `<line class="gridl" x1="${X(t)}" y1="${T}" x2="${X(t)}" y2="${bottom}"/><text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${t}%</text>`;
  REGS.forEach((name, i) => {
    const r = RG[name], vals = r[key], y = T + i * rowH + rowH / 2, d = i ? mean(r) - mean(RG[REGS[i - 1]]) : null;
    h += `<g class="row" data-k="${name}"><rect class="hl" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" rx="4"/>
      <text x="${L - 14}" y="${y + 4}" text-anchor="end" style="fill:var(--fg);font-size:12.5px${name === "source" ? ";font-weight:650" : ""}">${REG[name].name}</text>
      <line x1="${X(Math.min(...vals))}" x2="${X(Math.max(...vals))}" y1="${y}" y2="${y}" stroke="${REG[name].color}" stroke-width="1.5" opacity=".6"/>
      ${vals.map(v => `<circle cx="${X(v)}" cy="${y}" r="3.5" fill="${REG[name].color}" opacity=".55"/>`).join("")}
      <circle cx="${X(mean(r))}" cy="${y}" r="6" fill="${REG[name].color}" stroke="var(--cardc)" stroke-width="2"/>
      <text x="${X(Math.max(...vals)) + 12}" y="${y + 4}" class="mono" style="fill:var(--fg);font-size:12.5px">${f2(mean(r))}${d != null ? `<tspan style="fill:var(--fg2)">  ${sg(d, 2)}</tspan>` : ""}</text></g>`;
  });
  const svg = $("#ch-regimes"); svg.innerHTML = h;
  $$("g.row", svg).forEach(g => {
    const r = RG[g.dataset.k];
    g.onmousemove = e => showTip(`<b>${REG[g.dataset.k].name}</b><br>${r.seeds.map((s, j) => `seed ${s}: ${f2(r[key][j])}%`).join("<br>")}<br><span class="n">mean ${f2(mean(r))}%</span>`, e);
    g.onmouseleave = hideTip;
  });
  $("#rg-note").innerHTML = key === "all"
    ? `Large dot = mean, small dots = seeds 19, 20, 21. Source-domain augmentation is ${sg(gainNone, 2)} points above no augmentation (95% interval +0.56 to +2.77) and ${sg(gainRot, 2)} above rotating the spectrum (−0.10 to +1.67). With only three seeds the second interval still touches zero, which is why the result was checked again below.`
    : `About ${pct(1 - R.n_val_nonjunk / R.n_val, 0)} of the validation images are junk (the digit 1 with random labels) that no model can get right. On the other ${fmt(R.n_val_nonjunk)} images the gain over rotation is +0.81 points (95% interval +0.21 to +1.41). Counted as mistakes of the seed-19 models: ${DATA.errors.none} → ${DATA.errors.rotation} → ${DATA.errors.source}.`;
}
seg($("#rg-which"), v => { rgWhich = v; regimesChart(); });
regimesChart();

(function cvChart() {
  const W = 340, Hh = 220, L = 40, Rm = 14, T = 18, B = 40, pw = W - L - Rm, ph = Hh - T - B, lo = 84, hi = 88;
  const X = i => L + (i + 0.5) / 3 * pw, Y = v => T + ph - (v - lo) / (hi - lo) * ph;
  let h = "";
  for (let t = lo; t <= hi; t++) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${t}%</text>`;
  ["none", "rotation", "source"].forEach((k, i) => { h += `<text x="${X(i)}" y="${Hh - 22}" text-anchor="middle" style="fill:var(--fg)">${k === "none" ? "none" : k === "rotation" ? "rotation" : "source-domain"}</text><text x="${X(i)}" y="${Hh - 8}" text-anchor="middle" class="mono">${f2(CV[k].pooled)}%</text>`; });
  for (let f = 0; f < 3; f++) {
    h += `<path class="ln" stroke="var(--fg2)" style="stroke-width:1.2;opacity:.6" d="${path(REGS.map((k, i) => [X(i), Y(CV[k].all[f])]))}"/>`;
    REGS.forEach((k, i) => { h += `<circle data-f="${f}" data-k="${k}" cx="${X(i)}" cy="${Y(CV[k].all[f])}" r="3.5" fill="${REG[k].color}" opacity=".7"/>`; });
  }
  h += `<path class="ln" stroke="var(--fg)" d="${path(REGS.map((k, i) => [X(i), Y(CV[k].pooled)]))}"/>`;
  REGS.forEach((k, i) => { h += `<circle data-k="${k}" cx="${X(i)}" cy="${Y(CV[k].pooled)}" r="6" fill="${REG[k].color}" stroke="var(--cardc)" stroke-width="2"/>`; });
  const svg = $("#ch-cv"); svg.innerHTML = h;
  svg.onmousemove = e => {
    const c = e.target.closest("circle"); if (!c) return hideTip();
    const k = c.dataset.k;
    showTip(c.dataset.f != null ? `<b>fold ${+c.dataset.f + 1}</b>, ${REG[k].name}<br>${f2(CV[k].all[+c.dataset.f])}% of 8,500 images` : `<b>all three folds</b>, ${REG[k].name}<br>${f2(CV[k].pooled)}% of 25,500 images<br><span class="n">non-junk: ${f2(CV[k].pooled_nonjunk)}%</span>`, e);
  };
  svg.onmouseleave = hideTip;
  $("#cv-note").innerHTML = `All 25,500 development images, split three ways; each third is validation once (thin lines = folds, thick = together). The junk detector and the network are fitted again in every fold.
    Source − rotation: +${f2(CV.source.pooled - CV.rotation.pooled)} points (95% interval +0.04 to +1.47), <b>up in every fold</b>. Source − none: +${f2(CV.source.pooled - CV.none.pooled)} (+1.56 to +2.44).`;
})();

(function classChart() {
  const W = 340, Hh = 250, L = 46, Rm = 44, T = 6, rowH = 24, pw = W - L - Rm, lo = 85, hi = 100, X = v => L + (v - lo) / (hi - lo) * pw, bottom = T + CL.length * rowH;
  let h = "";
  for (const t of [85, 90, 95, 100]) h += `<line class="gridl" x1="${X(t)}" y1="${T}" x2="${X(t)}" y2="${bottom}"/><text x="${X(t)}" y="${bottom + 15}" text-anchor="middle">${t}%</text>`;
  CL.forEach((c, i) => {
    const y = T + i * rowH + rowH / 2, a = CV.none.recall[c], m = CV.rotation.recall[c], b = CV.source.recall[c];
    h += `<g class="row" data-c="${c}"><rect class="hl" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" rx="3"/>
      <text x="${L - 8}" y="${y + 4}" text-anchor="end" style="fill:var(--fg)">${c} · ${DG[c]}</text>
      <line x1="${X(a)}" x2="${X(b)}" y1="${y}" y2="${y}" stroke="var(--fg2)" stroke-width="1.5"/>
      <circle cx="${X(a)}" cy="${y}" r="4" fill="${REG.none.color}"/><circle cx="${X(m)}" cy="${y}" r="3" fill="${REG.rotation.color}"/>
      <circle cx="${X(b)}" cy="${y}" r="5" fill="${REG.source.color}" stroke="var(--cardc)" stroke-width="1.5"/>
      <text x="${W - 4}" y="${y + 4}" text-anchor="end" class="mono" style="fill:var(--fg)">${sg(b - a, 1)}</text></g>`;
  });
  const svg = $("#ch-class"); svg.innerHTML = h;
  $$("g.row", svg).forEach(g => {
    const c = g.dataset.c;
    g.onmousemove = e => showTip(`<b>class ${c} (digit ${DG[c]})</b><br>` + REGS.map(k => `${REG[k].name}: ${f2(CV[k].recall[c])}%`).join("<br>"), e);
    g.onmouseleave = hideTip;
  });
  $("#class-key").innerHTML = keyHTML(REGS.map(k => [REG[k].color, k === "none" ? "none" : k === "rotation" ? "rotation" : "source"]));
  const gains = CL.map(c => [c, CV.source.recall[c] - CV.none.recall[c]]).sort((a, b) => b[1] - a[1]);
  $("#class-note").innerHTML = `Share of each class found (mean of the three folds, junk left out). The largest gains: ${gains.slice(0, 3).map(([c, d]) => `${c} (digit ${DG[c]}) ${sg(d, 1)}`).join(", ")}.
    The classes f and k (6 and 9) gain too but stay the weakest, at ${f2(CV.source.recall.f)}% and ${f2(CV.source.recall.k)}%.`;
})();

(function pilots() {
  const P = DATA.pilots, W = 700, L = 250, Rm = 150, T = 6, rowH = 34, pw = W - L - Rm, lo = 85, hi = 88, X = v => L + (v - lo) / (hi - lo) * pw, bottom = T + P.length * rowH;
  let h = "";
  for (let t = lo; t <= hi; t++) h += `<line class="gridl" x1="${X(t)}" y1="${T}" x2="${X(t)}" y2="${bottom}"/><text x="${X(t)}" y="${bottom + 16}" text-anchor="middle">${t}%</text>`;
  P.forEach((p, i) => {
    const y = T + i * rowH + rowH / 2, on = p.note === "adopted", color = i === 0 ? REG.none.color : i === 1 ? REG.rotation.color : REG.source.color;
    h += `<g class="row" data-i="${i}"><rect class="hl" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" rx="4"/>
      <text x="${L - 14}" y="${y + 4}" text-anchor="end" style="fill:var(--fg);font-size:12.5px${on ? ";font-weight:650" : ""}">${p.label}</text>
      <line x1="${X(lo)}" x2="${X(p.all)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="1.5" opacity=".35"/>
      <circle cx="${X(p.all)}" cy="${y}" r="${on ? 7 : 5}" fill="${color}" stroke="var(--cardc)" stroke-width="2"/>
      <text x="${X(p.all) + 12}" y="${y + 4}" class="mono" style="fill:var(--fg);font-size:12.5px">${f2(p.all)}${p.note ? `<tspan style="fill:var(--fg2);font-family:var(--sans)">  ${p.note}</tspan>` : ""}</text></g>`;
  });
  const svg = $("#ch-pilots"); svg.innerHTML = h;
  $$("g.row", svg).forEach(g => {
    const p = P[+g.dataset.i];
    g.onmousemove = e => showTip(`<b>${p.label}</b><br>all validation images: ${f2(p.all)}%<br>without junk: ${f2(p.nonjunk)}%<br><span class="n">seed 19, one run</span>`, e);
    g.onmouseleave = hideTip;
  });
  const v = l => P.find(p => p.label.startsWith(l)).all;
  $("#pilot-note").innerHTML = `One run each, seed 19, everything else equal. Turning the digit alone (${f2(v("turn the digit"))}) is already a little better than rotating the spectrum (${f2(v("rotate the spectrum"))}), because the result is an exact spectrum and not an interpolated one.
    Adding slant, size and stretch gives ${f2(v("turn, slant"))}, and the bend ${f2(v("+ bend"))}. Going further did not help: stroke thickness ${f2(v("+ stroke"))}, a stronger bend ${f2(v("bend up to 2"))}, wider ranges ${f2(v("all ranges"))}.
    Seeds of one setting differ by up to about 0.4 points, so the small differences at the bottom are not certain. Only the adopted setting was repeated with three seeds.`;
})();

(function robust() {
  const G = DATA.robust.filter(c => c.family === "geometry"), W = 700, Hh = 260, L = 44, Rm = 150, T = 12, B = 38, pw = W - L - Rm, ph = Hh - T - B, lo = 50, hi = 100;
  const X = l => L + l / 3 * pw, Y = v => T + ph - (v - lo) / (hi - lo) * ph;
  let h = `<rect class="band" x="${X(0)}" y="${T}" width="${X(1) - X(0)}" height="${ph}"/><text x="${X(0.5)}" y="${T + ph - 8}" text-anchor="middle">inside the training range</text>`;
  for (const t of [50, 60, 70, 80, 90, 100]) h += `<line class="gridl" x1="${L}" y1="${Y(t)}" x2="${L + pw}" y2="${Y(t)}"/><text x="${L - 6}" y="${Y(t) + 4}" text-anchor="end">${t}%</text>`;
  G.forEach(c => { h += `<text x="${X(c.level)}" y="${Hh - 20}" text-anchor="middle">×${c.level}</text>`; });
  h += `<text x="${L + pw / 2}" y="${Hh - 4}" text-anchor="middle">strength of the distortion (×1 = as in training)</text><line class="axisl" x1="${L}" y1="${T + ph}" x2="${L + pw}" y2="${T + ph}"/>`;
  REGS.forEach(k => {
    h += `<path class="ln" stroke="${REG[k].color}" d="${path(G.map(c => [X(c.level), Y(c[k])]))}"/>` + G.map(c => `<circle cx="${X(c.level)}" cy="${Y(c[k])}" r="3.5" fill="${REG[k].color}" stroke="var(--cardc)" stroke-width="1.5"/>`).join("");
    const end = G[G.length - 1];
    h += `<text class="dl" x="${X(3) + 10}" y="${Y(end[k]) + 4}"><tspan style="font-weight:600">${end[k].toFixed(1)}%</tspan> ${k === "source" ? "source-domain" : k === "rotation" ? "rotate spectrum" : "no augmentation"}</text>`;
  });
  h += `<g class="cross" style="display:none"><line class="axisl" y1="${T}" y2="${T + ph}"/></g>` + G.map((c, i) => `<rect class="hit" data-i="${i}" x="${X(c.level) - 22}" y="${T}" width="44" height="${ph}" fill="transparent"/>`).join("");
  const svg = $("#ch-robust"); svg.innerHTML = h;
  const cross = $(".cross", svg);
  svg.onmousemove = e => {
    const r = e.target.closest(".hit"); if (!r) { cross.style.display = "none"; return hideTip(); }
    const c = G[+r.dataset.i]; cross.style.display = ""; $("line", cross).setAttribute("x1", X(c.level)); $("line", cross).setAttribute("x2", X(c.level));
    showTip(`<b>distortion ×${c.level}</b>${c.level ? ` (turn ±${12 * c.level}°, slant ±${(0.2 * c.level).toFixed(1)}, bend up to ${c.level} px)` : " (redrawn, unchanged)"}<br>` + REGS.map(k => `${REG[k].name}: ${f2(c[k])}%`).join("<br>"), e);
  };
  svg.onmouseleave = () => { cross.style.display = "none"; hideTip(); };
  $("#robust-key").innerHTML = keyHTML(REGS.map(k => [REG[k].color, REG[k].name]));
  const at = l => G.find(c => c.level === l);
  $("#robust-note").innerHTML = `4,029 non-junk validation digits, mean of three seeds per regime. With distortions 1.5 times the training range the source-trained networks keep ${at(1.5).source.toFixed(1)}%, against ${at(1.5).rotation.toFixed(1)}% (rotation) and ${at(1.5).none.toFixed(1)}% (none). At ×2: ${at(2).source.toFixed(1)} / ${at(2).rotation.toFixed(1)} / ${at(2).none.toFixed(1)}%.
    The gap grows as the handwriting gets less like the training data. At ×3 every network is far outside what it has seen.`;
  const nice = { stroke: l => `stroke thickness ±${l}`, noise: l => `pixel noise on the digit, σ ${l}`, ink: l => `ink ${l < 1 ? "fainter" : "stronger"}, ×${l}` };
  $("#robust-table tbody").innerHTML = DATA.robust.filter(c => nice[c.family]).map(c => {
    const best = Math.max(c.none, c.rotation, c.source);
    return `<tr><td class="l">${nice[c.family](c.level)}</td>` + REGS.map(k => `<td>${c[k] === best ? "<b>" + f2(c[k]) + "</b>" : f2(c[k])}</td>`).join("") + "</tr>";
  }).join("");
})();

// ---- live stress test: the two embedded networks on one distorted digit
const ST = { k: 1.5, rng: Aug.rng(41), x: null, job: 0 };
function stressDraw() {
  const p = Aug.draw(ST.rng, FULL, ST.k), d = Aug.redraw(source(S.i), p, Aug.makeField(ST.rng)), x = Aug.spectrum(d), y = DATA.samples[S.i].y;
  paintDigit($("#st-digit"), d, base(S.i).peak); paintSpec($("#st-spec"), x);
  $("#st-verdicts").innerHTML = [["none", "Trained without augmentation"], ["source", "Trained with source-domain augmentation"]].map(([key, who]) => {
    const out = predict(NET[key], x), ok = out.k === y;
    return `<div class="who"><b>${who}</b></div><div class="track" title="how sure it is of the true digit ${DG[CL[y]]}"><div class="fill" style="width:${100 * out.p[y]}%;background:${REG[key].color}"></div></div>
      <div class="say">${pct(out.p[y], 0)} for ${DG[CL[y]]} · reads <b>${DG[CL[out.k]]}</b><span class="pill ${ok ? "ok" : "no"}">${ok ? "right" : "wrong"}</span></div>`;
  }).join("");
}
$("#st-k").oninput = e => { ST.k = +e.target.value; $("#st-kv").textContent = "×" + ST.k; stressDraw(); };
$("#st-draw").onclick = stressDraw;
$("#st-all").onclick = () => {
  const job = ++ST.job, draws = 3, total = DATA.samples.length * draws, rng = Aug.rng(97), k = ST.k, right = { none: 0, source: 0 };
  let n = 0;
  (function chunk() {
    if (job !== ST.job) return;
    for (let stop = Math.min(total, n + 3); n < stop; n++) {
      const i = Math.floor(n / draws), x = Aug.spectrum(Aug.redraw(source(i), Aug.draw(rng, FULL, k), Aug.makeField(rng)));
      for (const key of ["none", "source"]) right[key] += predict(NET[key], x).k === DATA.samples[i].y;
    }
    if (n < total) { $("#st-result").textContent = `Testing… ${n} of ${total} images`; return setTimeout(chunk, 0); }
    $("#st-result").innerHTML = `At ×${k}, ${draws} random draws for each of the 36 digits (${total} images): without augmentation <b>${right.none} right (${pct(right.none / total, 0)})</b>, with source-domain augmentation <b>${right.source} right (${pct(right.source / total, 0)})</b>.
      <span class="mut">A small sample from one seed; the chart above uses 4,029 digits and three seeds.</span>`;
  })();
};
onSample(() => { ST.job++; $("#st-result").textContent = ""; stressDraw(); });

// ---------------------------------------------------------------- section 7: limits
const FK = { i: CL.indexOf("f") * PER, turned: false, busy: false };
function fkShow() {
  const g = FK.turned ? Aug.turn180(source(FK.i)) : source(FK.i), x0 = Aug.spectrum(source(FK.i)), x = Aug.spectrum(g);
  let worst = 0; for (let i = 0; i < 1024; i++) worst = Math.max(worst, Math.abs(x[i] - x0[i]));
  paintDigit($("#fk-digit"), g, peakOf(source(FK.i))); paintSpec($("#fk-spec"), x);
  $("#fk-cap").textContent = FK.turned ? "the same ink, now a 9 (class k)" : "a 6 (class f)";
  $("#fk-turn").textContent = FK.turned ? "Turn it back" : "Turn the digit 180°";
  $("#fk-note").innerHTML = FK.turned
    ? `<b>The spectrum did not change at all</b> (largest difference ${worst.toFixed(6)}). The network gets exactly the same input for this 6 and for the 9 you see now. It can only guess from handwriting style.`
    : `Press the button and watch the spectrum on the right.`;
}
$("#fk-turn").onclick = () => {
  if (FK.busy) return;
  const cv = $("#fk-digit"), done = () => { cv.classList.remove("go"); FK.turned = !FK.turned; FK.busy = false; fkShow(); };
  if (reduced) return done();
  FK.busy = true; cv.classList.add("go"); setTimeout(done, 720);
};
fkShow();
(function limits() {
  const P = DATA.pilots, v = l => f2(P.find(p => p.label.startsWith(l)).all), noise = DATA.robust.find(c => c.family === "noise" && c.level === 0.05);
  $("#limits").innerHTML = [
    ["More is not better", `A bend of up to 2 px gave ${v("bend up to 2")}%, and all ranges 1.5 times wider ${v("all ranges")}%, against ${v("+ bend")}% for the adopted setting (seed 19). Changes that are too strong make digits that nobody writes.`],
    ["Junk stays junk", `About ${pct(1 - R.n_val_nonjunk / R.n_val, 0)} of the images are the digit 1 with random labels. No augmentation can make a random label learnable, so validation accuracy cannot pass about 90.7%.`],
    ["It does not teach noise", `With strong pixel noise on the digit (σ 0.05) the rotation-trained networks do better: ${f2(noise.rotation)}% against ${f2(noise.source)}%. A likely reason, which we did not test: rotating a spectrum image leaves small interpolation errors, so those networks have already met imperfect spectra.`],
    ["It rests on one discovery", `Everything depends on the images being spectra of small, non-negative pictures. The control test in section 3 supports that. If it were wrong, only the augmentation would be useless: the gain is measured on real, untouched images, and prediction never uses phase retrieval.`],
  ].map(([t, b]) => `<div class="box"><h3>${t}</h3><p class="small">${b}</p></div>`).join("");
})();

// ---------------------------------------------------------------- section 8: Q&A
const book = n => `<span class="chip book">book ch. ${n}</span>`, extra = t => `<span class="chip extra">${t}</span>`;
const QA = [
  ["idea", "What is data augmentation, and why did you use it?",
    "We train on randomly changed copies of the training images, so the network learns the digit and not one exact picture of it.",
    `Without it our network reached 100% on its training images by epoch 22 and stopped improving on validation: it had memorised them. With augmentation it never sees the same image twice. The model itself is unchanged; only the training images differ. ${book(8)} ${book(5)}`],
  ["idea", "What does \"source-domain\" mean?",
    "The source is the handwritten digit behind each spectrum. We change the digit and then compute its spectrum again, instead of changing the spectrum image.",
    `Every image in the dataset is min-max(log(1 + |FFT(digit)|)). The model works on spectra (the spectrum domain); the augmentation works one step earlier, on the digit (the source domain). ${extra("beyond the book")}`],
  ["idea", "The book uses RandomFlip, RandomRotation and RandomZoom layers. Why didn't you?",
    "Because our images are spectra, not photos. Those layers would produce images that can never occur, or would change the class.",
    `In a spectrum, position means frequency and the centre pixel (16, 16) is fixed. A shift or crop moves the centre. A flip or a 90° turn changes the orientation cues that separate classes. The Keras layers also turn about (15.5, 15.5), not about the centre pixel. The book's rule is that augmented images must stay believable; for us that means "still a valid spectrum of a digit". ${book(8)}`],
  ["idea", "You already rotated the spectrum by ±10°. Why is this better?",
    "Rotation is only one of the ways handwriting varies, and rotating a spectrum image blurs it. Working on the digit gives exact spectra and adds slant, size, stretch and bend.",
    `Three seeds: spectrum rotation ${f2(RG.rotation.mean_all)}%, source-domain ${f2(RG.source.mean_all)}%. Even turning alone is slightly better when done on the digit (${f2(DATA.pilots[2].all)}% against ${f2(DATA.pilots[1].all)}%, seed 19). Cross-validation confirmed +${f2(CV.source.pooled - CV.rotation.pooled)} points, up in every fold.`],
  ["idea", "Is this external data? Is it allowed?",
    "No external data is used. Every new image is made from a training image of our own dataset.",
    `Phase retrieval uses only the training spectra, never the labels and never the test split. The transforms are random numbers. Nothing is downloaded or taken from another dataset such as MNIST.`],
  ["phase", "The spectrum has no phase. How can you get the digit back?",
    "We use two things we know about the hidden image: it is never negative, and the digit fits in a 22×22 box. An iterative algorithm finds the image that satisfies both and matches the measured magnitudes.",
    `It is Fienup's hybrid input-output algorithm (1982). Each round: take the current guess, compute its FFT, keep its phase but replace the magnitude by the measured one, transform back, and push back whatever is outside the box or negative. We run ${PH.n_hio} rounds plus ${PH.n_er} clean-up rounds from ${PH.restarts} random starts and keep the best. Section 3 runs it live. ${extra("beyond the book: Fienup 1982")}`],
  ["phase", "How do you know the recovered digits are right?",
    "We put each recovered digit back through the dataset's formula and compare with the original image. The median difference is 0.0026 on a 0 to 1 scale.",
    `Two images of the same class differ by about 0.13, fifty times more. 99.94% of the training images are within 0.02. The digits are also readable: class a is 0, b is 2, and so on. And a control test shows the method fails on images that are not real spectra (mean of two spectra: ${DATA.controls.sets["blend of two spectra"].median.toFixed(4)}; shuffled values: ${DATA.controls.sets["ring shuffle"].median.toFixed(4)}).`],
  ["phase", "Does phase retrieval use the labels or the test set?",
    "No. It uses only the pixel values of the training images. The test split is never touched.",
    `The function refuses to run on the test part. For the robustness study the validation digits were also rebuilt, but only to measure, never to train.`],
  ["phase", "What is the \"log range\" and why do you search for it?",
    "Min-max scaling removed the true scale of the spectrum. That scale is one unknown number per image, and we find it by trying values and keeping the one that fits best.",
    `The number is M = log(1 + total ink). With a wrong M the magnitudes are bent and no image in the box fits them. We try ${PH.coarse[0]} to ${PH.coarse[1]} in steps of ${PH.coarse[2]}, then refine by ±0.1 and ±0.05. The error has a sharp minimum at the right value (section 3, right chart).`],
  ["phase", "Phase retrieval cannot tell a shift or a 180° turn. Is that a problem?",
    "Not for the augmentation. A shift does not change the spectrum, and a turned digit gives the same spectra after the transforms.",
    `Each digit is shifted so its centre of mass is at pixel (16, 16), so turning and stretching happen about its middle. A 180° turn commutes with turning, slanting and resizing, so the new spectrum is the same either way. It is, however, the reason 6 and 9 cannot be separated (section 7).`],
  ["method", "What do the five numbers in the run label mean?",
    `Turn up to ±${FULL.src_rotate}°, slant up to ±${FULL.src_shear}, size up to ±${100 * FULL.src_scale}%, width-to-height up to ±${100 * FULL.src_aspect}%, and a smooth bend of up to ${FULL.src_elastic} pixel.`,
    `For every digit and every epoch five numbers are drawn evenly inside these ranges. The first four form one matrix M = Rotation · Shear · Stretch applied about the digit's centre. The bend adds a small smooth displacement to every pixel. Sizes are drawn on a log scale so larger and smaller are equally likely.`],
  ["method", "How did you choose these ranges?",
    "From what handwriting plausibly does, then checked with a few runs. Stronger settings were tried and were not better.",
    `Seed 19: turn only ${f2(DATA.pilots[2].all)}%, plus slant, size and stretch ${f2(DATA.pilots[3].all)}%, plus bend ${f2(DATA.pilots[4].all)}% (adopted). A 2 px bend gave ${f2(DATA.pilots[6].all)}% and all ranges ×1.5 gave ${f2(DATA.pilots[7].all)}%. These are single runs, so we did not tune further; the adopted setting was then repeated with three seeds and cross-validation. ${book(6)}`],
  ["method", "What is elastic deformation?",
    "A smooth random field that pushes every pixel a little in its own direction, so strokes wobble the way real handwriting does.",
    `We draw random noise for the x and y displacement of each pixel, blur it with a Gaussian of σ = ${Aug.SIGMA} pixels so neighbours move together, and scale it to an average size between 0 and ${FULL.src_elastic} pixel. It comes from Simard, Steinkraus and Platt (2003), who used it for handwritten digits. ${extra("beyond the book: Simard et al. 2003")}`],
  ["method", "Where does it run? Does it slow down training or prediction?",
    "It runs once per epoch on the GPU, on the training images only. It adds about 0.3 seconds per epoch and nothing at prediction time.",
    `At the start of each epoch all ${fmt(R.n_train)} training digits are shuffled, redrawn and transformed in chunks of 2,048. The whole 100-epoch run took ${DATA.seconds.source.toFixed(0)} s against ${DATA.seconds.none.toFixed(0)} s without augmentation. Phase retrieval itself is done once before training (about 5 minutes) and saved to disk.`],
  ["method", "Does it change the model or its parameter count?",
    `No. The network is the same ${fmt(R.params_trainable)}-parameter <code>cnn_base</code>. Augmentation only changes which images it is trained on.`,
    `Nothing from the augmentation or the phase retrieval is stored in the <code>.keras</code> file. This matters for the marking: accuracy went up with no cost in parameters or inference time.`],
  ["method", "Do you augment the validation or test images?",
    "No. They are scored exactly as given. Otherwise the reported accuracy would not describe real images.",
    `We tried averaging predictions over several changed copies of a test image (test-time augmentation) and it gave no gain on this model, so prediction stays one forward pass. ${book(5)}`],
  ["method", "Why not simply interpolate the digit? Why the fine grid and \"new ink\"?",
    "Plain interpolation blurs the strokes, and a blurred digit has a darker outer spectrum than any real image. The network would learn a cue that test images do not have.",
    `So the digit is sampled on a 3× finer grid, the grey levels are sharpened back into ink, and each 3×3 block is averaged. Measured on 2,048 images: plain interpolation leaves ×0.82 of the outer brightness; our redraw stays within 1.5% of real images in every ring.`],
  ["method", "What happens to images whose digit could not be recovered?",
    "They are used unchanged. An image is transformed only if its rebuilt digit reproduces the original spectrum within 0.02.",
    `That leaves out 12 of 21,000 training images (0.06%). Flagged junk images are removed from training before any of this, as in every other run.`],
  ["results", "How much did it help, and how sure are you?",
    `About ${sg(gainNone, 1)} points over no augmentation and ${sg(gainRot, 1)} over rotating the spectrum, and the gain held in every fold of a 3-fold cross-validation.`,
    `Three seeds on the fixed split: ${f2(RG.none.mean_all)}% → ${f2(RG.rotation.mean_all)}% → ${f2(RG.source.mean_all)}%. On non-junk images: ${f2(RG.none.mean_nonjunk)} → ${f2(RG.rotation.mean_nonjunk)} → ${f2(RG.source.mean_nonjunk)}%. Cross-validation on 25,500 images: ${f2(CV.none.pooled)} → ${f2(CV.rotation.pooled)} → ${f2(CV.source.pooled)}%, source − rotation +${f2(CV.source.pooled - CV.rotation.pooled)} with a 95% interval of +0.04 to +1.47. ${book(5)}`],
  ["results", "Training accuracy went down with augmentation. Isn't that worse?",
    "No. Training became harder because the images change every epoch, and that is the point. What counts is validation, and it went up.",
    `Without augmentation: 100% on training, ${pct(DATA.history.none.val_accuracy[99], 2)} on validation. With it: ${pct(DATA.history.source.accuracy[99])} on (changed) training images, ${pct(DATA.history.source.val_accuracy[99], 2)} on validation, with a lower validation loss. A network that cannot memorise has to learn features that generalise. ${book(5)}`],
  ["results", "Why does it help most for some classes?",
    "The gain is largest for the digits 9, 3 and 6. Our reading is that these are written in the most varied shapes, but we did not test that.",
    `Recall in cross-validation, none → source: class c (digit 3) ${f2(CV.none.recall.c)} → ${f2(CV.source.recall.c)}%, k (9) ${f2(CV.none.recall.k)} → ${f2(CV.source.recall.k)}%, f (6) ${f2(CV.none.recall.f)} → ${f2(CV.source.recall.f)}%. Class a (digit 0) was already at ${f2(CV.none.recall.a)}% and hardly moves.`],
  ["results", "What is the robustness test?",
    "We distorted the validation digits more strongly than in training and scored the trained networks. The source-trained ones lose far less accuracy.",
    `At 1.5 times the training range: ${DATA.robust.find(c => c.level === 1.5 && c.family === "geometry").source.toFixed(1)}% (source) against ${DATA.robust.find(c => c.level === 1.5 && c.family === "geometry").rotation.toFixed(1)}% (rotation) and ${DATA.robust.find(c => c.level === 1.5 && c.family === "geometry").none.toFixed(1)}% (none). This matters because the hidden test set may contain other people's handwriting. It is a simulation built from our own validation digits, not a real second writer.`],
  ["results", "Is 87.47% a lucky seed?",
    "Seed 19 was fixed as the project seed before these runs. The mean of seeds 19, 20 and 21 is 87.30%.",
    `The three runs gave ${RG.source.all.map(f2).join(", ")}%. We report the mean when comparing methods and submit seed 19 because it was chosen in advance, not because it scored highest.`],
  ["results", "Does one augmented model beat your ensembles?",
    "Yes. One network trained this way is more accurate than every ensemble we built before it.",
    `Averaging three source-augmented networks gives 87.56%, only +0.26 points for three times the parameters and about twice the prediction time, so we submit the single model. ${book(18)}`],
  ["limits", "Why can't it fix the 6 / 9 confusion?",
    "A 6 turned by 180° is a 9, and that turn does not change the spectrum. The input simply does not contain the difference.",
    `Augmentation adds variety, not information. The classes f and k remain the weakest (${f2(CV.source.recall.f)}% and ${f2(CV.source.recall.k)}% recall); what the network uses is handwriting style. Section 7 shows the two spectra are identical.`],
  ["limits", "Why not make the distortions stronger?",
    "We tried. Twice the bend or 1.5 times all ranges was slightly worse. Too strong a change makes digits nobody writes, and can make one digit look like another.",
    `${f2(DATA.pilots[6].all)}% and ${f2(DATA.pilots[7].all)}% against ${f2(DATA.pilots[4].all)}% (seed 19, single runs). The label must stay true after the change; that is the limit of every augmentation. ${book(8)}`],
  ["limits", "What if the hidden test images are not spectra of digits?",
    "Then every model trained on this dataset would fail in the same way. Our prediction does not depend on the idea: it classifies the given image directly.",
    `Phase retrieval is used only to make training images. The gain was measured on real, untouched validation images, so it does not depend on the theory being right.`],
];
const QTAGS = ["all", "idea", "phase", "method", "results", "limits"];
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
  $$("#qa-list .qa").forEach(d => { d.open = false; });
  const pick = shown[Math.floor(Math.random() * shown.length)];
  pick.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  pick.animate([{ boxShadow: "0 0 0 2px var(--s1)" }, { boxShadow: "0 0 0 0 transparent" }], { duration: 1400 });
  $("#qa-quiz").textContent = "Ask me another";
};

// ---------------------------------------------------------------- section 9: book map
$("#book tbody").innerHTML = [
  ["5", "Overfitting: a model that fits its training data perfectly can still fail on new data. The best cure is more or better training data.", "Without augmentation the network is 100% right on training images by epoch 22. Augmentation supplies the extra data."],
  ["5", "Use what you know about the data (feature engineering, dataset curation).", "Knowing that every image is the spectrum of a digit is what made a correct augmentation possible."],
  ["5", "Hold-out and K-fold validation; never tune on the test set.", "The gain was checked on the hold-out validation split and again with 3-fold cross-validation. The test split was not used."],
  ["6", "Workflow: first beat a baseline, then fight overfitting with regularisation.", `Augmentation was the last step, after width and label smoothing, and the largest gain (${sg(gainNone, 2)} points).`],
  ["8", "Data augmentation: random transformations that give believable images, so the model never sees the same picture twice.", "Same principle. Here \"believable\" means a valid spectrum of a digit, so the transformations are applied to the digit."],
  ["8", "Augmentation layers (<code>RandomFlip</code>, <code>RandomRotation</code>, <code>RandomZoom</code>), active only in training.", "Not usable on spectra (section 2). Ours runs in the input pipeline instead, also in training only."],
  ["–", "Not in the book: Fourier rules for shift, rotation and scaling; phase retrieval (Fienup, 1982); elastic distortion (Simard et al., 2003).", "Sections 2, 3 and 4."],
].map(([c, a, b]) => `<tr><td class="l">${c === "–" ? "beyond" : "ch. " + c}</td><td class="l">${a}</td><td class="l">${b}</td></tr>`).join("");

// ---------------------------------------------------------------- start
setSample(S.i);
(function selfCheck() {
  // The embedded networks against the Keras probabilities stored at build time, and the JS forward model against the dataset.
  let worst = 0, same = 0, rt = 0;
  for (let i = 0; i < DATA.samples.length; i += 5) {
    const s = DATA.samples[i], p = Engine.forward(NET.source, given(i)).probs;
    for (let k = 0; k < 9; k++) worst = Math.max(worst, Math.abs(p[k] - s.ps[k]));
    same += argmax(p) === argmax(s.ps); rt = Math.max(rt, Aug.rms(Aug.spectrum(source(i)), given(i)));
  }
  const n = Math.ceil(DATA.samples.length / 5);
  $("#f-test").textContent = `Self-check in this browser: network matches Keras on ${same} of ${n} sample images (largest probability difference ${worst.toExponential(1)}); rebuilt digits reproduce their spectra within ${rt.toFixed(4)}.`;
})();
// Screenshot and test hooks: #view=<demo> puts one demo into a telling state; #selftest prints checks to the title.
(function hooks() {
  const hash = location.hash;
  if (hash === "#view=bend") $('#pg-guide button[data-v="bend"]').click();
  if (hash === "#view=turn") { PG.v.turn = 25; PG.last = "turn"; pgRender(); }
  if (hash === "#view=hio") { H.auto = true; Aug.hioStep(H.st, N_IT, PH.n_hio, PH.beta); H.pts.push([N_IT / 2, 0.05]); hioFinish(); }
  if (hash === "#view=strong") { $('#vg-k button[data-v="3"]').click(); $("#st-k").value = 3; $("#st-k").oninput({ target: $("#st-k") }); $("#st-all").click(); $("#fk-turn").click(); }
  if (hash === "#selftest") {
    Aug.hioStep(H.st, N_IT, PH.n_hio, PH.beta);
    const err = Aug.rms(Aug.spectrum(Aug.positive(H.st.g)), H.x);
    document.title = `SELFTEST hio=${err.toFixed(4)} base=${Aug.rms(base(S.i).x, given(S.i)).toFixed(4)} pred=${CL[predict(NET.source, given(S.i)).k]} strip=${$("#h-strip").children.length} vg=${$$("#vgrid .vcell").length}`;
  }
})();
