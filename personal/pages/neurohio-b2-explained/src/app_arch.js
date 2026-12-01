// ================================================================ architecture at a glance (top of the page)
// 3D tensor slabs sized by shape, an animated walk through the 15 steps, a card with each step's exact weight arithmetic.
(function arch() {
  const svg = $("#arch-svg");
  if (!svg) return;
  const P = DATA.parts, G = DATA.gates;
  const ST = { g: "var(--st1)", f: "var(--st2)", r: "var(--st3)" };

  // ---- the steps (weights checked against the saved model: they sum to P.total)
  const STEPS = [
    { k: "in", st: "g", name: "Spectrum (input)", shape: "32×32×1", w: 0, lx: ["g", "g_in"],
      text: "What the model is given: the Fourier magnitude of a handwritten digit, on a log scale and squeezed into 0…1, with frequency zero in the middle. The phase (where things are) is missing.",
      math: "x = minmax( log1p |fftshift(fft2(digit))| )   · 32×32, no weights" },
    { k: "phys", st: "g", name: "Physics maps", shape: "32×32×7", w: 0, lx: ["g", "g_phys"],
      text: "Six fixed Fourier maps are computed from the spectrum and stacked with it: cepstrum, Patterson map and autocorrelation, each at two contrasts. Nothing here is learned; the cosine and sine tables are frozen Dense layers.",
      math: "|G| ≈ e^(4.6x − 4.6) − e^(−4.6)\nRe IFFT(F) = C·F·Cᵀ − S·F·Sᵀ   for F ∈ { x, |G|, |G|² }\n× 2 softsign contrasts = 6 maps, + x = 7 channels\n0 trainable · 12 frozen tables × 32·32 = 12,288 frozen numbers" },
    { k: "p1", st: "g", name: "Conv pair 1", shape: "16×16×10", w: 1570, lx: ["g", "g_p1"],
      text: "Ten 3×3 filters find small local patterns, then a stride-2 convolution mixes them and halves the size. No pooling layer.",
      math: "conv 3·3·7·10 = 630   + BN 2·10 = 20\nconv 3·3·10·10 (stride 2) = 900   + BN 20\n= 1,570" },
    { k: "p2", st: "g", name: "Conv pair 2", shape: "8×8×20", w: 5480, lx: ["g", "g_p2"],
      text: "Same recipe with 20 filters, down to 8×8. Each value now sees a 13×13 patch of the spectrum.",
      math: "conv 3·3·10·20 = 1,800   + BN 40\nconv 3·3·20·20 (stride 2) = 3,600   + BN 40\n= 5,480" },
    { k: "p3", st: "g", name: "Conv pair 3 + squeeze", shape: "4×4×10 = 160", w: 13930, lx: ["g", "g_p3"],
      text: "30 filters, down to 4×4 (each value sees 29×29 of the 32×32 spectrum). A 1×1 convolution squeezes 30 channels to 10, and Flatten lays out the 160 numbers both heads use.",
      math: "conv 3·3·20·30 = 5,400   + BN 60\nconv 3·3·30·30 (stride 2) = 8,100   + BN 60\nsqueeze 1·1·30·10 + 10 biases = 310\n= 13,930" },
    { k: "mh", st: "g", name: "Brightness head → M̂", shape: "1", w: 4609, lx: ["g", "g_mh"],
      text: "Predicts M, the spectrum's log range, which the Fixer needs to undo the squeeze to 0…1. Input: the 160 numbers plus the 30 map averages of conv pair 3.",
      math: "concat 160 + 30 = 190\nDense 190·24 + 24 = 4,584  (swish)\nDense 24·1 + 1 = 25   → M̂ = 4.6 + output\n= 4,609" },
    { k: "dh", st: "g", name: "Drawing head", shape: "22×22×1", w: 25252, lx: ["g", "g_dh"],
      text: "Paints a first 22×22 sketch, one Dense output per pixel. Input: the 160 numbers plus 128 from a coarse copy of the spectrum's upper half. The sketch is still speckle.",
      math: "concat 160 + 128 = 288\nDense 288·32 = 9,216 (no bias)   + BN 64\nDense 32·484 + 484 = 15,972   → reshape 22×22\n= 25,252" },
    { k: "tu", st: "g", name: "Shape & clean → s0", shape: "32×32 (s0)", w: 741, lx: ["g", "g_tu"],
      text: "Reads the sketch next to the physics maps (cropped to 22×22), adds a correction and clips negatives. This is where the digit takes shape. Zero padding puts it in the middle of a 32×32 frame.",
      math: "concat sketch + 6 maps = 22×22×7\nconv 3·3·7·10 = 630   + BN 20\nconv 3·3·10·1 + 1 = 91   → sketch + correction, ReLU\npad 5 each side → 32×32\n= 741" },
    { k: "hio", st: "f", name: "Fixer (HIO)", shape: "32×32 + e", w: 0, lx: null, href: "#s-fix",
      text: "A classic phase-retrieval algorithm, not a network. Starting from s0 and M̂, it repeatedly makes the picture match the measured spectrum and the 22×22 box, runs a small tournament of starts, and keeps the one that fits best. It outputs the rebuilt digit and e, its fit error.",
      math: `round 1: 3 starts × (${DATA.hio_cfg.n_hio1} HIO + ${DATA.hio_cfg.n_er1} ER)\nround 2: ${DATA.hio_cfg.r2} starts × (${DATA.hio_cfg.n_hio2} HIO + ${DATA.hio_cfg.n_er2} ER)\n= 1,290 iterations · β = ${DATA.hio_cfg.beta} · 0 weights` },
    { k: "turn", st: "r", name: "Turn 180°", shape: "2 × 32×32", w: 0, lx: ["r", "r_turn"],
      text: "The spectrum cannot tell a digit from its 180° turn (the twin image), so the Reader looks at both versions.",
      math: "turned = rows and columns reversed\n2 frozen 32×32 reversal matrices (2,048 numbers) · 0 trainable" },
    { k: "enc", st: "r", name: "Picture eye ×2", shape: "2 × 1,280", w: P.encoder, lx: ["r", "r_enc"],
      text: "One CNN with squeeze-and-excitation reads both versions with the same weights, giving 1,280 numbers per version.",
      math: "block 1: conv 180 + BN 40 + conv 3,600 + BN 40 + SE 168 + 180 = 4,208\nblock 2: conv 7,200 + BN 80 + conv 14,400 + BN 80 + SE 328 + 360 = 22,448\nblock 3: conv 28,800 + BN 160 + SE 810 + 880 = 30,650\n= 57,306 (used twice, counted once)" },
    { k: "md", st: "r", name: "Mean & |diff|", shape: "2,560", w: 0, lx: ["r", "r_md"],
      text: "Combines the two readings so the order does not matter: turning the picture swaps them, which changes neither the mean nor the size of the difference.",
      math: "mean = (a + b) / 2        → 1,280\n|a − b| = max − min      → 1,280\n= 2,560 numbers · 0 weights" },
    { k: "spec", st: "r", name: "Spectrum eye", shape: "768", w: P.spec, lx: ["r", "r_spec"],
      text: "A second, smaller CNN reads the original spectrum and the same six physics maps (computed again inside the Reader). It is the fallback when the rebuild is poor.",
      math: "pair 1: conv 756 + BN 24 + conv 1,296 + BN 24, pool\npair 2: conv 2,592 + BN 48 + conv 5,184 + BN 48, pool\nconv 10,368 + BN 96, pool → 4×4×48\n= 20,436" },
    { k: "gate", st: "r", name: "Gates", shape: "2", w: P.gates, lx: ["r", "r_gate"],
      text: "Two learned volume knobs driven by the fit error e: one scales the picture features, one the spectrum features.",
      math: `s₅₀ = softsign(50e),  s₁₅₀ = softsign(150e)\npicture gate = sigmoid(${G.pic.w[0].toFixed(2)}·s₅₀ + ${G.pic.w[1].toFixed(2)}·s₁₅₀ + ${G.pic.b.toFixed(2)})\nspectrum gate = sigmoid(${G.spec.w[0].toFixed(2)}·s₅₀ + ${G.spec.w[1].toFixed(2)}·s₁₅₀ ${G.spec.b < 0 ? "−" : "+"} ${Math.abs(G.spec.b).toFixed(2)})\n2 × (2 + 1) = 6` },
    { k: "head", st: "r", name: "Join → 9 classes", shape: "3,330 → 9", w: P.head, lx: ["r", "r_head"],
      text: "Joins the gated picture and spectrum features with the two fit numbers, drops 28% at random during training, and one Dense layer gives the 9 class probabilities.",
      math: "2,560 × picture gate + 768 × spectrum gate + 2 = 3,330\ndropout 0.28 (training only)\nDense 3,330·9 + 9 = 29,979  (softmax)" },
  ];
  const IDX = Object.fromEntries(STEPS.map((s, i) => [s.k, i]));
  let cum = 0;
  STEPS.forEach(s => { cum += s.w; s.cum = cum; });
  console.assert(cum === P.total, "architecture steps do not sum to the model total", cum, P.total);

  const STAGES = [
    { name: "Guesser", st: "g", from: "in", to: "tu", w: P.init, x1: 14, x2: 1090, y: 298,
      math: "1,570 + 5,480 + 13,930 + 4,609 + 25,252 + 741 = 51,582", text: "A small CNN that makes a first guess of the digit (s0) and of the brightness M̂." },
    { name: "Fixer", st: "f", from: "hio", to: "hio", w: 0, x1: 8, x2: 140, y: 684,
      math: "0 weights · 1,290 iterations of HIO / ER", text: "Phase retrieval: no learning, just a fixed algorithm run on every image." },
    { name: "Reader", st: "r", from: "turn", to: "head", w: P.total - P.init, x1: 170, x2: 1090, y: 684,
      math: "57,306 + 20,436 + 6 + 29,979 = 107,727", text: "Reads the rebuilt digit (both ways round) and the spectrum, and decides." },
  ];

  // ---- geometry: a slab's front face is H×W, its depth is the channel count (log scale)
  const side = H => 12 + 2.4 * H;
  const depth = C => 3 + 4.2 * Math.log2(C + 1);
  const vecH = N => Math.min(12 + 6.4 * Math.log2(N + 1), 86);
  // node positions (centre of the front face) and what each slab looks like
  const N = {
    in:   { x: 70,   y: 150, H: 32, C: 1, img: "x", name: ["Spectrum", "(input)"] },
    phys: { x: 200,  y: 150, H: 32, C: 7, img: "phys" },
    p1:   { x: 335,  y: 150, H: 16, C: 10, img: "init/activation_8" },
    p2:   { x: 455,  y: 150, H: 8, C: 20, img: "init/activation_10" },
    p3:   { x: 565,  y: 150, H: 4, C: 10, img: "init/conv2d_6", name: ["Conv pair 3", "+ squeeze"] },
    mh:   { x: 790,  y: 50,  V: 1 },
    dh:   { x: 790,  y: 150, H: 22, C: 1, img: "init/reshape_7" },
    tu:   { x: 1020, y: 150, H: 32, C: 1, img: "s0", name: ["Shape & clean", "→ s0"] },
    hio:  { x: 75,   y: 450, H: 32, C: 1, img: "srec" },
    turn: { x: 250,  y: 410, H: 32, C: 1, img: "srec", twin: true },
    enc:  { x: 410,  y: 410, V: 1280, two: true },
    md:   { x: 540,  y: 410, V: 2560 },
    spec: { x: 410,  y: 556, V: 768 },
    gate: { x: 540,  y: 626, V: 2 },
    head: { x: 930,  y: 483, V: 3330, out: 9, name: ["Join → Dense", "9 classes"] },
  };
  const g = sel => svgEl("g", sel || {}, svg);

  function box(parent, x, y, w, h, d, col, cls) {
    // front face top-left (x, y), size w×h, oblique depth d up-right
    const dx = d * .8, dy = d * .55;
    svgEl("polygon", { points: `${x},${y} ${x + dx},${y - dy} ${x + w + dx},${y - dy} ${x + w},${y}`, class: "ab-top", style: `--c:${col}` }, parent);
    svgEl("polygon", { points: `${x + w},${y} ${x + w + dx},${y - dy} ${x + w + dx},${y + h - dy} ${x + w},${y + h}`, class: "ab-side", style: `--c:${col}` }, parent);
    return svgEl("rect", { x, y, width: w, height: h, class: "ab-front" + (cls ? " " + cls : ""), style: `--c:${col}` }, parent);
  }

  const imgs = {};
  function drawNode(s) {
    const n = N[s.k], col = ST[s.st], grp = g({ class: "ab-node", tabindex: 0, role: "button", "aria-label": `${s.name}, ${s.shape}, ${fmt(s.w)} weights` });
    grp.dataset.k = s.k;
    let top, bottom, right;
    if (n.V) {
      const h = vecH(n.V), w = 9;
      const draw = (cx) => box(grp, cx - w / 2, n.y - h / 2, w, h, 6, col);
      if (n.two) { draw(n.x - 9); draw(n.x + 9); } else draw(n.x);
      top = n.y - h / 2 - 6; bottom = n.y + h / 2; right = n.x + (n.two ? 18 : 9);
      if (n.out) {
        const h2 = vecH(n.out);
        svgEl("path", { d: `M ${n.x + 14} ${n.y} H ${n.x + 52}`, class: "ab-wire", "marker-end": "url(#ab-arr)" }, grp);
        box(grp, n.x + 56, n.y - h2 / 2, 9, h2, 6, col);
        svgText(grp, n.x + 80, n.y + 4, "", { class: "ab-pred", id: "ab-pred" });
        right = n.x + 70;
      }
    } else {
      const s2 = side(n.H), d = depth(n.C);
      const draw = (ox, oy) => {
        const f = box(grp, n.x - s2 / 2 + ox, n.y - s2 / 2 + oy, s2, s2, d, col);
        if (n.img) {
          const im = svgEl("image", { x: n.x - s2 / 2 + ox, y: n.y - s2 / 2 + oy, width: s2, height: s2, preserveAspectRatio: "none", class: "ab-img" }, grp);
          (imgs[s.k] = imgs[s.k] || []).push(im);
          svgEl("rect", { x: n.x - s2 / 2 + ox, y: n.y - s2 / 2 + oy, width: s2, height: s2, class: "ab-edge", style: `--c:${col}` }, grp);
        }
        return f;
      };
      if (n.twin) { draw(-12, -10); draw(12, 10); top = n.y - s2 / 2 - 10 - d * .55; bottom = n.y + s2 / 2 + 10; }
      else { draw(0, 0); top = n.y - s2 / 2 - d * .55; bottom = n.y + s2 / 2; }
      right = n.x + s2 / 2 + d * .8;
    }
    const lab = n.lab === "right";
    const tx = lab ? right + 10 : n.x, anchor = lab ? "start" : "middle";
    svgText(grp, tx, lab ? n.y - 8 : top - 7, s.shape, { class: "ab-shape", "text-anchor": anchor });
    const lines = n.name || [s.name];
    lines.forEach((t, i) => svgText(grp, tx, (lab ? n.y + 6 : bottom + 15) + 12 * i, t, { class: "ab-name", "text-anchor": anchor }));
    svgText(grp, tx, (lab ? n.y + 19 : bottom + 28) + 12 * (lines.length - 1), s.w ? fmt(s.w) + " w" : "0 w", { class: "ab-w", "text-anchor": anchor });
    grp.addEventListener("click", () => go(IDX[s.k], true));
    grp.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); go(IDX[s.k], true); } });
    s.el = grp;
  }

  // ---- wires: `to` = the step they feed (animated while that step is current)
  const W = [
    { to: "phys", d: "M 122 150 H 153" },
    { to: "p1", d: "M 259 150 H 308" },
    { to: "p2", d: "M 376 150 H 437" },
    { to: "p3", d: "M 490 150 H 552" },
    { to: "dh", d: "M 592 150 H 755" },
    { to: "mh", d: "M 615 150 V 50 H 782" },
    { to: "dh", d: "M 137 150 V 250 H 685 V 160", dash: 1 },
    { to: "tu", d: "M 830 150 H 973" },
    { to: "tu", d: "M 283 150 V 266 H 902 V 160", dash: 1 },
    { to: "hio", d: "M 1072 150 H 1130 V 326 H 10 V 450 H 28" },
    { to: "hio", d: "M 802 50 H 1130 V 150" },
    { to: "turn", d: "M 127 430 H 165 V 410 H 191" },
    { to: "enc", d: "M 314 410 H 393" },
    { to: "md", d: "M 430 410 H 532" },
    { to: "spec", d: "M 274 556 H 402" },
    { to: "gate", d: "M 127 472 H 165 V 626 H 532" },
    { to: "head", d: "M 551 410 H 790 V 475 H 922" },
    { to: "head", d: "M 421 556 H 790 V 491 H 922" },
    { to: "head", d: "M 551 626 H 680 V 410", dash: 1 },
  ];
  const defs = svgEl("defs", {}, svg);
  const mk = svgEl("marker", { id: "ab-arr", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
  svgEl("path", { d: "M 0 0 L 8 4 L 0 8 z", class: "ab-arrhead" }, mk);
  const wireG = g({ class: "ab-wires" });
  W.forEach(w => { w.el = svgEl("path", { d: w.d, class: "ab-wire" + (w.dash ? " dash" : ""), "marker-end": w.dash && w.to === "head" ? "" : "url(#ab-arr)" }, wireG); });

  // labels on wires
  const pill = (x, y, t) => {
    const p = g({ class: "ab-pill" }), w = t.length * 5.9 + 14;
    svgEl("rect", { x: x - w / 2, y: y - 8, width: w, height: 16, rx: 8 }, p);
    svgText(p, x, y + 3.5, t, { "text-anchor": "middle" });
  };
  pill(685, 150, "concat 288");
  pill(615, 100, "concat 190");
  pill(902, 150, "concat 7 ch");
  svgText(svg, 300, 245, "128 numbers: coarse upper half of the spectrum", { class: "ab-note" });
  svgText(svg, 440, 261, "6 physics maps, cropped to 22×22", { class: "ab-note" });
  svgText(svg, 1124, 250, "s0 + M̂ (+ spectrum)", { class: "ab-note", "text-anchor": "end" });
  svgText(svg, 1124, 263, "→ Fixer", { class: "ab-note", "text-anchor": "end" });
  // the Spectrum eye's input: the same spectrum as step 1, with the 6 maps the Reader recomputes
  const again = g({ class: "ab-again" });
  box(again, 213, 534, 44, 44, depth(7), ST.g);
  (imgs.in = imgs.in || []).push(svgEl("image", { x: 213, y: 534, width: 44, height: 44, preserveAspectRatio: "none", class: "ab-img" }, again));
  svgEl("rect", { x: 213, y: 534, width: 44, height: 44, class: "ab-edge", style: `--c:${ST.g}` }, again);
  svgText(again, 235, 519, "32×32×7", { class: "ab-shape", "text-anchor": "middle" });
  svgText(again, 235, 592, "the input spectrum again", { class: "ab-note", "text-anchor": "middle" });
  svgText(again, 235, 604, "+ its 6 physics maps", { class: "ab-note", "text-anchor": "middle" });
  svgText(svg, 176, 641, "fit error e", { class: "ab-note" });
  [[680, 410], [680, 556]].forEach(([x, y]) => { const c = g({ class: "ab-x" }); svgEl("circle", { cx: x, cy: y, r: 7 }, c); svgText(c, x, y + 4, "×", { "text-anchor": "middle" }); });

  // HIO loop icon above the Fixer slab
  const loop = g({ class: "ab-loop" });
  svgEl("path", { d: "M 59 372 a 16 9 0 1 1 32 0", class: "ab-loopath", "marker-end": "url(#ab-arr)" }, loop);
  svgText(loop, 75, 357, "×1,290 iterations", { "text-anchor": "middle", class: "ab-note" });

  STEPS.forEach(drawNode);

  // stage brackets
  STAGES.forEach((t, i) => {
    const b = g({ class: "ab-brk", tabindex: 0, role: "button", "aria-label": `${t.name}, ${fmt(t.w)} weights`, style: `--c:${ST[t.st]}` });
    svgEl("path", { d: `M ${t.x1} ${t.y - 8} V ${t.y} H ${t.x2} V ${t.y - 8}` }, b);
    svgText(b, (t.x1 + t.x2) / 2, t.y + 15, `${t.name} · ${fmt(t.w)} weights`, { "text-anchor": "middle" });
    const pin = () => { stop(); stage(i); };
    b.addEventListener("click", pin);
    b.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pin(); } });
    t.el = b;
  });

  // ---- pictures on the slab faces (follow the example picker)
  const b2u = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
  const cv = document.createElement("canvas");
  function url(fill) { fill(cv); return cv.toDataURL(); }
  function actURL(name) {
    const a = DATA.L.acts[name][S.k], q = b2u(a.q), lo = a.lo[0], hi = a.hi[0], n = a.h * a.w;
    cv.width = a.w; cv.height = a.h;
    const ctx = cv.getContext("2d"), im = ctx.createImageData(a.w, a.h);
    let m = 1e-9; const v = new Float32Array(n);
    for (let i = 0; i < n; i++) { v[i] = lo + q[i] / 255 * (hi - lo); m = Math.max(m, Math.abs(v[i])); }
    for (let i = 0; i < n; i++) { const c = DIV(v[i] / m); im.data.set([c[0], c[1], c[2], 255], 4 * i); }
    ctx.putImageData(im, 0, 0);
    return cv.toDataURL();
  }
  function paintFaces() {
    const e = EX[S.k];
    const set = (k, list) => (imgs[k] || []).forEach((im, i) => im.setAttribute("href", list[i] || list[0]));
    set("in", [url(c => drawSpec(c, e.x))]);
    set("phys", [url(c => drawDiv(c, HIO.physicsMaps(e.x)[2].m))]);
    ["p1", "p2", "p3", "dh"].forEach(k => set(k, [actURL(N[k].img)]));
    set("tu", [url(c => drawPic(c, e.s0))]);
    const rec = url(c => drawPic(c, e.srec));
    set("hio", [rec]);
    set("turn", [rec, url(c => drawPic(c, HIO.flip180(e.srec)))]);
    const p = $("#ab-pred");
    if (p) { const k = argmax(e.p); p.textContent = `${CL[k]} ${pct(e.p[k], 0)}`; }
  }

  // ---- walking through the steps
  const card = $("#arch-card"), stepLab = $("#arch-step"), playB = $("#arch-play");
  let cur = 0, timer = null, playing = !reduced, pinnedStage = null;
  function show() {
    const s = STEPS[cur];
    STEPS.forEach((t, i) => { t.el.classList.toggle("on", i === cur); t.el.classList.toggle("later", pinnedStage === null && i > cur); });
    STAGES.forEach((t, i) => t.el.classList.toggle("on", pinnedStage === i));
    W.forEach(w => w.el.classList.toggle("live", pinnedStage === null && w.to === s.k));
    if (pinnedStage !== null) {
      const t = STAGES[pinnedStage];
      STEPS.forEach((x, i) => x.el.classList.toggle("in", i >= IDX[t.from] && i <= IDX[t.to]));
      stepLab.textContent = `Stage · ${t.name}`;
      card.style.setProperty("--c", ST[t.st]);
      card.innerHTML = `<div class="ac-head"><b>${t.name}</b><span class="mono ac-w">${fmt(t.w)} trainable</span></div><p>${t.text}</p><pre class="ac-math">${t.math}</pre>`;
      return;
    }
    STEPS.forEach(x => x.el.classList.remove("in"));
    stepLab.textContent = `Step ${cur + 1} / ${STEPS.length} · ${s.name}`;
    card.style.setProperty("--c", ST[s.st]);
    const link = s.lx ? `<button class="ac-go" data-side="${s.lx[0]}" data-k="${s.lx[1]}">open it layer by layer ↓</button>` : `<a class="ac-go" href="${s.href}">read the Fixer section ↓</a>`;
    card.innerHTML = `<div class="ac-head"><b>${s.name}</b><span class="mono ac-w">${s.w ? fmt(s.w) : 0} trainable · cumulative ${fmt(s.cum)}</span></div>
      <p>${s.text}</p><pre class="ac-math">${s.math}</pre>${link}`;
    const b = $("button.ac-go", card);
    if (b) b.onclick = () => { stop(); LX.show(b.dataset.side, b.dataset.k); };
  }
  function go(i, pin) { pinnedStage = null; cur = (i + STEPS.length) % STEPS.length; if (pin) stop(); show(); }
  function stage(i) { pinnedStage = i; show(); }
  function stop() { playing = false; clearInterval(timer); playB.textContent = "▶ Play flow"; }
  function play() {
    playing = true; playB.textContent = "❚❚ Pause flow"; clearInterval(timer);
    timer = setInterval(() => { if (document.hidden) return; go(cur + 1); }, 3200);
  }
  playB.onclick = () => (playing ? stop() : (pinnedStage = null, play()));
  $("#arch-prev").onclick = () => go(cur - 1, true);
  $("#arch-next").onclick = () => go(cur + 1, true);
  if (playing) play(); else stop();
  show();
  paintFaces();
  onExample(paintFaces);
})();
