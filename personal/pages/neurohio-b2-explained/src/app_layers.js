// ================================================================ clickable diagrams: open a block layer by layer
(function layers() {
  const LI = { g: {}, r: {} };
  DATA.L.init.forEach(r => { LI.g[r.name] = r; });
  DATA.L.enc.forEach(r => { LI.r["enc:" + r.name] = r; });
  DATA.L.cls.forEach(r => { LI.r[r.name] = r; });
  const shp = a => (a && a.length ? a.join("×") : "1");
  const actName = { swish: "swish (x · sigmoid x, a smooth ReLU)", silu: "swish (x · sigmoid x, a smooth ReLU; Keras calls it silu)", relu: "ReLU (negative values become 0)", softsign: "softsign (x / (1 + |x|), squeezes into −1…1)",
    sigmoid: "sigmoid (squeezes into 0…1)", softmax: "softmax (turns 9 scores into probabilities that sum to 1)", exponential: "e^x", linear: "" };

  // One sentence and the weight arithmetic for any Keras layer.
  function describe(r) {
    const c = r.cfg || {}, cin = (r.in_shape && r.in_shape[0] ? r.in_shape[0][r.in_shape[0].length - 1] : 0), out = r.shape;
    const act = c.activation && c.activation !== "linear" ? `, then ${actName[c.activation] || c.activation}` : "";
    switch (r.type) {
      case "Conv2D": {
        const k = c.kernel_size[0], s = c.strides[0], f = c.filters, bias = c.use_bias;
        return [`${k}×${k} convolution: ${f} filter${f > 1 ? "s" : ""}, each looking at a ${k}×${k} patch across all ${cin} input map${cin > 1 ? "s" : ""}` +
          (s > 1 ? `, stepping 2 pixels at a time, which halves the size` : "") + act + ".",
          `${k}·${k}·${cin}·${f}${bias ? ` + ${f} biases` : ""} = ${fmt(r.tr)}`];
      }
      case "BatchNormalization": {
        const C = out[out.length - 1];
        return [`Batch normalisation: rescales each of the ${C} channels to a standard range, then applies a learned scale and shift per channel. It keeps training stable.`,
          `2 × ${C} = ${fmt(r.tr)}<br><span class="mut">+ ${fmt(r.nt)} stored statistics</span>`];
      }
      case "Activation": return [`Activation: ${actName[c.activation] || c.activation}.`, "0"];
      case "Dense":
        if (!r.tr && r.nt && /rot180/.test(r.name)) return [`Fixed reversal matrix (frozen, not learned): 32×32 with 1s on the anti-diagonal, so each row of 32 numbers comes out back to front.`, `0<br><span class="mut">${fmt(r.nt)} frozen</span>`];
        if (!r.tr && r.nt) return [`Fixed matrix (frozen, not learned): ${cin}×${c.units} cosine or sine values of the Fourier transform.`, `0<br><span class="mut">${fmt(r.nt)} frozen</span>`];
        return [`Fully connected: each of the ${c.units} outputs is a weighted sum of all ${fmt(cin)} inputs` + act + ".",
          `${fmt(cin)}·${c.units}${c.use_bias ? ` + ${c.units}` : ""} = ${fmt(r.tr)}`];
      case "MaxPooling2D": return ["Max pooling: keeps the largest value in every 2×2 block, which halves the size.", "0"];
      case "AveragePooling2D": return ["Average pooling: averages every 2×2 block, which halves the size.", "0"];
      case "GlobalAveragePooling2D": return [`Global average: each of the ${out[0]} maps becomes one number, its average.`, "0"];
      case "Flatten": return [`Flatten: lays everything out as one list of ${fmt(out[0])} numbers.`, "0"];
      case "Concatenate": return [`Join: puts its ${r.in.length} inputs side by side (${r.in_shape.map(shp).join(" + ")}).`, "0"];
      case "Reshape": return [`Reshape: the same numbers, arranged as ${shp(out)}.`, "0"];
      case "Cropping2D": return [`Crop: cuts away border rows and columns (${JSON.stringify(c.cropping)}), leaving ${shp(out)}.`, "0"];
      case "ZeroPadding2D": return [`Pad: adds a border of zeros, giving ${shp(out)}.`, "0"];
      case "Add": return ["Add: adds its two inputs pixel by pixel.", "0"];
      case "Multiply": return [r.in.length === 2 && r.in[0] === r.in[1] ? "Multiply the input by itself (square)." : "Multiply: multiplies its inputs element by element.", "0"];
      case "Subtract": return ["Subtract: first input minus second input.", "0"];
      case "Maximum": return ["Maximum: the larger of the two inputs, number by number.", "0"];
      case "Minimum": return ["Minimum: the smaller of the two inputs, number by number.", "0"];
      case "Average": return ["Average: the mean of the two inputs, number by number.", "0"];
      case "Rescaling": return [`Rescale: multiply by ${+(+c.scale).toPrecision(4)}${+c.offset ? ` and add ${+(+c.offset).toPrecision(4)}` : ""}.`, "0"];
      case "Dropout": return [`Dropout: during training only, sets ${Math.round(c.rate * 100)}% of the numbers to 0 at random so the head cannot rely on any single feature. It does nothing at prediction time.`, "0"];
      case "Permute": return ["Swap rows and columns (a transpose), so the next matrix acts on the other axis.", "0"];
      case "Functional": return ["The picture eye (open it on its own block).", fmt(r.tr)];
      default: return [r.type, fmt(r.tr)];
    }
  }
  const KIND = { Conv2D: "conv", BatchNormalization: "bn", Activation: "relu", Dense: "dense", MaxPooling2D: "pool", AveragePooling2D: "pool", GlobalAveragePooling2D: "pool" };
  function layerTable(side, names) {
    let tot = 0;
    const rows = names.map((n, i) => {
      const r = LI[side][n]; if (!r) return "";
      const [what, arith] = describe(r); tot += r.tr;
      return `<tr><td class="n">${i + 1}</td><td class="l"><span class="ty" style="--kc:var(--k-${KIND[r.type] || "plain"})">${r.type.replace("2D", "")}</span><div class="mono nm">${r.name.replace("enc:", "")}</div></td>
        <td class="l">${what}</td><td class="mono">${shp(r.shape)}</td><td class="ar">${arith}</td></tr>`;
    }).join("");
    return `<div class="lx-tw"><table class="lx-t"><colgroup><col style="width:4%"><col style="width:23%"><col style="width:43%"><col style="width:12%"><col style="width:18%"></colgroup><thead><tr><th>#</th><th class="l">Layer</th><th class="l">What it does</th><th>Output</th><th>Weights</th></tr></thead><tbody>${rows}</tbody>
      <tfoot><tr><td></td><td class="l" colspan="3">total for this block</td><td class="ar"><b>${fmt(tot)}</b></td></tr></tfoot></table></div>`;
  }

  // ---- feature maps from the stored activations
  const b2u = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
  function mapsHtml(key, caption, opts = {}) {
    const a = DATA.L.acts[key][S.k];
    if (a.v) return vecHtml(a.v, caption, opts);
    const sz = a.h >= 22 ? 56 : a.h >= 16 ? 46 : a.h >= 8 ? 36 : 28;
    const n = Math.min(a.c, opts.max || 99);
    return `<div class="lx-act"><div class="cap">${caption} <span class="mut">· ${a.c} map${a.c > 1 ? "s" : ""} of ${a.h}×${a.w}${a.c > n ? `, first ${n} shown` : ""}</span></div><div class="lx-maps">` +
      Array.from({ length: n }, (_, ch) => `<canvas width="${a.w}" height="${a.h}" style="width:${sz * a.w / a.h}px;height:${sz}px" data-key="${key}" data-ch="${ch}"></canvas>`).join("") + "</div></div>";
  }
  function paintMaps(root) {
    $$("canvas[data-key]", root).forEach(cv => {
      const a = DATA.L.acts[cv.dataset.key][S.k], ch = +cv.dataset.ch, q = a._u || (a._u = b2u(a.q));
      const lo = a.lo[ch], hi = a.hi[ch], m = Math.max(Math.abs(lo), Math.abs(hi), 1e-9), n = a.h * a.w;
      const ctx = cv.getContext("2d"), im = ctx.createImageData(a.w, a.h);
      for (let i = 0; i < n; i++) {
        const v = lo + q[ch * n + i] / 255 * (hi - lo), col = DIV(v / m);
        im.data[4 * i] = col[0]; im.data[4 * i + 1] = col[1]; im.data[4 * i + 2] = col[2]; im.data[4 * i + 3] = 255;
      }
      ctx.putImageData(im, 0, 0);
      tipOn(cv, () => `map ${ch + 1}: from ${lo.toFixed(3)} to ${hi.toFixed(3)}`);
    });
  }
  function vecHtml(v, caption, opts = {}) {
    if (v.length === 1) return `<div class="lx-act"><div class="cap">${caption}</div><div class="big1">${v[0].toFixed(3)}</div></div>`;
    const m = Math.max(...v.map(Math.abs), 1e-9), W = Math.min(640, Math.max(200, v.length * 8)), bw = W / v.length, H = 54;
    const pos = Math.min(...v) >= 0, base = pos ? H - 1 : H / 2, span = pos ? H - 4 : H / 2 - 2;
    const bars = v.map((x, i) => { const h = Math.abs(x) / m * span; return `<rect x="${(i * bw).toFixed(1)}" y="${(x >= 0 ? base - h : base).toFixed(1)}" width="${Math.max(1, bw - 1).toFixed(1)}" height="${h.toFixed(1)}" fill="${x >= 0 ? "var(--k-relu)" : "var(--s1)"}"><title>${i + 1}: ${x.toFixed(3)}</title></rect>`; }).join("");
    return `<div class="lx-act"><div class="cap">${caption} <span class="mut">· ${v.length} numbers, largest ${m.toFixed(2)}${opts.note ? " · " + opts.note : ""}</span></div><svg viewBox="0 0 ${W} ${H}" style="width:${W}px;max-width:100%;height:${H}px"><line x1="0" x2="${W}" y1="${base}" y2="${base}" stroke="var(--line)"/>${bars}</svg></div>`;
  }
  const pic = (id, cap) => `<div class="lx-act"><div class="cap">${cap}</div><canvas id="${id}" width="32" height="32" class="big"></canvas></div>`;

  const e = () => EX[S.k];
  const nt = (side, re) => Object.values(LI[side]).filter(r => re.test(r.name)).reduce((s, r) => s + r.nt, 0);
  const sumTr = (side, names) => names.reduce((s, n) => s + (LI[side][n] ? LI[side][n].tr : 0), 0);
  const ENC = ["conv2d_9", "batch_normalization_8", "activation_16", "conv2d_10", "batch_normalization_9", "activation_17", "global_average_pooling2d_1", "dense_3", "dense_4", "reshape_8", "multiply_1", "max_pooling2d",
    "conv2d_11", "batch_normalization_10", "activation_18", "conv2d_12", "batch_normalization_11", "activation_19", "global_average_pooling2d_2", "dense_5", "dense_6", "reshape_9", "multiply_2", "max_pooling2d_1",
    "conv2d_13", "batch_normalization_12", "activation_20", "global_average_pooling2d_3", "dense_7", "dense_8", "reshape_10", "multiply_3", "max_pooling2d_2", "flatten_2"].map(n => "enc:" + n);
  const SPEC = ["conv2d_14", "batch_normalization_13", "activation_28", "conv2d_15", "batch_normalization_14", "activation_29", "max_pooling2d_3",
    "conv2d_16", "batch_normalization_15", "activation_30", "conv2d_17", "batch_normalization_16", "activation_31", "max_pooling2d_4",
    "conv2d_18", "batch_normalization_17", "activation_32", "max_pooling2d_5", "flatten_3"];
  const physSteps = side => {
    const frozen = nt(side, /^(cep|pat|ac)_[cs][12]$/);
    return `<ol class="lx-steps">
      <li><b>Undo the squeeze (approximately).</b> Rescaling ×4.6, then e<sup>x</sup>, then ×e<sup>−4.6</sup> − e<sup>−4.6</sup>: an estimate of the true magnitudes |G|, using the typical M = 4.6. A Multiply squares it to |G|².</li>
      <li><b>Three inverse Fourier transforms</b>, of the spectrum x (→ cepstrum), of |G| (→ Patterson-like map) and of |G|² (→ autocorrelation).
        Each is built from 4 frozen Dense layers holding 32×32 cosine and sine tables, Permutes (transposes) and a Subtract: Re(IFFT) = C·F·Cᵀ − S·F·Sᵀ.
        That is ${fmt(frozen)} frozen numbers, all fixed, none learned.</li>
      <li><b>Two contrasts each.</b> Rescaling by a small and a large factor, then softsign. The centre of these maps is a huge spike; softsign caps it so the faint structure around it stays visible.</li>
      <li><b>Stack.</b> Reshape and Concatenate: the spectrum plus 6 maps = 32×32×7.</li></ol>`;
  };

  // ---- animated picture: how a stride-2 convolution halves the size (vs stride 1 and 2×2 max-pool)
  const SD = {
    s1: { k: 3, s: 1, p: 1, out: 8, ms: 170 },
    s2: { k: 3, s: 2, p: 0, out: 4, ms: 650 },
    mp: { k: 2, s: 2, p: 0, out: 4, ms: 650 },
  };
  let sdTimer = null;
  const strideHtml = () => `<div class="sd" id="sd">
    <h4>Watch the window move</h4>
    <div class="sd-bar"><div class="seg" role="group" aria-label="how the window moves">
      <button data-m="s1" aria-pressed="false">step 1</button><button data-m="s2" aria-pressed="true">step 2 (this layer)</button><button data-m="mp" aria-pressed="false">2×2 max-pool</button></div>
      <span class="sp"></span><button class="sd-play"></button><button class="sd-step" aria-label="one step">step ›</button></div>
    <svg class="sd-svg" viewBox="0 0 450 250" role="img" aria-label="A window sliding over an 8 by 8 input grid and filling an output grid"></svg>
    <p class="small sd-cap" aria-live="polite"></p>
    <p class="small mut">Shown on a small 8×8 grid. The real layer does exactly this on 32×32 → 16×16. Numbers in the input = how many times that pixel has been read so far.</p></div>`;
  function strideInit() {
    const root = $("#sd");
    if (!root) return;
    clearInterval(sdTimer);
    const svg = $(".sd-svg", root), cap = $(".sd-cap", root), playB = $(".sd-play", root);
    const N = 8, C = 20, X0 = 10, Y0 = 28, OX = 280;
    let mode = "s2", t = 1, playing = !reduced;
    const total = () => SD[mode].out ** 2;
    const win = i => { const m = SD[mode], oy = Math.floor(i / m.out), ox = i % m.out; return { oy, ox, r0: oy * m.s - m.p, c0: ox * m.s - m.p }; };
    const rng = (a, k) => { const b = a + k - 1, pad = a < 0 || b >= N; return `${a}–${b}${pad ? " (incl. padding)" : ""}`; };
    function draw() {
      const m = SD[mode], T = total(), done = Math.min(t, T), finished = t >= T;
      const cnt = Array.from({ length: N }, () => new Array(N).fill(0));
      for (let i = 0; i < done; i++) {
        const w = win(i);
        for (let r = w.r0; r < w.r0 + m.k; r++) for (let c = w.c0; c < w.c0 + m.k; c++) if (r >= 0 && r < N && c >= 0 && c < N) cnt[r][c]++;
      }
      const ix = c => X0 + (c + 1) * C, iy = r => Y0 + (r + 1) * C;
      let s = `<text x="${ix(0)}" y="${Y0 - 10}" class="sd-t">input 8×8</text><text x="${OX}" y="${Y0 - 10}" class="sd-t">output ${m.out}×${m.out}</text>`;
      // padding cells (zeros) that this mode uses
      for (let r = -1; r <= N; r++) for (let c = -1; c <= N; c++) {
        const edge = r < 0 || c < 0 || r >= N || c >= N;
        if (!edge) continue;
        const used = mode === "s1" || (mode === "s2" && (r === N || c === N) && r >= 0 && c >= 0);
        if (used) s += `<rect x="${ix(c) + 1}" y="${iy(r) + 1}" width="${C - 2}" height="${C - 2}" class="sd-pad"/>`;
      }
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        const n = cnt[r][c];
        s += `<rect x="${ix(c) + 1}" y="${iy(r) + 1}" width="${C - 2}" height="${C - 2}" rx="2" class="sd-in" style="fill-opacity:${n ? Math.min(.15 + .14 * n, .75) : 0}"/>`;
        if (n) s += `<text x="${ix(c) + C / 2}" y="${iy(r) + C / 2 + 4}" class="sd-n">${n}</text>`;
      }
      const cw = win(done - 1);
      if (!finished || t === T) s += `<rect x="${ix(cw.c0)}" y="${iy(cw.r0)}" width="${m.k * C}" height="${m.k * C}" rx="3" class="sd-win"/>`;
      const oy0 = iy(0) + (N - m.out) * C / 2;
      for (let i = 0; i < T; i++) {
        const w = win(i);
        s += `<rect x="${OX + w.ox * C + 1}" y="${oy0 + w.oy * C + 1}" width="${C - 2}" height="${C - 2}" rx="2" class="sd-out${i < done ? " on" : ""}${i === done - 1 && t <= T ? " cur" : ""}"/>`;
      }
      s += `<path d="M ${ix(N) + C + 8} ${iy(N / 2)} H ${OX - 10}" class="sd-arrow"/><path d="M ${OX - 16} ${iy(N / 2) - 5} L ${OX - 10} ${iy(N / 2)} L ${OX - 16} ${iy(N / 2) + 5}" class="sd-arrow"/>`;
      if (mode !== "mp") s += `<text x="${ix(-1)}" y="${iy(N + 1) + 14}" class="sd-t mut">dashed = padding (zeros)</text>`;
      svg.innerHTML = s;
      const what = mode === "mp" ? "block" : "window";
      if (finished && t > T) {
        cap.innerHTML = {
          s1: "<b>All 64 windows done.</b> One window per pixel, so the output keeps the 8×8 size. Inner pixels are read 9 times.",
          s2: "<b>All 16 windows done.</b> Every pixel was read 1, 2 or 4 times and none was skipped, yet the output is only 4×4: the window skips starting positions, not pixels.",
          mp: "<b>All 16 blocks done.</b> The blocks do not overlap, so each pixel is read exactly once, and only the largest of each 4 is kept. No weights to learn.",
        }[mode];
      } else {
        const tail = {
          s1: "Step 1: the next window starts 1 pixel further on.",
          s2: "Step 2: the next window jumps 2 pixels. It is 3 wide, so it still shares one row/column with its neighbour: those pixels are read twice.",
          mp: "Max-pool: the 2×2 blocks sit side by side, keep only their largest value, and have no weights.",
        }[mode];
        cap.innerHTML = `<b>${what} ${done} of ${T}</b>: rows ${rng(cw.r0, m.k)}, columns ${rng(cw.c0, m.k)} → output (${cw.oy}, ${cw.ox}). ${tail}`;
      }
      playB.textContent = playing ? "❚❚ pause" : "▶ play";
      playB.setAttribute("aria-label", playing ? "pause" : "play");
      $$(".seg button", root).forEach(b => b.setAttribute("aria-pressed", b.dataset.m === mode));
    }
    const advance = () => { t = t >= total() + 3 ? 1 : t + 1; };
    function run() {
      clearInterval(sdTimer);
      if (!playing) return;
      sdTimer = setInterval(() => {
        if (!root.isConnected) { clearInterval(sdTimer); return; }
        advance(); draw();
      }, SD[mode].ms);
    }
    $$(".seg button", root).forEach(b => b.onclick = () => { mode = b.dataset.m; t = 1; draw(); run(); });
    playB.onclick = () => { playing = !playing; if (playing && t > total()) t = 1; draw(); run(); };
    $(".sd-step", root).onclick = () => { playing = false; clearInterval(sdTimer); t = t > total() ? 1 : t + 1; draw(); };
    draw(); run();
  }

  // ---- how far apart the outputs sit and how much of the original spectrum each one sees (checked by brute force)
  const REACH = [
    { k: "g_p1", name: "conv pair 1", size: 16, gap: 2, patch: 5, lo: 13, hi: 17, c0: 1 },
    { k: "g_p2", name: "conv pair 2", size: 8, gap: 4, patch: 13, lo: 9, hi: 21, c0: 3 },
    { k: "g_p3", name: "conv pair 3", size: 4, gap: 8, patch: 29, lo: 1, hi: 29, c0: 7 },
  ];
  const reachPic = r => {
    const u = 2.5, W = 32 * u;
    let d = "";
    for (let i = 0; i < r.size; i++) for (let j = 0; j < r.size; j++) d += `<circle cx="${(r.c0 + j * r.gap + .5) * u}" cy="${(r.c0 + i * r.gap + .5) * u}" r="${r.size > 8 ? .8 : 1.3}"/>`;
    return `<svg class="rp" viewBox="-1 -1 ${W + 2} ${W + 2}" width="${W + 2}" height="${W + 2}" aria-hidden="true"><rect x="0" y="0" width="${W}" height="${W}" class="rp-bg"/>
      <rect x="${r.lo * u}" y="${r.lo * u}" width="${(r.hi - r.lo + 1) * u}" height="${(r.hi - r.lo + 1) * u}" class="rp-patch"/><g class="rp-dot">${d}</g></svg>`;
  };
  const reachHtml = k => `<h4>How far each block reaches</h4>
    <p class="small">Each conv pair steps by 2 on its own input, but its input is already 2× (then 4×) coarser than the original spectrum.
    So in original pixels the outputs sit 2, then 4, then 8 apart, and because the 3×3 windows stack, each output sees a growing patch of the spectrum.</p>
    <div class="scroll"><table class="rt"><thead><tr><th>After</th><th>Size</th><th>Outputs sit every</th><th>Each value sees</th><th>On the 32×32 spectrum</th></tr></thead><tbody>
    ${REACH.map(r => `<tr${r.k === k ? ' class="on"' : ""}><td>${r.name}${r.k === k ? " <span class=\"mut\">(this block)</span>" : ""}</td><td class="mono">${r.size}×${r.size}</td><td class="mono">${r.gap} px</td><td class="mono">${r.patch}×${r.patch}</td><td>${reachPic(r)}</td></tr>`).join("")}
    </tbody></table></div>
    <p class="small mut">Dots: where the outputs sit on the original spectrum. Orange square: the patch one middle output sees (outputs at the edges see less, part of their window is zero padding). After pair 3 one value sees 29×29 of the 32×32 spectrum, almost all of it.</p>`;

  // ---- the "190 -> 24" picture in the brightness head: one neuron at a time, real trained weights
  const swish = z => z / (1 + Math.exp(-z));
  const f3 = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3);
  let fcTimer = null;
  const fcHtml = () => `<div class="sd fc" id="fc">
    <h4>From 190 numbers to 24, one neuron at a time</h4>
    <p class="small">Each of the 24 neurons gives <b>every one</b> of the 190 inputs its own weight, multiplies, adds it all up with a bias, and bends the total with swish.
    That gives one number. Do this 24 times with 24 different sets of weights and you get the 24 numbers.
    Click a neuron (the circles at the bottom), or press play to watch all 24 being computed. These are the real trained weights and the real inputs for the current example.</p>
    <div class="sd-bar"><button class="fc-prev" aria-label="previous neuron">←</button><b class="fc-k"></b><button class="fc-next" aria-label="next neuron">→</button><span class="sp"></span><button class="fc-play"></button></div>
    <svg class="fc-net" viewBox="0 0 640 318" role="img" aria-label="The 190 inputs, one neuron's 190 weights, their products, and lines flowing into that neuron"></svg>
    <div class="fc-row"><div class="fc-eq small"></div><svg class="fc-sw" viewBox="0 0 190 120" role="img" aria-label="The swish curve with this neuron's value marked"></svg></div>
    <p class="small fc-next-step"></p>
    <p class="small mut"><b>Who decides what each neuron computes?</b> Nobody by hand. Before training all 4,560 weights were random.
    For every batch of training images, the model predicted M, compared it with the true M, and nudged every weight a tiny step in the direction that shrinks the error (backpropagation + AdamW).
    After 100 epochs, each neuron's weights are whatever made M̂ accurate. Only the <i>number</i> of neurons, 24, was chosen by a person.</p></div>`;
  function fcInit() {
    const root = $("#fc");
    if (!root) return;
    clearInterval(fcTimer);
    const K = DATA.L.w.dense.k, B = DATA.L.w.dense.b, V = DATA.L.w.m_delta.k, C = DATA.L.w.m_delta.b[0];
    const x = DATA.L.acts["init/concatenate_2"][S.k].v;
    const z = B.map((b, j) => x.reduce((s, xi, i) => s + xi * K[i][j], b)), h = z.map(swish);
    const net = $(".fc-net", root), eq = $(".fc-eq", root), sw = $(".fc-sw", root), nxt = $(".fc-next-step", root), playB = $(".fc-play", root);
    const infl = h.map((v, j) => Math.abs(v * V[j][0]));
    let k = infl.indexOf(Math.max(...infl)), playing = false, filled = 24;  // start on the neuron that moves M̂ most
    const X = i => 20 + i * 3.1 + (i >= 30 ? 8 : 0) + 1.2, NX = j => 20 + (j + .5) * (597 / 24);
    const strip = (v, base, label, unit) => {
      const m = Math.max(...v.map(Math.abs), 1e-9);
      return `<text x="20" y="${base - 26}" class="sd-t">${label} <tspan class="fc-mut">· largest ${m.toFixed(unit)}</tspan></text><line x1="18" x2="622" y1="${base}" y2="${base}" class="fc-base"/>` +
        v.map((a, i) => { const hh = Math.abs(a) / m * 20; return `<rect x="${(X(i) - 1.2).toFixed(1)}" y="${(a >= 0 ? base - hh : base).toFixed(1)}" width="2.4" height="${Math.max(hh, .3).toFixed(1)}" class="${a >= 0 ? "fc-p" : "fc-n"}"/>`; }).join("");
    };
    function draw() {
      const w = K.map(r => r[k]), p = x.map((xi, i) => xi * w[i]), pm = Math.max(...p.map(Math.abs), 1e-9);
      let s = strip(x, 40, "x: the 190 inputs (same for every neuron)", 2) + strip(w, 104, `w: neuron ${k + 1}'s own 190 weights`, 2) + strip(p, 168, "w × x: what each input adds to neuron " + (k + 1), 3);
      s += `<text x="${X(14.5)}" y="${62}" class="fc-g">30 map averages</text><text x="${X(109.5)}" y="${62}" class="fc-g">160 squeezed numbers</text>`;
      p.forEach((a, i) => { const o = Math.abs(a) / pm; if (o > .03) s += `<line x1="${X(i).toFixed(1)}" y1="190" x2="${NX(k).toFixed(1)}" y2="270" class="${a >= 0 ? "fc-lp" : "fc-ln"}" style="stroke-opacity:${(.08 + .7 * o).toFixed(2)}"/>`; });
      const hm = Math.max(...h.map(Math.abs), 1e-9);
      h.forEach((v, j) => {
        const on = j < filled, op = on ? (.15 + .85 * Math.abs(v) / hm).toFixed(2) : 0;
        s += `<circle cx="${NX(j).toFixed(1)}" cy="280" r="9" data-j="${j}" class="fc-nu ${v >= 0 ? "fc-p" : "fc-n"}${j === k ? " sel" : ""}" style="fill-opacity:${op}"><title>neuron ${j + 1}: ${on ? v.toFixed(3) : "not computed yet"}</title></circle>`;
        s += `<text x="${NX(j).toFixed(1)}" y="306" class="fc-lab">${j + 1}</text>`;
      });
      s += `<text x="20" y="316" class="fc-mut" style="font-size:10px">24 neurons (colour = their output after swish). Faint lines = small contributions; lines under 3% of the largest are hidden.</text>`;
      net.innerHTML = s;
      const pos = p.filter(a => a > 0).reduce((a, b) => a + b, 0), neg = p.filter(a => a < 0).reduce((a, b) => a + b, 0);
      eq.innerHTML = `<b>Neuron ${k + 1}, step by step</b>
        <table class="fc-t"><tr><td>orange bars of w × x, added up</td><td class="mono">${f3(pos)}</td></tr>
        <tr><td>blue bars of w × x, added up</td><td class="mono">${f3(neg)}</td></tr>
        <tr><td>+ its own bias</td><td class="mono">${f3(B[k])}</td></tr>
        <tr><td>= total z</td><td class="mono">${f3(z[k])}</td></tr>
        <tr><td>swish(z) = z · sigmoid(z)</td><td class="mono"><b>${f3(h[k])}</b></td></tr></table>
        <span class="mut">That last number is output ${k + 1} of 24. It has 190 weights + 1 bias = 191 numbers of its own; × 24 neurons = 4,584.</span>`;
      const R = Math.max(4, Math.ceil(Math.abs(z[k]) + 1)), sx = v => 14 + (v + R) / (2 * R) * 170, yTop = swish(R), sy = v => 100 - (v + .4) / (yTop + .4) * 92;
      let d = ""; for (let i = 0; i <= 80; i++) { const v = -R + 2 * R * i / 80; d += (i ? "L" : "M") + sx(v).toFixed(1) + " " + sy(swish(v)).toFixed(1); }
      sw.innerHTML = `<line x1="${sx(-R)}" x2="${sx(R)}" y1="${sy(0)}" y2="${sy(0)}" class="fc-base"/><line x1="${sx(0)}" x2="${sx(0)}" y1="${sy(yTop)}" y2="${sy(-.4)}" class="fc-base"/>
        <path d="${d}" class="fc-curve"/><line x1="${sx(z[k])}" x2="${sx(z[k])}" y1="${sy(0)}" y2="${sy(h[k])}" class="fc-dash"/><circle cx="${sx(z[k])}" cy="${sy(h[k])}" r="4" class="fc-dot"/>
        <text x="${sx(R) - 2}" y="${sy(0) + 12}" class="fc-lab" style="text-anchor:end">z</text><text x="${sx(0) + 4}" y="${sy(yTop) + 8}" class="fc-lab" style="text-anchor:start">swish(z)</text>
        <text x="${sx(-R) + 2}" y="116" class="fc-lab" style="text-anchor:start">${-R}</text><text x="${sx(R) - 2}" y="116" class="fc-lab" style="text-anchor:end">${R}</text>`;
      const delta = h.reduce((s, v, j) => s + v * V[j][0], C);
      nxt.innerHTML = `<b>And then 24 → 1:</b> the next layer (m_delta) is one more neuron of the same kind, without swish: 24 weights × these 24 outputs + 1 bias = ${f3(delta)}.
        The fixed last step adds 4.6, so M̂ = 4.6 ${f3(delta).replace(/^([+−])/, "$1 ")} = <b>${(4.6 + delta).toFixed(3)}</b> (true M for this example: ${e().m_true.toFixed(3)}).`;
      $(".fc-k", root).textContent = `neuron ${k + 1} of 24`;
      playB.textContent = playing ? "❚❚ pause" : "▶ play all 24";
    }
    const go = j => { k = (j + 24) % 24; draw(); };
    const stop = () => { playing = false; clearInterval(fcTimer); filled = 24; };
    $(".fc-prev", root).onclick = () => { stop(); go(k - 1); };
    $(".fc-next", root).onclick = () => { stop(); go(k + 1); };
    net.onclick = ev => { const c = ev.target.closest("[data-j]"); if (c) { stop(); go(+c.dataset.j); } };
    playB.onclick = () => {
      if (playing) { stop(); draw(); return; }
      playing = true; k = 0; filled = 1; draw();
      fcTimer = setInterval(() => {
        if (!root.isConnected) { clearInterval(fcTimer); return; }
        if (k >= 23) { stop(); draw(); return; }
        k++; filled = k + 1; draw();
      }, reduced ? 1600 : 1100);
    };
    draw();
  }

  // ---- the blocks
  const BLK = {
    // Guesser
    g_in: { side: "g", title: "Input: the spectrum", what: "The 32×32 image the model receives: log Fourier magnitude of a digit, squeezed into 0…1, frequency zero in the middle.", layers: [],
      acts: () => pic("lx-g-in", "the current example"), after: () => drawSpec($("#lx-g-in"), e().x) },
    g_phys: { side: "g", title: "Physics maps (fixed)", what: "Before any learning, the spectrum is turned into six picture-like maps by fixed Fourier formulas. They are exact consequences of the spectrum, so they add no new information, but they present it in a form a small CNN reads more easily: the Patterson map shows every distance between two pieces of ink.",
      custom: () => physSteps("g"),
      acts: () => `<div class="lx-act"><div class="cap">for the current example: the spectrum and the 6 maps (orange positive, blue negative)</div><div class="lx-maps" id="lx-g-phys"></div></div>`,
      after: () => { const w = $("#lx-g-phys"); const maps = HIO.physicsMaps(e().x); w.innerHTML = Array.from({ length: 7 }, () => `<canvas width="32" height="32" style="width:56px;height:56px"></canvas>`).join(""); const c = $$("canvas", w); drawSpec(c[0], e().x); maps.forEach((m, i) => drawDiv(c[i + 1], m.m)); } },
    g_p1: { side: "g", title: "Conv pair 1", what: "Ten 3×3 filters scan the 7 input maps for small local patterns (a ring, a stripe, a bright spot next to a dark one). A second convolution combines them and halves the size to 16×16.", why: "Convolutions reuse the same 3×3 weights at every position, which is why 10 filters only need 630 weights. There is no pooling layer here: the second convolution moves its window 2 pixels at a time (stride 2), which halves the size by itself.",
      custom: () => strideHtml() + reachHtml("g_p1"), after: strideInit,
      layers: ["conv2d", "batch_normalization", "activation_7", "conv2d_1", "batch_normalization_1", "activation_8"],
      acts: () => mapsHtml("init/activation_7", "after the first convolution (32×32)") + mapsHtml("init/activation_8", "after the second, stride-2 convolution (16×16)") },
    g_p2: { side: "g", title: "Conv pair 2", what: "The same recipe with 20 filters on the 16×16 maps, down to 8×8. Each value now summarises a larger patch of the spectrum, so it can describe larger patterns.",
      custom: () => reachHtml("g_p2"),
      layers: ["conv2d_2", "batch_normalization_2", "activation_9", "conv2d_3", "batch_normalization_3", "activation_10"],
      acts: () => mapsHtml("init/activation_10", "output (8×8)") },
    g_p3: { io: "8×8×20 → 160", side: "g", title: "Conv pair 3 and squeeze", what: "30 filters, down to 4×4: 480 numbers that describe the whole spectrum. A 1×1 convolution then squeezes the 30 maps into 10, giving 160 numbers, which both heads use.",
      custom: () => reachHtml("g_p3"),
      layers: ["conv2d_4", "batch_normalization_4", "activation_11", "conv2d_5", "batch_normalization_5", "activation_12", "conv2d_6", "flatten"],
      acts: () => mapsHtml("init/activation_12", "after conv pair 3 (4×4×30)") + mapsHtml("init/conv2d_6", "after the 1×1 squeeze (4×4×10 = 160 numbers)") },
    g_mh: { io: "4×4×30 + 160 → 1", side: "g", title: "Brightness head (predicts M̂)", what: "Predicts the one number the 0…1 squeeze erased: the log range M. It reads the 30 map averages plus the 160 squeezed numbers, passes them through a small dense layer of 24, and outputs one number. The last Rescaling adds 4.6, the middle of the training targets (median 4.600, mean 4.59 over the 21,000 training images), so the dense layers only have to learn the difference from a typical value.",
      custom: fcHtml, after: fcInit,
      layers: ["global_average_pooling2d", "concatenate_2", "dense", "m_delta", "log_range"],
      acts: () => mapsHtml("init/global_average_pooling2d", "the 30 map averages") + mapsHtml("init/dense", "the 24 hidden numbers (after swish)") + vecHtml([e().m_hat], `M̂ for this example (true M ${e().m_true.toFixed(3)})`) },
    g_dh: { io: "160 + spectrum → 22×22", side: "g", title: "Drawing head (the first sketch)", what: "Turns numbers into a picture. It takes the 160 squeezed numbers and a 2×2-averaged copy of the spectrum's upper half (rows 0–15 of the 32, averaged in 2×2 blocks to 8×16 = 128 numbers; rows 17–31 are a 180° copy of rows 1–15, so they add nothing. The crop also leaves out the centre row 16, but the 160 squeezed numbers still see it), compresses them to 32 numbers, then a dense layer with 484 outputs paints a 22×22 sketch, one output per pixel.",
      why: "The last dense layer holds 15,972 of the Guesser's 51,582 weights: each of the 484 pixels has its own recipe for mixing the 32 numbers. Look at its output below: on its own it is speckle, not yet a digit. It is a raw ingredient for the next block, which shapes the digit.",
      layers: ["cropping2d", "average_pooling2d", "flatten_1", "concatenate_3", "dense_1", "batch_normalization_6", "activation_13", "dense_2", "reshape_7"],
      acts: () => mapsHtml("init/average_pooling2d", "upper half of the spectrum, 2×2-averaged") + mapsHtml("init/activation_13", "the 32-number summary") + mapsHtml("init/reshape_7", "the 22×22 sketch (before the shape-and-clean step)") },
    g_tu: { io: "22×22 + 6 maps → 32×32", side: "g", title: "Shape-and-clean convolution", what: "A small convolution puts the speckled sketch next to the six physics maps (cropped to the same 22×22 middle), computes 10 feature maps, and a second convolution turns them into one correction image. The correction is added to the sketch, ReLU removes negative ink, and zero padding centres the 22×22 drawing in a 32×32 canvas.",
      why: "Despite having only 741 weights, this is where the digit appears: in the pictures below the correction removes ink almost everywhere (blue) and adds it along the strokes (orange). The Patterson and autocorrelation maps it reads already contain the digit's shape, roughly. (This is a reading of the pictures, not a separate experiment.)",
      layers: ["cropping2d_1", "concatenate_4", "conv2d_7", "batch_normalization_7", "activation_14", "conv2d_8", "add", "activation_15", "zero_padding2d", "s0"],
      acts: () => mapsHtml("init/reshape_7", "the speckled sketch from the drawing head") + mapsHtml("init/conv2d_8", "correction (orange adds ink, blue removes it)") + mapsHtml("init/activation_15", "sketch + correction, after ReLU: the digit") },
    g_m: { side: "g", title: "Output: M̂", what: "One number, the estimated log range. The Fixer uses it to convert the 0…1 spectrum back into true magnitudes, e^(M·x) − 1, and tries M̂ ± 0.12 to absorb errors.", layers: [],
      acts: () => vecHtml([e().m_hat], `M̂ for this example (true M ${e().m_true.toFixed(3)}, average error ${DATA.m_mae.toFixed(3)})`) },
    g_s0: { side: "g", title: "Output: the first drawing s0", what: "The Guesser's drawing, 32×32 with ink only in the middle 22×22. It is blurry, and that is fine: the Fixer starts from it and sharpens it.", layers: [],
      acts: () => pic("lx-g-s0", "s0") + pic("lx-g-src", "recovered digit, for comparison"), after: () => { drawPic($("#lx-g-s0"), e().s0); drawPic($("#lx-g-src"), e().src); } },

    // Reader
    r_in: { side: "r", title: "Input: the rebuilt digit", what: "The Fixer's output: the best-fitting picture, centred. It may be upside down, which does not matter (see the next blocks). A Reshape adds the channel axis (32×32 → 32×32×1: the same numbers, one per pixel) so the picture eye's convolutions can read it.", layers: ["reshape_11"],
      acts: () => pic("lx-r-in", "the current example"), after: () => drawPic($("#lx-r-in"), e().srec) },
    r_turn: { io: "32×32 → 32×32×1", side: "r", title: "Turned 180° (fixed)", what: "Turns the Fixer's 32×32 picture half a turn. A Dense layer works along the last axis, so the first frozen reversal matrix flips every row left↔right; a transpose turns columns into rows; the second matrix flips them; a transpose and a Reshape (adding the channel axis) finish. Left↔right then top↔bottom is exactly a 180° turn. Only built-in Keras layers, no learned weights.",
      layers: ["cls_rot180_c", "permute_13", "cls_rot180_r", "permute_12", "reshape_13"],
      acts: () => pic("lx-r-a", "as rebuilt") + pic("lx-r-b", "turned"), after: () => { drawPic($("#lx-r-a"), e().srec); drawPic($("#lx-r-b"), HIO.flip180(e().srec)); } },
    r_enc: { io: "32×32 → 1,280", side: "r", title: "Picture eye (one CNN used twice)", what: "A classic digit CNN in three stages: two 3×3 convolutions (20 filters), then one squeeze-and-excitation (SE) step, then 2×2 max pooling; the same with 40 filters; then one convolution with 80 filters. It ends with 4×4×80 = 1,280 numbers per view.",
      why: "SE step: the stage's maps are averaged to one number each, two tiny dense layers turn those averages into a 0…1 importance per map, and every map is multiplied by its importance. The network can turn up the maps that matter for this particular digit. The same weights read both views, so they are counted once.",
      layers: ENC,
      acts: () => mapsHtml("enc/dense_4", "stage 1 SE importances (one per map, 0…1)") + mapsHtml("enc/max_pooling2d", "stage 1 output, view A (16×16)") +
        mapsHtml("enc/dense_6", "stage 2 SE importances") + mapsHtml("enc/max_pooling2d_1", "stage 2 output (8×8)") +
        mapsHtml("enc/dense_8", "stage 3 SE importances") + mapsHtml("enc/max_pooling2d_2", "stage 3 output (4×4×80 = 1,280 numbers)") },
    r_md: { io: "2 × 1,280 → 2,560", side: "r", title: "Turn-proof combination", what: "The eye's 1,280 numbers for view A and for view B are combined in two ways: their average, (A + B) / 2, and their absolute difference, max(A, B) − min(A, B). Swapping A and B changes neither, so the Reader's answer is the same whichever way up the Fixer drew the digit.",
      why: "The average keeps what both orientations share. The difference keeps how lopsided the digit is, which is what separates, for example, a 6 from a 9 drawn in the same place.",
      layers: ["average", "maximum", "minimum", "subtract", "concatenate_5"] },
    r_spin: { side: "r", title: "Input: spectrum + physics maps", what: "The original spectrum and the same six fixed physics maps as in the Guesser (computed again by the Reader's own frozen layers).", custom: () => physSteps("r"),
      acts: () => `<div class="lx-act"><div class="cap">for the current example</div><div class="lx-maps" id="lx-r-phys"></div></div>`,
      after: () => { const w = $("#lx-r-phys"); const maps = HIO.physicsMaps(e().x); w.innerHTML = Array.from({ length: 7 }, () => `<canvas width="32" height="32" style="width:56px;height:56px"></canvas>`).join(""); const c = $$("canvas", w); drawSpec(c[0], e().x); maps.forEach((m, i) => drawDiv(c[i + 1], m.m)); } },
    r_spec: { io: "32×32×7 → 768", side: "r", title: "Spectrum eye", what: "A narrow copy of the submitted CNN's idea: convolutions with 12, 24 and 48 filters, each stage ending in 2×2 max pooling, down to 4×4×48 = 768 numbers. It looks at the spectrum directly, so it still works when the rebuild is poor.",
      layers: SPEC, acts: () => mapsHtml("spec/max_pooling2d_3", "stage 1 (16×16)") + mapsHtml("spec/max_pooling2d_4", "stage 2 (8×8)") + mapsHtml("spec/max_pooling2d_5", "stage 3 (4×4)") },
    r_e: { side: "r", title: "Input: the fit score e", what: "How well the rebuilt digit's spectrum matches the input (RMS difference, lower is better). It tells the Reader how much to trust the picture.", layers: [],
      acts: () => vecHtml([e().rt_err], "fit score for this example") },
    r_gate: { io: "1 → 2 gates + 2 numbers", side: "r", title: "Two gates", what: "The fit score is turned into two numbers, softsign(50·e) and softsign(150·e), which are sensitive to small and to very small errors. Each gate is a Dense(1) with a sigmoid: 2 weights + 1 bias, giving a value between 0 and 1. The two softsign numbers are also passed straight to the head.",
      layers: ["rescaling_16", "rescaling_17", "activation_33", "activation_34", "concatenate_8", "dense_9", "dense_10"],
      custom: () => { const g = DATA.gates, f = x => x.toFixed(3); return `<p class="small">Learned values: picture gate = sigmoid(${f(g.pic.w[0])}·s₅₀ + ${f(g.pic.w[1])}·s₁₅₀ + ${f(g.pic.b)}); spectrum gate = sigmoid(${f(g.spec.w[0])}·s₅₀ + ${f(g.spec.w[1])}·s₁₅₀ + ${f(g.spec.b)}).
        For this example: picture gate <b>${e().g_pic.toFixed(2)}</b>, spectrum gate <b>${e().g_spec.toFixed(2)}</b>. The chart further down shows them for every fit score.</p>`; } },
    r_join: { io: "2,560 + 768 + 2 → 3,330", side: "r", title: "Multiply by the gates, then join", what: "The 2,560 picture numbers are multiplied by the picture gate, the 768 spectrum numbers by the spectrum gate, and both are joined with the two softsign numbers: 3,330 numbers in total.",
      layers: ["multiply_5", "multiply_6", "concatenate_9"] },
    r_head: { io: "3,330 → 9", side: "r", title: "Head: nine probabilities", what: "Dropout, then a single Dense layer with 9 outputs and softmax. Each class has its own 3,330 weights: its score is a weighted sum of all features, and softmax turns the 9 scores into probabilities.",
      layers: ["dropout", "probs"], acts: () => `<div class="lx-act"><div class="cap">for the current example</div><div class="bars" id="lx-r-bars" style="max-width:420px"></div></div>`,
      after: () => bars($("#lx-r-bars"), e().p, e().junk ? -1 : e().label, "var(--st3)") },
  };
  const ORDER = { g: ["g_in", "g_phys", "g_p1", "g_p2", "g_p3", "g_mh", "g_dh", "g_tu", "g_m", "g_s0"], r: ["r_in", "r_turn", "r_enc", "r_md", "r_spin", "r_spec", "r_e", "r_gate", "r_join", "r_head"] };
  const cur = { g: null, r: null };

  function render(side) {
    const k = cur[side], el = $(`#${side}-lx`), b = BLK[k];
    const groups = side === "g" ? LX.guesser : LX.reader;
    Object.entries(groups).forEach(([kk, g]) => g.classList.toggle("sel", kk === k));
    if (!k) { el.hidden = true; return; }
    const names = b.layers || [];
    const w = sumTr(side, names), inShape = names.length && LI[side][names[0]] ? LI[side][names[0]].in_shape.map(shp).join(" + ") : "", outShape = names.length && LI[side][names[names.length - 1]] ? shp(LI[side][names[names.length - 1]].shape) : "";
    const i = ORDER[side].indexOf(k), prev = ORDER[side][i - 1], next = ORDER[side][i + 1];
    el.innerHTML = `<div class="lx-head"><b>${b.title}</b><span class="sp"></span><button data-go="${prev || ""}" ${prev ? "" : "disabled"} aria-label="previous block">←</button><button data-go="${next || ""}" ${next ? "" : "disabled"} aria-label="next block">→</button><button data-go="" aria-label="close">✕</button></div>
      ${names.length ? `<div class="lx-chips"><span class="chip">${fmt(w)} weights</span><span class="chip">${b.io || inShape + " → " + outShape}</span><span class="chip">${names.length} Keras layer${names.length > 1 ? "s" : ""}</span></div>` : ""}
      <p>${b.what}</p>${b.why ? `<p class="small mut">${b.why}</p>` : ""}${b.custom ? b.custom() : ""}
      ${names.length ? `<h4>Layer by layer</h4>${layerTable(side, names)}` : ""}
      ${b.acts ? `<h4>What it produces for the current example (${clsName(e().label)})</h4><div class="lx-acts">${b.acts()}</div>` : ""}`;
    el.hidden = false;
    paintMaps(el);
    if (b.after) b.after();
    $$("button[data-go]", el).forEach(bt => bt.onclick = () => open(side, bt.dataset.go || null));
  }
  function open(side, k) {
    const was = cur[side];
    cur[side] = k === was ? null : k;
    render(side);
    if (cur[side] && !was) $(`#${side}-lx`).scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
  }
  LX.open = open;
  // open a block from elsewhere on the page (the architecture overview) and bring its panel into view
  LX.show = (side, k) => {
    if (cur[side] !== k) { cur[side] = k; render(side); }
    $(`#${side}-lx`).scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
  };
  onExample(() => { if (cur.g) render("g"); if (cur.r) render("r"); });
})();
