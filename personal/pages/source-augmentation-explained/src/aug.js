// Source-domain augmentation and phase retrieval, re-implemented in plain JavaScript after src/p1/augment.py
// (redraw) and src/p1/phase.py (spectrum, retrieve, centre). Images are Float32Array(1024), rows then columns.
const Aug = (() => {
  const N = 32, C = 16, SUPER = 3, INK_GAIN = 4.0, SIGMA = 4.0, BOX = 22;

  // ---- small seeded random generator (mulberry32) ----
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const normal = () => { let x = 0; while (x === 0) x = u(); return Math.sqrt(-2 * Math.log(x)) * Math.cos(2 * Math.PI * u()); };
    return { u, sym: () => 2 * u() - 1, normal };
  }

  // ---- 32-point FFT (radix 2), applied to rows then columns ----
  const REV = new Uint8Array(N), TW_RE = new Float64Array(N / 2), TW_IM = new Float64Array(N / 2);
  for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < 5; b++) r |= ((i >> b) & 1) << (4 - b); REV[i] = r; }
  for (let i = 0; i < N / 2; i++) { TW_RE[i] = Math.cos(2 * Math.PI * i / N); TW_IM[i] = -Math.sin(2 * Math.PI * i / N); }
  const bufRe = new Float64Array(N), bufIm = new Float64Array(N);
  function fft1(re, im, off, stride, inverse) {
    for (let i = 0; i < N; i++) { bufRe[REV[i]] = re[off + i * stride]; bufIm[REV[i]] = im[off + i * stride]; }
    for (let len = 2; len <= N; len <<= 1) {
      const half = len >> 1, step = N / len;
      for (let s = 0; s < N; s += len)
        for (let k = 0; k < half; k++) {
          const wr = TW_RE[k * step], wi = inverse ? -TW_IM[k * step] : TW_IM[k * step];
          const i = s + k, j = i + half, xr = bufRe[j] * wr - bufIm[j] * wi, xi = bufRe[j] * wi + bufIm[j] * wr;
          bufRe[j] = bufRe[i] - xr; bufIm[j] = bufIm[i] - xi; bufRe[i] += xr; bufIm[i] += xi;
        }
    }
    const scale = inverse ? 1 / N : 1;
    for (let i = 0; i < N; i++) { re[off + i * stride] = bufRe[i] * scale; im[off + i * stride] = bufIm[i] * scale; }
  }
  function fft2(re, im, inverse) {
    for (let r = 0; r < N; r++) fft1(re, im, r * N, 1, inverse);
    for (let c = 0; c < N; c++) fft1(re, im, c, N, inverse);
  }

  // The dataset's forward model: digit -> minmax(log1p(|fftshift(fft2(digit))|)).
  // With `keep` it also returns the unscaled log magnitudes and their range (the "log range" M).
  function spectrum(s, keep) {
    const re = Float64Array.from(s), im = new Float64Array(N * N);
    fft2(re, im, false);
    const out = new Float32Array(N * N);
    let lo = Infinity, hi = -Infinity;
    for (let u = 0; u < N; u++)
      for (let v = 0; v < N; v++) {
        const x = Math.log1p(Math.hypot(re[u * N + v], im[u * N + v]));
        out[((u + C) % N) * N + (v + C) % N] = x; // fftshift: zero frequency to pixel (16, 16)
        if (x < lo) lo = x; if (x > hi) hi = x;
      }
    const level = keep ? Float32Array.from(out) : null, span = Math.max(hi - lo, 1e-12);
    for (let i = 0; i < out.length; i++) out[i] = (out[i] - lo) / span;
    return keep ? { x: out, level, lo, hi } : out;
  }

  // ---- redraw: transform the digit about pixel (16, 16) and draw it again at 32 x 32 ----
  const cubic = t => { t = Math.abs(t); return t <= 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0; };
  function sample(g, r, c) { // cubic interpolation, zero outside the image
    const r0 = Math.floor(r), c0 = Math.floor(c), fr = r - r0, fc = c - c0;
    let out = 0;
    for (let dr = -1; dr <= 2; dr++) {
      const rr = r0 + dr; if (rr < 0 || rr >= N) continue;
      const wr = cubic(fr - dr);
      for (let dc = -1; dc <= 2; dc++) {
        const cc = c0 + dc; if (cc < 0 || cc >= N) continue;
        out += wr * cubic(fc - dc) * g[rr * N + cc];
      }
    }
    return out;
  }
  // p = {theta, shear, size, aspect, amp, stroke, dx, dy}; field = {row, col} at 32 x 32 with unit RMS (or null).
  // opts.plain: sample once per pixel with plain cubic interpolation (no fine grid, no re-inking).
  function redraw(src, p, field, opts = {}) {
    const sx = Math.exp((p.size || 0) + (p.aspect || 0) / 2), sy = Math.exp((p.size || 0) - (p.aspect || 0) / 2);
    const c = Math.cos(p.theta || 0), s = Math.sin(p.theta || 0), h = p.shear || 0;
    // digit map in (x = column, y = row): rotation @ shear @ stretch; output pixels read the inverse-mapped point
    const m00 = c * sx, m01 = (c * h - s) * sy, m10 = s * sx, m11 = (s * h + c) * sy, det = m00 * m11 - m01 * m10;
    const a = m11 / det, b = -m01 / det, d = -m10 / det, e = m00 / det;
    const S = opts.plain ? 1 : SUPER, n = N * S, dx = p.dx || 0, dy = p.dy || 0, amp = field ? (p.amp || 0) : 0;
    const fine = amp ? (S === 1 ? field : resizeField(field, S)) : null;
    let peak = 1e-6; for (let i = 0; i < src.length; i++) if (src[i] > peak) peak = src[i];
    const level = 0.5 + (p.stroke || 0), ink = new Float32Array(n * n);
    for (let r = 0; r < n; r++) {
      const y = (r + 0.5) / S - 0.5 - C - dy;
      for (let q = 0; q < n; q++) {
        const x = (q + 0.5) / S - 0.5 - C - dx;
        let sc = a * x + b * y + C, sr = d * x + e * y + C;
        if (amp) { sr += amp * fine.row[r * n + q]; sc += amp * fine.col[r * n + q]; }
        const v = sample(src, sr, sc);
        ink[r * n + q] = opts.plain ? Math.max(v, 0) : Math.min(1, Math.max(0, (v / peak - level) * INK_GAIN + 0.5));
      }
    }
    if (opts.plain) return ink;
    const out = new Float32Array(N * N);
    for (let r = 0; r < N; r++)
      for (let q = 0; q < N; q++) {
        let sum = 0;
        for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) sum += ink[(r * S + i) * n + q * S + j];
        out[r * N + q] = sum / (S * S) * peak;
      }
    return out;
  }

  // Smooth random displacement field (Simard et al., 2003): Gaussian-smoothed noise, sigma 4 px, unit RMS.
  function makeField(r) {
    const radius = Math.ceil(3 * SIGMA), k = [];
    for (let i = -radius; i <= radius; i++) k.push(Math.exp(-0.5 * (i / SIGMA) ** 2));
    const ks = k.reduce((x, y) => x + y, 0);
    const blur = () => {
      const noise = new Float64Array(N * N), tmp = new Float64Array(N * N), out = new Float32Array(N * N);
      for (let i = 0; i < N * N; i++) noise[i] = r.normal();
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        let s = 0; for (let i = -radius; i <= radius; i++) { const yy = y + i; if (yy >= 0 && yy < N) s += k[i + radius] * noise[yy * N + x]; }
        tmp[y * N + x] = s / ks;
      }
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        let s = 0; for (let i = -radius; i <= radius; i++) { const xx = x + i; if (xx >= 0 && xx < N) s += k[i + radius] * tmp[y * N + xx]; }
        out[y * N + x] = s / ks;
      }
      return out;
    };
    const row = blur(), col = blur();
    let ss = 0; for (let i = 0; i < N * N; i++) ss += row[i] * row[i] + col[i] * col[i];
    const rms = Math.sqrt(ss / (2 * N * N));
    for (let i = 0; i < N * N; i++) { row[i] /= rms; col[i] /= rms; }
    return { row, col };
  }
  function resizeField(field, S) { // bilinear, half-pixel centres (tf.image.resize)
    const n = N * S, up = a => {
      const out = new Float32Array(n * n);
      for (let r = 0; r < n; r++) {
        const y = (r + 0.5) / S - 0.5, y0 = Math.floor(y), fy = y - y0, ya = Math.max(y0, 0), yb = Math.min(Math.ceil(y), N - 1);
        for (let q = 0; q < n; q++) {
          const x = (q + 0.5) / S - 0.5, x0 = Math.floor(x), fx = x - x0, xa = Math.max(x0, 0), xb = Math.min(Math.ceil(x), N - 1);
          const top = a[ya * N + xa] + (a[ya * N + xb] - a[ya * N + xa]) * fx, bot = a[yb * N + xa] + (a[yb * N + xb] - a[yb * N + xa]) * fx;
          out[r * n + q] = top + (bot - top) * fy;
        }
      }
      return out;
    };
    return { row: up(field.row), col: up(field.col) };
  }
  // One random draw, as in training: uniform within each range; k scales every range (1 = the run's setting).
  function draw(r, cfg, k = 1) {
    const rad = Math.PI / 180;
    return { theta: r.sym() * cfg.src_rotate * k * rad, shear: r.sym() * cfg.src_shear * k, size: r.sym() * Math.log1p(cfg.src_scale * k),
      aspect: r.sym() * Math.log1p(cfg.src_aspect * k), amp: r.u() * cfg.src_elastic * k };
  }

  // ---- phase retrieval: Fienup's hybrid input-output, then error reduction ----
  const SUPPORT = new Uint8Array(N * N);
  { const lo = (N - BOX) / 2; for (let r = lo; r < lo + BOX; r++) for (let c = lo; c < lo + BOX; c++) SUPPORT[r * N + c] = 1; }
  function hioStart(x, logRange, r) {
    const mag = new Float64Array(N * N), g = new Float64Array(N * N);
    for (let u = 0; u < N; u++) for (let v = 0; v < N; v++) mag[u * N + v] = Math.expm1(logRange * x[((u + C) % N) * N + (v + C) % N]);
    for (let i = 0; i < N * N; i++) g[i] = SUPPORT[i] ? r.u() : 0;
    return { g, mag, it: 0, re: new Float64Array(N * N), im: new Float64Array(N * N) };
  }
  function hioStep(st, n, nHio = 800, beta = 0.9) {
    const { g, mag, re, im } = st;
    for (let k = 0; k < n; k++, st.it++) {
      re.set(g); im.fill(0);
      fft2(re, im, false);
      for (let i = 0; i < N * N; i++) { const s = mag[i] / Math.max(Math.hypot(re[i], im[i]), 1e-9); re[i] *= s; im[i] *= s; }
      fft2(re, im, true);  // keep the phase of the estimate, impose the measured magnitude
      const hio = st.it < nHio;
      for (let i = 0; i < N * N; i++) g[i] = SUPPORT[i] && re[i] >= 0 ? re[i] : hio ? g[i] - beta * re[i] : 0;
    }
    return st;
  }
  function misfit(st) { // how far the estimate's magnitudes are from the measured ones (relative)
    const re = Float64Array.from(st.g), im = new Float64Array(N * N);
    fft2(re, im, false);
    let num = 0, den = 0;
    for (let i = 0; i < N * N; i++) { const d = Math.hypot(re[i], im[i]) - st.mag[i]; num += d * d; den += st.mag[i] * st.mag[i]; }
    return Math.sqrt(num / den);
  }
  const positive = g => Float32Array.from(g, v => (v > 0 ? v : 0));
  function rms(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s / a.length); }
  // Shift (whole pixels, circularly) so that the centre of mass sits at pixel (16, 16).
  function centre(g) {
    let rs = 0, rc = 0, cs = 0, cc = 0;
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const m = Math.max(g[r * N + c], 0);
      rc += m * Math.cos(2 * Math.PI * r / N); rs += m * Math.sin(2 * Math.PI * r / N);
      cc += m * Math.cos(2 * Math.PI * c / N); cs += m * Math.sin(2 * Math.PI * c / N);
    }
    const at = (s, c) => ((Math.atan2(s, c) + 2 * Math.PI) % (2 * Math.PI)) * N / (2 * Math.PI);
    const dr = C - Math.round(at(rs, rc)), dc = C - Math.round(at(cs, cc)), out = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) out[((r + dr + 2 * N) % N) * N + (c + dc + 2 * N) % N] = g[r * N + c];
    return out;
  }
  // The 180-degree turn about pixel (16, 16): g[i, j] -> g[-i % 32, -j % 32]. It leaves the spectrum unchanged.
  function turn180(g) {
    const out = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) out[((N - r) % N) * N + (N - c) % N] = g[r * N + c];
    return out;
  }
  function roll(g, dr, dc) {
    const out = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) out[((r + dr + 4 * N) % N) * N + (c + dc + 4 * N) % N] = g[r * N + c];
    return out;
  }
  // Mean brightness of a spectrum beyond radius `from` (fine detail), used to compare redrawing methods.
  function outer(x, from = 12) {
    let s = 0, n = 0;
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) if (Math.hypot(r - C, c - C) > from) { s += x[r * N + c]; n++; }
    return s / n;
  }

  return { rng, fft2, spectrum, redraw, makeField, resizeField, draw, hioStart, hioStep, misfit, positive, rms, centre, turn180, roll, outer,
    N, C, SUPER, INK_GAIN, SIGMA, BOX };
})();
if (typeof module !== "undefined") module.exports = Aug;
