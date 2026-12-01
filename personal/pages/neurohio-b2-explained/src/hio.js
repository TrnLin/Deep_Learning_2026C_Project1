// The parts of NeuroHIO B2 that have no learned weights, re-implemented in plain JavaScript after
// scripts/research/neuro_physics_hio.py (StaticMultiStartHIOLayer) and architectures.py (build_physics_channels).
// Images are Float32Array(1024), rows then columns; pixel (16, 16) is the centre.
const HIO = (() => {
  const N = 32, C = 16;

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
  const sh = i => { const r = Math.floor(i / N), c = i % N; return ((r + C) % N) * N + (c + C) % N; }; // fftshift index map

  // The dataset's forward model: picture -> minmax(log1p(|fftshift(fft2(max(picture, 0)))|)).
  function spectrum(g) {
    const re = Float64Array.from(g, v => (v > 0 ? v : 0)), im = new Float64Array(N * N);
    fft2(re, im, false);
    const out = new Float32Array(N * N);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < N * N; i++) {
      const v = Math.log1p(Math.hypot(re[i], im[i]));
      out[sh(i)] = v; if (v < lo) lo = v; if (v > hi) hi = v;
    }
    const span = Math.max(hi - lo, 1e-12);
    for (let i = 0; i < out.length; i++) out[i] = (out[i] - lo) / span;
    return out;
  }
  const rms = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s / a.length); };
  const fitError = (g, x) => rms(spectrum(g), x); // the layer's "round-trip error"

  // ---- the solver: Fienup's hybrid input-output (HIO), then error reduction (ER) ----
  const BOX = 22, SUPPORT = new Uint8Array(N * N);
  { const lo = (N - BOX) / 2; for (let r = lo; r < lo + BOX; r++) for (let c = lo; c < lo + BOX; c++) SUPPORT[r * N + c] = 1; }

  // Measured magnitudes |G| = expm1(M * x), in unshifted frequency order. TensorFlow's rfft2d keeps columns 0..16;
  // the other half follows from |G(u, v)| = |G(-u, -v)|, so it is mirrored from there.
  function magnitudes(x, M) {
    const m = Math.min(5.6, Math.max(3.4, M)), mag = new Float64Array(N * N);
    for (let u = 0; u < N; u++) for (let v = 0; v < N; v++) {
      const [uu, vv] = v <= C ? [u, v] : [(N - u) % N, N - v];
      mag[u * N + v] = Math.expm1(m * x[((uu + C) % N) * N + (vv + C) % N]);
    }
    return mag;
  }
  // A running solver: st.step(k) does k more iterations; st.g is the current picture.
  function solver(g0, x, M, nHio, nEr, beta = 0.9) {
    const mag = magnitudes(x, M), g = Float64Array.from(g0), re = new Float64Array(N * N), im = new Float64Array(N * N);
    const st = { g, it: 0, total: nHio + nEr, nHio, M };
    st.step = k => {
      for (let n = 0; n < k && st.it < st.total; n++, st.it++) {
        re.set(g); im.fill(0);
        fft2(re, im, false);
        for (let i = 0; i < N * N; i++) { const s = mag[i] / Math.max(Math.hypot(re[i], im[i]), 1e-7); re[i] *= s; im[i] *= s; }
        fft2(re, im, true); // same phase as the current picture, measured magnitude
        const hio = st.it < nHio;
        for (let i = 0; i < N * N; i++) {
          const f = re[i];
          g[i] = SUPPORT[i] && f >= 0 ? f : hio ? g[i] - beta * f : 0;
        }
      }
      return st;
    };
    st.picture = () => Float32Array.from(g, v => (v > 0 ? v : 0));
    st.done = () => st.it >= st.total;
    return st;
  }

  // Shift (whole pixels, circularly) so that the centre of mass sits at pixel (16, 16).
  function centre(g) {
    let rs = 0, rc = 0, cs = 0, cc = 0;
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const m = Math.max(g[r * N + c], 0), a = 2 * Math.PI * r / N, b = 2 * Math.PI * c / N;
      rc += m * Math.cos(a); rs += m * Math.sin(a); cc += m * Math.cos(b); cs += m * Math.sin(b);
    }
    const at = (s, c) => ((Math.atan2(s, c) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) * N / (2 * Math.PI);
    const dr = C - Math.round(at(rs, rc)), dc = C - Math.round(at(cs, cc)), out = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) out[((r + dr + 2 * N) % N) * N + (c + dc + 2 * N) % N] = g[r * N + c];
    return out;
  }
  const turn180 = g => { const o = new Float32Array(N * N); for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) o[((N - r) % N) * N + (N - c) % N] = g[r * N + c]; return o; };
  const flip180 = g => Float32Array.from(g, (_, i) => g[N * N - 1 - i]); // tf.reverse(axes 1, 2): what the reader uses

  // The whole fixed stage of B2, round by round. cfg = DATA.hio_cfg; rnd = the layer's three fixed random starts.
  // Returns every attempt so the page can show the tournament.
  function layer(x, s0, M, cfg, rnd) {
    const r1 = [0, -cfg.dm1, cfg.dm1].map(d => {
      const st = solver(s0, x, M + d, cfg.n_hio1, cfg.n_er1, cfg.beta).step(1e9), g = st.picture();
      return { round: 1, start: "guess", M: M + d, g, err: fitError(g, x) };
    });
    const w1 = r1.reduce((a, b) => (b.err < a.err ? b : a));
    const offs = [0, ...Array.from({ length: cfg.r2 - 1 }, (_, k) => -cfg.dm2 + 2 * cfg.dm2 * k / (cfg.r2 - 2))];
    const r2 = offs.map((d, k) => {
      const g0 = k === 0 ? w1.g : rnd[k - 1];
      const st = solver(g0, x, w1.M + d, cfg.n_hio2, cfg.n_er2, cfg.beta).step(1e9), g = st.picture();
      return { round: 2, start: k === 0 ? "round-1 winner" : `random ${k}`, M: w1.M + d, g, err: fitError(g, x) };
    });
    const w2 = r2.reduce((a, b) => (b.err < a.err ? b : a));
    const best = w2.err < w1.err ? w2 : w1;
    return { r1, r2, w1, w2, best, out: centre(best.g), err: best.err };
  }

  // ---- the physics maps the guesser and the spectrum eye read (no weights): softsign(k * map) ----
  // map = fftshift(Re(ifft2(ifftshift(F)))) for F = x (cepstrum), |G|/e^4.6 (Patterson) and its square (autocorrelation).
  function centredIfft(F) {
    const re = new Float64Array(N * N), im = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) re[i] = F[sh(i)]; // ifftshift == fftshift for even N
    fft2(re, im, true);
    const out = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) out[sh(i)] = re[i];
    return out;
  }
  function physicsMaps(x) {
    const sc = Math.exp(-4.6), mag = Float32Array.from(x, v => Math.exp(4.6 * v) * sc - sc);
    const cep = centredIfft(x), pat = centredIfft(mag), ac = centredIfft(Float32Array.from(mag, v => v * v));
    const ss = (a, k) => Float32Array.from(a, v => (k * v) / (1 + Math.abs(k * v)));
    return [
      { key: "cep15", name: "cepstrum, coarse", m: ss(cep, 15) }, { key: "cep120", name: "cepstrum, fine", m: ss(cep, 120) },
      { key: "pat25", name: "Patterson, coarse", m: ss(pat, 25) }, { key: "pat250", name: "Patterson, fine", m: ss(pat, 250) },
      { key: "ac60", name: "autocorr., coarse", m: ss(ac, 60) }, { key: "ac600", name: "autocorr., fine", m: ss(ac, 600) },
    ];
  }

  // Inverse FFT of a spectrum with a chosen phase: what you get if you "just invert" without the phase.
  function invertWithPhase(x, M, phaseFn) {
    const mag = magnitudes(x, M), re = new Float64Array(N * N), im = new Float64Array(N * N);
    for (let i = 0; i < N * N; i++) { const p = phaseFn(i); re[i] = mag[i] * Math.cos(p); im[i] = mag[i] * Math.sin(p); }
    fft2(re, im, true);
    return Float32Array.from(re);
  }
  function phaseOf(g) {
    const re = Float64Array.from(g), im = new Float64Array(N * N);
    fft2(re, im, false);
    return Float64Array.from(re, (v, i) => Math.atan2(im[i], v));
  }

  // RMS distance that forgives the 180-degree twin and a shift of up to two pixels (both are invisible in a spectrum).
  function twinRms(a, b) {
    let best = Infinity;
    for (const cand of [a, turn180(a), flip180(a)])
      for (let dr = -2; dr <= 2; dr++) for (let dc = -2; dc <= 2; dc++) {
        let s = 0;
        for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) s += (cand[((r - dr + N) % N) * N + (c - dc + N) % N] - b[r * N + c]) ** 2;
        best = Math.min(best, Math.sqrt(s / (N * N)));
      }
    return best;
  }

  function rng(seed) { // mulberry32
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  const randomStart = seed => { const u = rng(seed); return Float32Array.from(SUPPORT, s => (s ? u() : 0)); };

  return { N, BOX, SUPPORT, fft2, spectrum, fitError, rms, solver, layer, centre, turn180, flip180, physicsMaps,
    invertWithPhase, phaseOf, twinRms, rng, randomStart };
})();
if (typeof module !== "undefined") module.exports = HIO;
