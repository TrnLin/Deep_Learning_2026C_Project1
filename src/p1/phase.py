"""Phase retrieval: rebuild the source image behind each spectrum, and the forward model that maps it back.

Every dataset image is x = minmax(log1p(|fftshift(fft2(s))|)) of a non-negative 32x32 source image s (EDA §2).
The phase is gone, but s is small (it fits a 22x22 box) and non-negative, and that is enough to recover it with
Fienup's hybrid input-output algorithm (HIO; Fienup, 1982), up to the two changes that leave |F| untouched: a
shift and a 180° turn. The recovered sources are handwritten digits (a=0, b=2, c=3, d=4, e=5, f=6, g=7, h=8,
k=9; the junk bars are the digit 1).

The one unknown of the forward model is the log range M = log1p(sum of s), which the min-max step removed. A
wrong M bends the magnitudes, so no image in the box fits them; M is therefore found per image as the value
with the smallest round-trip error (coarse grid, then two refinements).

Used for training only (p1.augment, the "src_*" settings): the digits are transformed and pushed through
`spectrum` again, which gives new, exactly valid spectra. Nothing here enters the saved model or predict_fn.
TensorFlow is imported inside the functions so that select_gpu() can run first.
"""

import json

import numpy as np

from .config import cache_dir

SIZE, CENTRE = 32, 16
PHASE_PARAMS = {"box": 22, "restarts": 8, "n_hio": 800, "n_er": 100, "beta": 0.9,
                "coarse": (3.8, 5.2, 0.2), "refine": (0.1, 0.05)}
# Round-trip RMS error above which a reconstruction is not trusted (neighbouring images differ by ~0.10, EDA §8.2).
MAX_ROUND_TRIP = 0.02


def retrieval_settings(hio_iterations=None):
    """Copy the frozen phase settings, optionally shortening the inference solver."""
    settings = PHASE_PARAMS.copy()
    if hio_iterations is not None:
        if isinstance(hio_iterations, bool) or not isinstance(hio_iterations, (int, np.integer)) or hio_iterations < 1:
            raise ValueError("hio_iterations must be a positive integer")
        settings["n_hio"] = int(hio_iterations)
    return settings


def spectrum(sources):
    """Forward model: sources (B, 32, 32), non-negative -> spectra exactly as the dataset stores them."""
    import tensorflow as tf

    level = tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(sources, tf.complex64))))
    level = tf.signal.fftshift(level, axes=(1, 2))
    lo = tf.reduce_min(level, axis=(1, 2), keepdims=True)
    hi = tf.reduce_max(level, axis=(1, 2), keepdims=True)
    return (level - lo) / tf.maximum(hi - lo, 1e-12)


def round_trip_error(sources, x):
    """RMS difference per image between spectrum(sources) and the given spectra x."""
    import tensorflow as tf

    return tf.sqrt(tf.reduce_mean((spectrum(sources) - x) ** 2, axis=(1, 2)))


def _iterate():
    """Build the compiled HIO / error-reduction loop once (tf.function objects must outlive a call)."""
    import tensorflow as tf

    @tf.function(jit_compile=True)
    def iterate(g, magnitude, support, n_hio, n_er, beta):
        for i in tf.range(n_hio + n_er):
            G = tf.signal.fft2d(tf.cast(g, tf.complex64))
            # Keep the phase of the estimate, impose the measured magnitude.
            fitted = tf.math.real(tf.signal.ifft2d(tf.cast(magnitude / tf.maximum(tf.abs(G), 1e-9), tf.complex64) * G))
            valid = tf.logical_and(support, fitted >= 0)  # inside the box and non-negative
            # HIO pushes the invalid pixels back with feedback; the last n_er steps just zero them.
            g = tf.where(valid, fitted, tf.where(i < n_hio, g - beta * fitted, tf.zeros_like(fitted)))
        return g

    return iterate


_ITERATE = None


def retrieve(x, log_range, box=22, restarts=8, n_hio=800, n_er=100, beta=0.9, seed=0, shared_starts=False):
    """One retrieval of x (B, 32, 32) for the given log range per image (B,).

    Each image starts from `restarts` random images; the one whose magnitudes fit best is kept.
    shared_starts=False (default, what every cached source and trained model used): one random tensor for the
    whole batch, so an image's starts depend on its position in the batch. shared_starts=True: one
    [restarts, 32, 32] tensor from `seed`, the same for every image, so the result for an image does not
    depend on batch size, chunking or order.
    Returns (sources (B, 32, 32) non-negative, round-trip RMS error (B,)).
    """
    import tensorflow as tf

    global _ITERATE
    if _ITERATE is None:
        _ITERATE = _iterate()
    x = tf.convert_to_tensor(x, tf.float32)
    n = x.shape[0]
    lo = (SIZE - box) // 2
    mask = np.zeros((SIZE, SIZE), bool)
    mask[lo:lo + box, lo:lo + box] = True
    support = tf.constant(mask)
    log_range = tf.cast(log_range, tf.float32)
    magnitude = tf.signal.ifftshift(tf.math.expm1(log_range[:, None, None] * x), axes=(1, 2))
    magnitude = tf.repeat(magnitude, restarts, axis=0)
    if shared_starts:
        start = tf.tile(tf.random.stateless_uniform([restarts, SIZE, SIZE], [seed, 1]), [n, 1, 1])
    else:
        start = tf.random.stateless_uniform([n * restarts, SIZE, SIZE], [seed, 1])
    start = start * tf.cast(support, tf.float32)
    g = _ITERATE(start, magnitude, support, n_hio, n_er, beta)
    misfit = tf.norm(tf.abs(tf.signal.fft2d(tf.cast(g, tf.complex64))) - magnitude, axis=(1, 2))
    best = tf.argmin(tf.reshape(misfit, [n, restarts]), axis=1)
    g = tf.gather(tf.reshape(g, [n, restarts, SIZE, SIZE]), best, batch_dims=1)
    return g, round_trip_error(g, x)


def retrieve_sources(X, chunk=4096, seed=0, coarse=(3.8, 5.2, 0.2), refine=(0.1, 0.05), verbose=False,
                     parallel_scales=False, **kwargs):
    """Sources for all of X (N, 32, 32), searching the log range per image.

    Coarse grid over every image, then for each refinement step d the two neighbours M ± d of each image's
    best value. With shared starts and parallel_scales, chunks of at most 16 images evaluate each
    stage's candidate scales together, keeping the original scale order for ties. Returns
    (sources (N, 32, 32) float32, log range (N,), round-trip RMS error (N,)).
    """
    X = np.asarray(X, dtype=np.float32)
    sources = np.zeros_like(X)
    best_range = np.zeros(len(X), np.float32)
    best_error = np.full(len(X), np.inf, np.float32)

    def attempt(rows, log_range):
        # A 2D range array packs independent scale trials into the GPU batch.
        trial_rows = np.tile(rows, len(log_range)) if log_range.ndim == 2 else rows
        g, error = retrieve(X[trial_rows], log_range.ravel(), seed=seed, **kwargs)
        g, error = g.numpy(), error.numpy()
        if log_range.ndim == 2:
            errors = error.reshape(log_range.shape)
            winner = np.argmin(np.where(np.isnan(errors), np.inf, errors), axis=0)
            select = winner * len(rows) + np.arange(len(rows))
            g, error, log_range = g[select], error[select], log_range.ravel()[select]
        better = error < best_error[rows]
        hit = rows[better]
        sources[hit], best_error[hit], best_range[hit] = g[better], error[better], log_range[better]

    for start in range(0, len(X), chunk):
        rows = np.arange(start, min(start + chunk, len(X)))
        # Shared starts give every repeated spectrum the same initial states.
        # Only pack small batches; a full batch already fills the GPU.
        scales = np.arange(coarse[0], coarse[1] + 1e-6, coarse[2])
        pack = (parallel_scales and kwargs.get("shared_starts", False)
                and len(rows) <= 16 and len(rows) * len(scales) <= 128)
        if pack and len(scales):
            attempt(rows, np.broadcast_to(scales.astype(np.float32)[:, None], (len(scales), len(rows))))
        else:
            for value in scales:
                attempt(rows, np.full(len(rows), value, np.float32))
        for step in refine:
            centre_range = best_range[rows].copy()
            candidates = (centre_range - step, centre_range + step)
            if pack:
                attempt(rows, np.stack(candidates))
            else:
                for candidate in candidates:
                    attempt(rows, candidate)
        if verbose:
            print(f"retrieved {rows[-1] + 1} / {len(X)}: median round-trip error "
                  f"{np.median(best_error[:rows[-1] + 1]):.4f}", flush=True)
    return sources, best_range, best_error


def centre(sources):
    """Shift each source (whole pixels, circularly) so that its centre of mass sits at pixel (16, 16).

    A shift does not change the spectrum; centring lets the augmentation turn and stretch the digit about
    its own middle. The circular mean stays correct when a digit wraps around the edge.
    """
    sources = np.asarray(sources)
    angle = 2 * np.pi * np.arange(SIZE) / SIZE
    mass = np.maximum(sources, 0)
    out = np.empty_like(sources)
    for i, m in enumerate(mass):
        row = np.angle((m.sum(axis=1) * np.exp(1j * angle)).sum()) % (2 * np.pi) * SIZE / (2 * np.pi)
        col = np.angle((m.sum(axis=0) * np.exp(1j * angle)).sum()) % (2 * np.pi) * SIZE / (2 * np.pi)
        out[i] = np.roll(sources[i], (CENTRE - int(round(row)), CENTRE - int(round(col))), axis=(0, 1))
    return out


def sources_for_part(X, split, part="train", use_cache=True, verbose=False):
    """Centred sources of one part of the split (aligned with its index array) and their round-trip errors.

    Labels are never used. Cached in cache/ by split fingerprint and settings (about 5 minutes on one
    RTX A6000 for the 21,000 training images). Returns {"sources": (n, 32, 32), "error": (n,), "log_range": (n,)}.
    Only "train" and "val" are allowed: the hold-out test part stays untouched (ADR-split-70-15-15-holdout).
    """
    if part not in ("train", "val"):
        raise ValueError(f"part must be 'train' or 'val', got {part!r}")
    settings = "_".join(str(v).replace(" ", "") for v in PHASE_PARAMS.values())
    prefix = "sources" if part == "train" else f"sources_{part}"
    path = cache_dir() / f"{prefix}_{split.fingerprint()}_{settings}.npz"
    if use_cache and path.exists():
        with np.load(path) as cached:
            return {name: cached[name] for name in ("sources", "error", "log_range")}
    settings = {k: v for k, v in PHASE_PARAMS.items() if k not in ("coarse", "refine")}
    sources, log_range, error = retrieve_sources(X[getattr(split, part)], coarse=PHASE_PARAMS["coarse"],
                                                 refine=PHASE_PARAMS["refine"], verbose=verbose, **settings)
    result = {"sources": centre(sources), "error": error, "log_range": log_range}
    if use_cache:
        np.savez_compressed(path, **result)
        path.with_suffix(".json").write_text(json.dumps({
            "split": split.fingerprint(), "part": part,
            **{k: list(v) if isinstance(v, tuple) else v for k, v in PHASE_PARAMS.items()},
            "n": int(len(error)), "error_median": float(np.median(error)),
            "error_p99": float(np.percentile(error, 99)), "share_trusted": float(np.mean(error <= MAX_ROUND_TRIP)),
        }, indent=1))
    return result


def sources_for_training(X, split, use_cache=True, verbose=False):
    """Sources of the training split: what the "src_*" augmentation settings use (p1.runner)."""
    return sources_for_part(X, split, "train", use_cache, verbose)
