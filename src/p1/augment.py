"""On-the-fly training augmentation for centred Fourier-magnitude spectra. The protocol default is none; the
source-domain transforms (the "src_*" settings) are the adopted setting (ADR-source-domain-augmentation), which
replaced small spectrum rotations ({"rotate": 10}, ADR-small-centred-rotation-augmentation); the others are
ablations that did not help.

Every image is the centred, log-scaled magnitude spectrum of a real image, min-max scaled to [0, 1], with the
DC term (the maximum) at pixel (16, 16) and point symmetry x[i, j] = x[-i % 32, -j % 32] (EDA §2). Each
transform here stands for a plausible change of the *source* image and keeps those properties:

* "rotate": d   -> rotate by a uniform angle in [-d, d] degrees about pixel (16, 16), the DC term. Rotating
                   the source rotates its spectrum by the same angle, so spiral direction and radial profile
                   stay, and orientation moves only a little (unlike the 90° turns and mirrors EDA §5.4
                   rejects). Cubic interpolation; outside the grid the spectrum wraps, because a DFT
                   is periodic. Then clip, keep the DC term the maximum and min-max again.
* "gamma":  a   -> x ** g, log g uniform in [-log(1 + a), log(1 + a)]: a slightly different log compression.
                   0 and 1 stay fixed, so the image stays min-max scaled.
* "noise":  s   -> add point-symmetric Gaussian noise with standard deviation s (none on the DC term), clip,
                   keep the DC term the maximum, min-max again: a noisier source image.
* "mixup":  α   -> blend each image and its one-hot label with another image of the batch, weight
                   λ ~ Beta(α, α) per image (Zhang et al., 2018). A regulariser, not a valid spectrum: the
                   blend is not min-max scaled again.

Source-domain transforms (the "src_*" settings) work on the handwritten digit behind each spectrum, rebuilt once
by phase retrieval (p1.phase). The digit is turned, slanted, stretched and bent, drawn again, and pushed through
the dataset's own forward model (FFT -> magnitude -> log1p -> min-max), so the result is an exactly valid spectrum
of a new digit rather than an interpolated one:

* "src_rotate": d   -> turn the digit by a uniform angle in [-d, d] degrees.
* "src_shear": h    -> slant it: x += u * y, u uniform in [-h, h].
* "src_scale": a    -> resize it by a factor with log uniform in [-log(1 + a), log(1 + a)].
* "src_aspect": a   -> stretch width against height by a factor drawn the same way.
* "src_elastic": p  -> bend it with a smooth random displacement field (Simard et al., 2003): Gaussian-smoothed
                       noise (sigma 4 px) scaled to an RMS displacement uniform in [0, p] pixels.
* "src_stroke": t   -> thicker or thinner strokes: the ink threshold moves by a uniform amount in [-t, t].
* "src_keep": q     -> leave each image as the original spectrum with probability q.

Images whose reconstruction is not trusted (p1.phase.MAX_ROUND_TRIP) always stay as they are. These settings run
first, on the GPU, once per epoch for the whole training set (source_dataset).

The spectrum-domain transforms run in the tf.data input pipeline, applied in the order above. Every training image
is transformed afresh every epoch. Nothing here enters the model, so the saved .keras file, parameters and
inference time are unchanged.
TensorFlow is imported inside the functions so that ExperimentConfig can validate settings before
select_gpu() runs.
"""

import math

SOURCE_KEYS = ("src_rotate", "src_shear", "src_scale", "src_aspect", "src_elastic", "src_stroke", "src_keep")
KEYS = ("rotate", "gamma", "noise", "mixup") + SOURCE_KEYS
SIZE, CENTRE = 32, 16
# Redrawing a digit: sample it on a grid SUPER times finer, turn the grey levels back into ink with a contrast of
# INK_GAIN about half the stroke height, and average each SUPER x SUPER block. Plain cubic interpolation softens
# the strokes: the spectrum's mean brightness beyond radius 12 falls to x0.82 (x0.73 in the corners). The gain is
# set so that transformed digits match real spectra: with 4.0, every radial band of 2,048 training images stays
# within 1.5% under the affine settings (2.0: x0.92 and x0.89 in the two outer bands; 6.0: x1.04 in the corners).
SUPER, INK_GAIN, ELASTIC_SIGMA = 3, 4.0, 4.0


def check_augment(augment):
    """Validate an augment dict such as {"rotate": 10, "mixup": 0.2}; None or {} means no augmentation."""
    if not augment:
        return
    if not isinstance(augment, dict) or set(augment) - set(KEYS):
        raise ValueError(f"augment must be a dict with keys from {KEYS}, got {augment!r}")
    for key, value in augment.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"augment[{key!r}] must be a positive number, got {value!r}")
    if augment.get("rotate", 0) > 45:
        raise ValueError("rotate is meant for small angles (at most 45 degrees); orientation is a class cue")
    if augment.get("noise", 0) >= 0.5:
        raise ValueError("noise is a standard deviation on [0, 1] images; keep it well below 0.5")
    if augment.get("src_rotate", 0) > 45:
        raise ValueError("src_rotate is meant for small angles (at most 45 degrees)")
    if augment.get("src_keep", 0) >= 1 or augment.get("src_stroke", 0) >= 0.3:
        raise ValueError("src_keep is a probability below 1; src_stroke a threshold shift below 0.3")
    if "src_keep" in augment and not uses_sources(augment):
        raise ValueError("src_keep needs at least one source-domain transform")


def uses_soft_labels(augment):
    return bool(augment and augment.get("mixup"))


def uses_sources(augment):
    """True if any source-domain transform is set, so training needs the reconstructed digits (p1.phase)."""
    return bool(augment and any(key in augment for key in SOURCE_KEYS if key != "src_keep"))


def point_reflect(x):
    """x[:, i, j] -> x[:, -i % 32, -j % 32], the mirror image about the DC term; a spectrum equals its own."""
    import tensorflow as tf

    idx = (-tf.range(SIZE)) % SIZE
    return tf.gather(tf.gather(x, idx, axis=1), idx, axis=2)


def minmax(x):
    import tensorflow as tf

    lo = tf.reduce_min(x, axis=(1, 2), keepdims=True)
    hi = tf.reduce_max(x, axis=(1, 2), keepdims=True)
    return (x - lo) / tf.maximum(hi - lo, 1e-12)


def _cubic(t):
    """Keys' cubic convolution kernel (a = -0.5), the usual 'bicubic'; 1 at 0 and 0 at other integers."""
    import tensorflow as tf

    t = tf.abs(t)
    return tf.where(t <= 1, 1.5 * t ** 3 - 2.5 * t ** 2 + 1,
                    tf.where(t < 2, -0.5 * t ** 3 + 2.5 * t ** 2 - 4 * t + 2, 0.0))


def rotate(x, radians):
    """Rotate each image of x (B, 32, 32) by radians[b] about pixel (16, 16), the DC term.

    Cubic interpolation with periodic indexing (a DFT spectrum repeats every 32 px). Interpolation softens fine
    detail, which test images never have, so the kernel matters. Measured on 2,000 images (mean absolute
    Laplacian within 5 px of the centre, rotated vs original, at 10°): bilinear keeps ×0.54, cubic ×0.72,
    Lanczos-3 ×0.82 but overshoots to 1.10 next to the DC term (cubic 1.025). Cubic is the compromise.
    The pixel at (16, 16) samples exactly itself, so the DC term keeps its value. The interior stays point
    symmetric; row 0 and column 0 (the Nyquist frequency, both -16 and +16) are made symmetric again.
    """
    import tensorflow as tf

    radians = tf.cast(radians, tf.float32)
    grid = tf.range(SIZE, dtype=tf.float32) - CENTRE
    row, col = tf.meshgrid(grid, grid, indexing="ij")
    c, s = tf.cos(radians)[:, None, None], tf.sin(radians)[:, None, None]
    # Output pixel (row, col) samples the input at the inverse-rotated position.
    src_col, src_row = c * col + s * row + CENTRE, -s * col + c * row + CENTRE
    col0, row0 = tf.floor(src_col), tf.floor(src_row)
    fc, fr = src_col - col0, src_row - row0
    col0, row0 = tf.cast(col0, tf.int32), tf.cast(row0, tf.int32)
    b = tf.broadcast_to(tf.range(tf.shape(x)[0])[:, None, None], tf.shape(col0))
    out = tf.zeros_like(src_col)
    for dr in (-1, 0, 1, 2):
        rows, w_row = (row0 + dr) % SIZE, _cubic(fr - dr)
        for dc in (-1, 0, 1, 2):
            taps = tf.gather_nd(x, tf.stack([b, rows, (col0 + dc) % SIZE], axis=-1))
            out += w_row * _cubic(fc - dc) * taps
    return (out + point_reflect(out)) / 2


def settle(x):
    """Clip to [0, 1], keep the DC term the single maximum (as in every real image), min-max scale again."""
    import tensorflow as tf

    dc = tf.one_hot(CENTRE, SIZE)
    dc = dc[:, None] * dc[None, :]
    x = tf.clip_by_value(x, 0.0, 1.0)
    return minmax(tf.minimum(x, 0.999) * (1.0 - dc) + dc)


def _sample(g, src_row, src_col):
    """Cubic interpolation of g (B, 32, 32) at fractional positions (B, H, W); zero outside the image."""
    import tensorflow as tf

    pad = 2  # two rows of zeros all round, so clamped taps of far-away positions read zeros
    width = SIZE + 2 * pad
    shape = tf.shape(src_row)
    flat = tf.reshape(tf.pad(g, [[0, 0], [pad, pad], [pad, pad]]), [shape[0], width * width])
    src_row, src_col = tf.reshape(src_row, [shape[0], -1]), tf.reshape(src_col, [shape[0], -1])
    row0, col0 = tf.floor(src_row), tf.floor(src_col)
    fr, fc = src_row - row0, src_col - col0
    row0, col0 = tf.cast(row0, tf.int32) + pad, tf.cast(col0, tf.int32) + pad
    out = tf.zeros_like(src_row)
    for dr in (-1, 0, 1, 2):
        rows, w_row = tf.clip_by_value(row0 + dr, 0, width - 1) * width, _cubic(fr - dr)
        for dc in (-1, 0, 1, 2):
            taps = tf.gather(flat, rows + tf.clip_by_value(col0 + dc, 0, width - 1), batch_dims=1)
            out += w_row * _cubic(fc - dc) * taps
    return tf.reshape(out, shape)


def redraw(sources, seeds, augment):
    """Transform each source digit (B, 32, 32) about pixel (16, 16) and draw it again at 32 x 32.

    The digit is sampled on a SUPER-times finer grid at the transformed positions, its grey levels are turned
    back into ink, and each SUPER x SUPER block is averaged, which is how a sharp drawing becomes an
    anti-aliased 32 x 32 image. `seeds` is a (7, 2) tensor of stateless seeds.
    """
    import tensorflow as tf

    batch = tf.shape(sources)[0]

    def col_(v):  # per-image value -> broadcastable over the pixel grid
        return v[:, None, None]

    def uniform(i, limit):
        return tf.random.stateless_uniform([batch], seeds[i], -1.0, 1.0) * limit

    theta = uniform(0, math.radians(augment.get("src_rotate", 0.0)))
    shear = uniform(1, augment.get("src_shear", 0.0))
    size = uniform(2, math.log1p(augment.get("src_scale", 0.0)))
    aspect = uniform(3, math.log1p(augment.get("src_aspect", 0.0)))
    sx, sy = tf.exp(size + aspect / 2), tf.exp(size - aspect / 2)
    c, s = tf.cos(theta), tf.sin(theta)
    # Digit map in (x = column, y = row): rotation @ shear @ stretch. Output pixels read the inverse-mapped point.
    m00, m01, m10, m11 = c * sx, (c * shear - s) * sy, s * sx, (s * shear + c) * sy
    det = m00 * m11 - m01 * m10
    fine = (tf.range(SIZE * SUPER, dtype=tf.float32) + 0.5) / SUPER - 0.5 - CENTRE  # fine-grid centres, in pixels
    row, col = tf.meshgrid(fine, fine, indexing="ij")
    src_col = col_(m11 / det) * col + col_(-m01 / det) * row + CENTRE
    src_row = col_(-m10 / det) * col + col_(m00 / det) * row + CENTRE
    if augment.get("src_elastic"):
        radius = int(math.ceil(3 * ELASTIC_SIGMA))
        kernel = [math.exp(-0.5 * (i / ELASTIC_SIGMA) ** 2) for i in range(-radius, radius + 1)]
        kernel = tf.constant([k / sum(kernel) for k in kernel], tf.float32)
        field = tf.random.stateless_normal([batch * 2, SIZE, SIZE, 1], seeds[4])
        field = tf.nn.conv2d(field, kernel[:, None, None, None], 1, "SAME")
        field = tf.nn.conv2d(field, kernel[None, :, None, None], 1, "SAME")
        field = tf.reshape(field, [batch, 2, SIZE, SIZE])
        field /= tf.sqrt(tf.reduce_mean(field ** 2, axis=(1, 2, 3), keepdims=True))  # unit RMS displacement
        field *= (tf.random.stateless_uniform([batch], seeds[5]) * augment["src_elastic"])[:, None, None, None]
        field = tf.image.resize(tf.transpose(field, [0, 2, 3, 1]), (SIZE * SUPER, SIZE * SUPER), method="bilinear")
        src_row += field[..., 0]
        src_col += field[..., 1]
    peak = tf.maximum(tf.reduce_max(sources, axis=(1, 2), keepdims=True), 1e-6)  # stroke height
    level = 0.5 + col_(uniform(6, augment.get("src_stroke", 0.0)))
    ink = tf.clip_by_value((_sample(sources, src_row, src_col) / peak - level) * INK_GAIN + 0.5, 0.0, 1.0)
    return tf.nn.avg_pool2d(ink[..., None], SUPER, SUPER, "VALID")[..., 0] * peak


def augment_batch(x, y, seed, augment, n_classes):
    """Apply the spectrum-domain settings of `augment` to one batch. x (B, 32, 32) float32; y integer classes
    (B,) or one-hot (B, n_classes). The "src_*" settings are applied earlier, by source_dataset.

    `seed` is a stateless seed of shape (2,); one is drawn per batch, so every epoch sees new variants.
    """
    import tensorflow as tf

    seeds = tf.random.experimental.stateless_split(tf.cast(seed, tf.int64), num=5)
    batch = tf.shape(x)[0]
    if augment.get("rotate"):
        limit = math.radians(augment["rotate"])
        x = settle(rotate(x, tf.random.stateless_uniform([batch], seeds[0], -limit, limit)))
    if augment.get("gamma"):
        limit = math.log1p(augment["gamma"])
        g = tf.exp(tf.random.stateless_uniform([batch], seeds[1], -limit, limit))
        x = x ** g[:, None, None]
    if augment.get("noise"):
        n = tf.random.stateless_normal(tf.shape(x), seeds[2], stddev=augment["noise"])
        n = (n + point_reflect(n)) / math.sqrt(2.0)  # symmetric pairs, each pixel still ~N(0, s²)
        dc = tf.one_hot(CENTRE, SIZE)
        n = n * (1.0 - dc[:, None] * dc[None, :])  # the DC term stays the maximum
        x = settle(x + n)
    if augment.get("mixup"):
        alpha = float(augment["mixup"])
        y = tf.one_hot(y, n_classes) if y.shape.rank == 1 else tf.cast(y, tf.float32)
        g1 = tf.random.stateless_gamma([batch], seeds[3], alpha)
        g2 = tf.random.stateless_gamma([batch], tf.reverse(seeds[3], [0]), alpha)
        lam = g1 / (g1 + g2)
        partner = tf.argsort(tf.random.stateless_uniform([batch], seeds[4]))
        x = lam[:, None, None] * x + (1.0 - lam[:, None, None]) * tf.gather(x, partner)
        y = lam[:, None] * y + (1.0 - lam[:, None]) * tf.gather(y, partner)
    return x, y


def training_dataset(X, y, augment, batch_size, seed, n_classes, sources=None, teacher=None):
    """Endless, reshuffled-every-epoch, augmented batches; fit with steps_per_epoch = ceil(len(X) / batch_size).

    Batching before repeat() keeps epochs aligned with the un-augmented path (same batches per epoch, a
    smaller last batch). The per-batch seeds come from one endless stream, so they never repeat across epochs.
    `sources` = {"sources": (N, 32, 32), "trusted": (N,) bool}, aligned with X, for the "src_*" settings.
    `teacher` (a Keras model, "src_*" settings only): the targets become its class probabilities on the very
    images the student sees that epoch (knowledge distillation with a consistent teacher; Beyer et al., 2022).
    """
    import tensorflow as tf

    if teacher is not None and not uses_sources(augment):
        raise ValueError("a teacher is supported with the source-domain settings only")
    later = {k: v for k, v in augment.items() if k not in SOURCE_KEYS}  # the spectrum-domain settings
    if uses_sources(augment):
        if sources is None:
            raise ValueError("source-domain augmentation needs the reconstructed sources (p1.phase)")
        data = source_dataset(X, y, augment, batch_size, seed, sources, teacher=teacher)
        if not later:
            return data.prefetch(4)
    else:
        data = tf.data.Dataset.from_tensor_slices((X, y))
        data = data.shuffle(len(X), seed=seed, reshuffle_each_iteration=True).batch(batch_size).repeat()
    seeds = tf.data.Dataset.random(seed=seed).batch(2)
    data = tf.data.Dataset.zip((data, seeds))
    data = data.map(lambda xy, s: augment_batch(xy[0], xy[1], s, later, n_classes),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return data.prefetch(tf.data.AUTOTUNE)


def source_dataset(X, y, augment, batch_size, seed, sources, chunk=2048, teacher=None):
    """Endless batches for the "src_*" settings, in the same layout as training_dataset.

    At the start of each epoch the whole training set is shuffled and redrawn in chunks on the GPU (about 0.3 s
    for 18,785 images on an RTX A6000; the same work in the tf.data pipeline on the CPU took 12 s, six times the
    training itself). Each chunk gets its own stateless seed (seed, epoch, chunk), so a run is repeatable and
    no epoch sees the same variants twice. With a `teacher`, the targets are its probabilities on the redrawn
    images, computed once per epoch on the GPU.
    """
    import numpy as np
    import tensorflow as tf

    from .phase import spectrum

    X, y = np.asarray(X), np.asarray(y)
    digits, trusted = tf.constant(sources["sources"], tf.float32), np.asarray(sources["trusted"], bool)
    keep_share = float(augment.get("src_keep", 0.0))

    @tf.function(jit_compile=True)
    def redraw_chunk(g, x, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=8)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[7]) < keep_share
        return tf.where(tf.logical_and(use, tf.logical_not(keep))[:, None, None],
                        spectrum(redraw(g, seeds[:7], augment)), x)

    def batches():
        rng = np.random.default_rng(seed)
        epoch = 0
        while True:
            order = rng.permutation(len(X))
            parts = []
            for i, start in enumerate(range(0, len(X), chunk)):
                rows = order[start:start + chunk]
                chunk_seed = tf.constant([seed, epoch * 1000 + i], tf.int64)
                parts.append(redraw_chunk(tf.gather(digits, rows), X[rows], trusted[rows], chunk_seed).numpy())
            x_epoch = np.concatenate(parts)
            if teacher is None:
                y_epoch = y[order]
            else:
                y_epoch = np.concatenate([np.asarray(teacher.predict_on_batch(x_epoch[i:i + 1024]))
                                          for i in range(0, len(x_epoch), 1024)]).astype(np.float32)
            for start in range(0, len(X), batch_size):
                yield x_epoch[start:start + batch_size], y_epoch[start:start + batch_size]
            epoch += 1

    target = (tf.TensorSpec([None, teacher.output_shape[-1]], tf.float32) if teacher is not None
              else tf.TensorSpec([None, *y.shape[1:]], y.dtype))
    signature = (tf.TensorSpec([None, SIZE, SIZE], tf.float32), target)
    return tf.data.Dataset.from_generator(batches, output_signature=signature)
