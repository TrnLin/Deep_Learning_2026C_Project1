"""On-the-fly training augmentation for centred Fourier-magnitude spectra. The protocol default is none; small
rotations ({"rotate": 10}) are the one adopted setting (ADR-small-centred-rotation-augmentation), the others are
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

The transforms run in the tf.data input pipeline, applied in the order above, to every training image and freshly
every epoch. They never enter the model, so the saved .keras file, parameters and inference time are unchanged.
TensorFlow is imported inside the functions so that ExperimentConfig can validate settings before
select_gpu() runs.
"""

import math

KEYS = ("rotate", "gamma", "noise", "mixup")
SIZE, CENTRE = 32, 16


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


def uses_soft_labels(augment):
    return bool(augment and augment.get("mixup"))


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


def augment_batch(x, y, seed, augment, n_classes):
    """Apply `augment` to one batch. x (B, 32, 32) float32; y integer classes (B,) or one-hot (B, n_classes).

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


def training_dataset(X, y, augment, batch_size, seed, n_classes):
    """Endless, reshuffled-every-epoch, augmented batches; fit with steps_per_epoch = ceil(len(X) / batch_size).

    Batching before repeat() keeps epochs aligned with the un-augmented path (same batches per epoch, a
    smaller last batch). The per-batch seeds come from one endless stream, so they never repeat across epochs.
    """
    import tensorflow as tf

    data = tf.data.Dataset.from_tensor_slices((X, y))
    data = data.shuffle(len(X), seed=seed, reshuffle_each_iteration=True).batch(batch_size).repeat()
    seeds = tf.data.Dataset.random(seed=seed).batch(2)
    data = tf.data.Dataset.zip((data, seeds))
    data = data.map(lambda xy, s: augment_batch(xy[0], xy[1], s, augment, n_classes),
                    num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return data.prefetch(tf.data.AUTOTUNE)
