"""Phase 1B (GPU 1): Controlled Training-Recipe & Data-Augmentation Ablations on cnn_base width 32 (seed 19).

Measures the exact effect of each training-only improvement (ZERO change to model params or inference time!):
  R0: Baseline reproduction (cnn_base w32, 100 ep, standard source aug, seed 19)
  R1: + Remove hidden 1s from training (thin_axis < 1.45)
  R2: + src_keep = 0.15 (mix 15% original untouched spectra)
  R3: + Improved redraw (sub-pixel jitter +-0.5px + INK_GAIN jitter [3.2, 5.2] + stroke +-0.03)
  R4: + EMA (0.995) + 5-ep warmup + 200 epochs
  R5: + R1 + R2 + R3 + R4 combined
  R6: + R5 with gentler f/k augmentation (half shear/aspect/elastic on f and k? Wait: test gentler global vs class-aware!)
  R7: + R5 with cooldown (180 ep aug + 20 ep src_keep=0.50 low LR)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf

from p1.augment import ELASTIC_SIGMA, INK_GAIN, SIZE, SUPER, _sample
from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.models.cnn import cnn_base
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.train import set_seeds


def thin_axis(sources):
    g = np.maximum(sources, 0.0).astype(np.float64)
    rows, cols = np.indices((32, 32))
    mass = np.maximum(g.sum(axis=(1, 2)), 1e-12)
    mr = (g * rows).sum(axis=(1, 2)) / mass
    mc = (g * cols).sum(axis=(1, 2)) / mass
    dr, dc = rows[None] - mr[:, None, None], cols[None] - mc[:, None, None]
    a = (g * dr * dr).sum(axis=(1, 2)) / mass
    b = (g * dc * dc).sum(axis=(1, 2)) / mass
    c = (g * dr * dc).sum(axis=(1, 2)) / mass
    disc = np.maximum((a + b) ** 2 / 4 - (a * b - c ** 2), 0.0)
    return np.sqrt(np.maximum((a + b) / 2 - np.sqrt(disc), 0.0))


def redraw_v2(sources, seeds, augment):
    """Enhanced source-domain redraw: adds optional sub-pixel shift, randomized INK_GAIN, elastic sigma jitter."""
    batch = tf.shape(sources)[0]

    def col_(v):
        return v[:, None, None]

    def uniform(i, limit):
        return tf.random.stateless_uniform([batch], seeds[i], -1.0, 1.0) * limit

    theta = uniform(0, math.radians(augment.get("src_rotate", 0.0)))
    shear = uniform(1, augment.get("src_shear", 0.0))
    size = uniform(2, math.log1p(augment.get("src_scale", 0.0)))
    aspect = uniform(3, math.log1p(augment.get("src_aspect", 0.0)))
    sx, sy = tf.exp(size + aspect / 2), tf.exp(size - aspect / 2)
    c, s = tf.cos(theta), tf.sin(theta)
    m00, m01, m10, m11 = c * sx, (c * shear - s) * sy, s * sx, (s * shear + c) * sy
    det = m00 * m11 - m01 * m10
    fine = (tf.range(SIZE * SUPER, dtype=tf.float32) + 0.5) / SUPER - 0.5 - 16
    row, col = tf.meshgrid(fine, fine, indexing="ij")
    src_col = col_(m11 / det) * col + col_(-m01 / det) * row + 16.0
    src_row = col_(-m10 / det) * col + col_(m00 / det) * row + 16.0

    # Optional sub-pixel translation (changes rasterization anti-aliasing and therefore discrete |FFT|!)
    if augment.get("src_subshift", 0.0) > 0:
        src_row += col_(uniform(7, augment["src_subshift"]))
        src_col += col_(uniform(8, augment["src_subshift"]))

    if augment.get("src_elastic", 0.0) > 0:
        radius = int(math.ceil(3 * ELASTIC_SIGMA))
        kernel = [math.exp(-0.5 * (i / ELASTIC_SIGMA) ** 2) for i in range(-radius, radius + 1)]
        kernel = tf.constant([k / sum(kernel) for k in kernel], tf.float32)
        field = tf.random.stateless_normal([batch * 2, SIZE, SIZE, 1], seeds[4])
        field = tf.nn.conv2d(field, kernel[:, None, None, None], 1, "SAME")
        field = tf.nn.conv2d(field, kernel[None, :, None, None], 1, "SAME")
        field = tf.reshape(field, [batch, 2, SIZE, SIZE])
        field /= tf.sqrt(tf.reduce_mean(field ** 2, axis=(1, 2, 3), keepdims=True))
        field *= (tf.random.stateless_uniform([batch], seeds[5]) * augment["src_elastic"])[:, None, None, None]
        field = tf.image.resize(tf.transpose(field, [0, 2, 3, 1]), (SIZE * SUPER, SIZE * SUPER), method="bilinear")
        src_row += field[..., 0]
        src_col += field[..., 1]

    peak = tf.maximum(tf.reduce_max(sources, axis=(1, 2), keepdims=True), 1e-6)
    level = 0.5 + col_(uniform(6, augment.get("src_stroke", 0.0)))
    gain_jit = augment.get("src_gain_jitter", 0.0)
    if gain_jit > 0:
        gain = col_(INK_GAIN * tf.exp(uniform(9, math.log1p(gain_jit))))
    else:
        gain = INK_GAIN
    ink = tf.clip_by_value((_sample(sources, src_row, src_col) / peak - level) * gain + 0.5, 0.0, 1.0)
    return tf.nn.avg_pool2d(ink[..., None], SUPER, SUPER, "VALID")[..., 0] * peak


def make_dataset_v2(X, y_oh, augment, batch_size, seed, sources, trusted, chunk=2048, cooldown_epoch=None, cooldown_keep=0.5):
    digits = tf.constant(sources, tf.float32)
    trust_tf = tf.constant(trusted, tf.bool)
    X_tf = tf.constant(X, tf.float32)
    base_keep = float(augment.get("src_keep", 0.0))

    @tf.function(jit_compile=True)
    def redraw_chunk(g, x, use, chunk_seed, keep_p):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=11)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[10]) < keep_p
        return tf.where(
            tf.logical_and(use, tf.logical_not(keep))[:, None, None],
            spectrum(redraw_v2(g, seeds[:10], augment)),
            x,
        )

    def batches():
        rng = np.random.default_rng(seed)
        epoch = 0
        while True:
            order = rng.permutation(len(X))
            kp = tf.constant(cooldown_keep if (cooldown_epoch is not None and epoch >= cooldown_epoch) else base_keep, tf.float32)
            parts = []
            for i, start in enumerate(range(0, len(X), chunk)):
                rows = order[start:start + chunk]
                chunk_seed = tf.constant([seed, epoch * 1000 + i], tf.int64)
                parts.append(
                    redraw_chunk(
                        tf.gather(digits, rows),
                        tf.gather(X_tf, rows),
                        tf.gather(trust_tf, rows),
                        chunk_seed,
                        kp,
                    ).numpy()
                )
            x_epoch = np.concatenate(parts)
            y_epoch = y_oh[order]
            for start in range(0, len(X), batch_size):
                yield x_epoch[start:start + batch_size], y_epoch[start:start + batch_size]
            epoch += 1

    sig = (tf.TensorSpec([None, SIZE, SIZE], tf.float32), tf.TensorSpec([None, 9], tf.float32))
    return tf.data.Dataset.from_generator(batches, output_signature=sig).prefetch(4)


def run_cfg(name, X, y, split, junk, tr_src, va_src, thin_tr, thin_va, *,
            drop_hidden1=False, augment=None, epochs=100, use_ema=False, warmup=0,
            weight_decay=1e-4, label_smoothing=0.05, seed=19, cooldown_epoch=None):
    keras.backend.clear_session()
    set_seeds(seed)
    model = cnn_base(width=32)

    j_tr = junk["train"] > JUNK_THRESHOLD
    keep_tr = (~j_tr) & (thin_tr >= 1.45) if drop_hidden1 else (~j_tr)
    tr_idx = split.train[keep_tr]
    va_idx = split.val
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)

    BS = 128
    steps = math.ceil(len(tr_idx) / BS)
    if warmup > 0:
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1e-4,
            decay_steps=epochs * steps,
            alpha=0.0,
            warmup_target=1e-3,
            warmup_steps=warmup * steps,
        )
    else:
        lr = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=epochs * steps, alpha=0.0)

    opt = keras.optimizers.AdamW(
        learning_rate=lr,
        weight_decay=weight_decay,
        use_ema=use_ema,
        ema_momentum=0.995 if use_ema else 0.99,
    )
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(
        optimizer=opt,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )

    y_tr_oh = keras.utils.to_categorical(y[tr_idx], 9)
    ds = make_dataset_v2(
        X[tr_idx],
        y_tr_oh,
        augment,
        BS,
        seed,
        tr_src["sources"][keep_tr],
        tr_src["error"][keep_tr] <= MAX_ROUND_TRIP,
        cooldown_epoch=cooldown_epoch,
    )
    t0 = time.perf_counter()
    model.fit(ds, steps_per_epoch=steps, epochs=epochs, verbose=0)
    if use_ema:
        opt.finalize_variable_values(model.trainable_variables)
    dt = time.perf_counter() - t0

    probs = model.predict(X[va_idx], batch_size=512, verbose=0)
    pred = probs.argmax(1)
    yv = y[va_idx]
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")
    wrong = clean_v & (pred != yv)
    fk = wrong & ~hidden_v & (((yv == f_idx) & (pred == k_idx)) | ((yv == k_idx) & (pred == f_idx)))
    other = wrong & ~hidden_v & ~fk
    # Also compute non-junk cross-entropy loss (clean calibration metric!)
    eps = 1e-7
    ce_nj = float(-np.log(np.clip(probs[clean_v, yv[clean_v]], eps, 1.0)).mean())

    res = {
        "name": name,
        "acc_all": float((pred == yv).mean()),
        "correct_all": int((pred == yv).sum()),
        "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()),
        "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
        "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
        "ce_nonjunk": ce_nj,
        "errs_total": int(wrong.sum()),
        "errs_h1": int((wrong & hidden_v).sum()),
        "errs_fk": int(fk.sum()),
        "errs_other": int(other.sum()),
        "seconds": round(dt, 1),
    }
    print(
        f"{name:28s} ({dt:5.1f}s) | all={res['acc_all']*100:5.2f}% ({res['correct_all']}) | "
        f"nj={res['acc_nonjunk']*100:5.2f}% ({res['correct_nonjunk']}) | no_h1={res['acc_no_h1']*100:5.2f}% | "
        f"ce_nj={ce_nj:.4f} | errs={res['errs_total']:3d} (h1={res['errs_h1']:2d}, fk={res['errs_fk']:2d}, oth={res['errs_other']:2d})",
        flush=True,
    )
    return res


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr = thin_axis(tr_src["sources"])
    thin_va = thin_axis(va_src["sources"])

    BASE_AUG = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    V2_AUG = {**BASE_AUG, "src_subshift": 0.5, "src_gain_jitter": 0.25, "src_stroke": 0.03}

    exps = [
        ("R0_baseline_100ep", dict(drop_hidden1=False, augment=BASE_AUG, epochs=100)),
        ("R1_drop_hidden1", dict(drop_hidden1=True, augment=BASE_AUG, epochs=100)),
        ("R2_src_keep_0.15", dict(drop_hidden1=False, augment={**BASE_AUG, "src_keep": 0.15}, epochs=100)),
        ("R3_redraw_v2", dict(drop_hidden1=False, augment=V2_AUG, epochs=100)),
        ("R4_ema_warmup_200ep", dict(drop_hidden1=False, augment=BASE_AUG, epochs=200, use_ema=True, warmup=5)),
        ("R5_all_combined_200ep", dict(drop_hidden1=True, augment={**V2_AUG, "src_keep": 0.15}, epochs=200, use_ema=True, warmup=5)),
        ("R6_all_no_v2_200ep", dict(drop_hidden1=True, augment={**BASE_AUG, "src_keep": 0.15}, epochs=200, use_ema=True, warmup=5)),
        ("R7_all_cooldown_200ep", dict(drop_hidden1=True, augment={**BASE_AUG, "src_keep": 0.10}, epochs=200, use_ema=True, warmup=5, cooldown_epoch=175)),
    ]

    results = []
    for name, kw in exps:
        results.append(run_cfg(name, X, y, split, junk, tr_src, va_src, thin_tr, thin_va, **kw))

    Path("results/research_phase1_recipe.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Wrote results/research_phase1_recipe.json", flush=True)


if __name__ == "__main__":
    main()
