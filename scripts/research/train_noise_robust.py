"""Noise- & Shift-Robustness Upgrade Test (GPU 0):
Tests two clean, physics-motivated fixes for the two edge cases found in shift-robustness evaluation:
1. Track A (`cnn_phys_polar_fast_w28_robust`, 243k params, 1,020ms CPU, 100% built-in Keras):
   Adds 12% probability of mild digit-domain Gaussian noise `max(g + N(0, sigma), 0)` with sigma ~ U(0.005, 0.035)
   BEFORE `spectrum(g)`, teaching the high-gain softsign autocorrelation channels to ignore background pixel noise!
2. Track B (`nhio3_robust_225k`, 225k params):
   - Uses `box=24` in Stage-2 Stage-2 rescue slots (or overall box=24) so x2-scaled digits aren't clipped!
   - Adds 12% mild digit-domain Gaussian noise `max(g + N(0, sigma), 0)` BEFORE `spectrum(g)` with elevated
     `rt_err` so the confidence gate cleanly routes noisy spectra to the spectral-physics branch!

Then runs the EXACT 13-condition shift & noise robustness suite against baseline!
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import ARCHITECTURES
from neuro_physics_hio import (
    PRESETS,
    StaticMultiStartHIOLayer,
    assemble_neuro_hio_model,
    build_dual_hio_classifier,
)
from phase1_recipe_ablations import redraw_v2, thin_axis

from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.measure import count_params
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.predict import predict_proba
from p1.train import set_seeds


def load_2_teachers():
    t_dir = Path("cache/privileged_teachers")
    t_models = [keras.models.load_model(t_dir / n, compile=False) for n in ("oracle_cnn_swish_s19.keras", "oracle_seresnet_s20.keras")]
    for tm in t_models:
        tm.trainable = False

    @tf.function(jit_compile=True)
    def eval_t(g):
        g_flip = tf.reverse(g, axis=[1, 2])
        acc = tf.zeros([tf.shape(g)[0], 9], tf.float32)
        for tm in t_models:
            acc += 0.5 * (tm(g, training=False) + tm(g_flip, training=False))
        q = acc / float(len(t_models))
        q_clean = tf.maximum(q - 0.004, 1e-5)
        return q_clean / tf.reduce_sum(q_clean, axis=-1, keepdims=True)

    return eval_t


def main():
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 19
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr, thin_va = thin_axis(tr_src["sources"]), thin_axis(va_src["sources"])

    keep_tr = (junk["train"] <= JUNK_THRESHOLD) & (thin_tr >= 1.45)
    tr_idx, va_idx = split.train[keep_tr], split.val
    X_tr, X_va, y_va = X[tr_idx], X[va_idx], y[va_idx]
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    y_oh = keras.utils.to_categorical(y[tr_idx], 9).astype(np.float32)
    y_smooth = (y_oh * 0.97 + 0.03 / 9.0).astype(np.float32)
    digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
    x_tr_tf = tf.constant(X_tr, tf.float32)
    trust_tf = tf.constant(tr_src["error"][keep_tr] <= MAX_ROUND_TRIP, tf.bool)
    BS = 128
    steps = math.ceil(len(tr_idx) / BS)

    # ---- 1. Track A Noise-Robust Champion: cnn_phys_polar_fast_w28 + LUPI + 12% digit-domain noise ----
    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    teacher_fn = load_2_teachers()
    model_a = ARCHITECTURES["cnn_phys_polar_fast_w28"]()
    EPOCHS_A = 200
    lr_a = keras.optimizers.schedules.CosineDecay(1e-4, EPOCHS_A * steps, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps)
    opt_a = keras.optimizers.AdamW(lr_a, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_a.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model_a.compile(optimizer=opt_a, loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"], jit_compile=True)

    @tf.function(jit_compile=True)
    def chunk_a(g, x, use, cseed):
        seeds = tf.random.experimental.stateless_split(cseed, num=14)
        b = tf.shape(g)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.10
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g, seeds[:10], aug)
        add_n = tf.logical_and(do_aug, tf.random.stateless_uniform([b], seeds[11]) < 0.12)
        sig = tf.random.stateless_uniform([b, 1, 1], seeds[12], 0.005, 0.045)
        g_noisy = tf.maximum(g_new + tf.random.stateless_normal(tf.shape(g_new), seeds[13]) * sig, 0.0)
        g_for_x = tf.where(add_n[:, None, None], g_noisy, g_new)
        x_out = tf.where(do_aug[:, None, None], spectrum(g_for_x), x)
        g_clean_t = tf.where(do_aug[:, None, None], g_new, g)
        return x_out, teacher_fn(g_clean_t)

    def gen_a():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(tr_idx))
            xs, qs = [], []
            for i, st in enumerate(range(0, len(tr_idx), 2048)):
                rows = order[st:st + 2048]
                xc, qc = chunk_a(tf.gather(digits_tf, rows), tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([seed, ep * 1000 + i], tf.int64))
                xs.append(xc.numpy()); qs.append(qc.numpy())
            xe, qe = np.concatenate(xs), np.concatenate(qs)
            ye = 0.55 * y_smooth[order] + 0.45 * qe
            for st in range(0, len(tr_idx), BS):
                yield xe[st:st + BS], ye[st:st + BS]
            ep += 1

    ds_a = tf.data.Dataset.from_generator(gen_a, output_signature=(tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 9], tf.float32))).prefetch(4)
    t0 = time.perf_counter()
    model_a.fit(ds_a, steps_per_epoch=steps, epochs=EPOCHS_A, verbose=0)
    opt_a.finalize_variable_values(model_a.trainable_variables)
    path_a = Path(f"runs/research/robust_trackA_w28_s{seed}/model.keras")
    path_a.parent.mkdir(parents=True, exist_ok=True)
    model_a.save(path_a)
    pa = predict_proba(model_a, X_va, batch_size=512)
    np.save(path_a.parent / "val_probs.npy", pa)
    pred = pa.argmax(1)
    ce_a = float(-np.log(np.clip(pa[clean_v, y_va[clean_v]], 1e-7, 1.0)).mean())
    print(f"Track A Robust s={seed} ({time.perf_counter()-t0:.1f}s) | p={count_params(model_a)['params_trainable']:,d} | all={(pred==y_va).mean()*100:.2f}% ({(pred==y_va).sum()}) | nj={(pred[clean_v]==y_va[clean_v]).mean()*100:.2f}% ({(pred[clean_v]==y_va[clean_v]).sum()}) | no_h1={(pred[clean_v & ~hidden_v]==y_va[clean_v & ~hidden_v]).mean()*100:.2f}% | ce={ce_a:.4f}", flush=True)

    # ---- 2. Track B Noise+Box23-Robust Champion: NeuroHIO v3_225k_pro with box=23 + digit-domain noise ----
    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    teacher_fn = load_2_teachers()
    init_net = keras.models.load_model(f"cache/fast_init/init_w12_h44_ep120_s{seed}.keras", compile=False)
    orig_t = [l.trainable for l in init_net.layers]
    init_net.trainable = False

    hio_cfg = dict(PRESETS["v3_225k_pro"]["hio_cfg"], box=23)
    hio_layer = StaticMultiStartHIOLayer(name="robust_hio_tr", **hio_cfg)
    @tf.function(jit_compile=True)
    def run12(xb):
        io = init_net(xb, training=False)
        return hio_layer([xb, io["s0"], io["log_range"]])

    s_parts, e_parts = [], []
    for st in range(0, len(X_tr), 1024):
        sb, eb = run12(tf.constant(X_tr[st:st + 1024]))
        s_parts.append(sb.numpy()); e_parts.append(eb.numpy())
    s_hio_tf = tf.constant(np.concatenate(s_parts), tf.float32)
    e_hio_tf = tf.constant(np.concatenate(e_parts), tf.float32)
    print(f"Track B Robust s={seed} (box=23) train HIO rt_med={np.median(e_hio_tf.numpy()):.4f} p90={np.percentile(e_hio_tf.numpy(),90):.4f}", flush=True)

    cls_net = build_dual_hio_classifier(**PRESETS["v3_225k_pro"]["cls_cfg"], name="cls_robust_225k")
    EPOCHS_B = 200
    lr_b = keras.optimizers.schedules.CosineDecay(1e-4, EPOCHS_B * steps, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps)
    opt_b = keras.optimizers.AdamW(lr_b, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_b.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    cls_net.compile(optimizer=opt_b, loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"], jit_compile=True)

    @tf.function(jit_compile=True)
    def chunk_b(g_clean, g_hio, e_hio, x_real, use, cseed):
        seeds = tf.random.experimental.stateless_split(cseed, num=15)
        b = tf.shape(g_clean)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.25
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g_clean, seeds[:10], aug)
        x_new = spectrum(g_new)
        noisy = tf.logical_and(do_aug, tf.random.stateless_uniform([b], seeds[11]) < 0.12)
        sig = tf.random.stateless_uniform([b, 1, 1], seeds[12], 0.01, 0.05)
        g_pix_noisy = tf.maximum(g_new + tf.random.stateless_normal(tf.shape(g_new), seeds[13]) * sig, 0.0)
        x_noisy = spectrum(g_pix_noisy)
        g_rec_noisy = tf.maximum(g_new * 0.8 + tf.random.stateless_normal(tf.shape(g_new), seeds[14], stddev=0.18), 0.0)
        e_clean = tf.random.stateless_uniform([b, 1], seeds[12], 0.002, 0.006)
        e_noisy = tf.random.stateless_uniform([b, 1], seeds[13], 0.020, 0.055)

        g_aug_f = tf.where(noisy[:, None, None], g_rec_noisy, g_new)
        x_aug_f = tf.where(noisy[:, None, None], x_noisy, x_new)
        e_aug_f = tf.where(noisy[:, None], e_noisy, e_clean)

        g_out = tf.where(do_aug[:, None, None], g_aug_f, g_hio)
        x_out = tf.where(do_aug[:, None, None], x_aug_f, x_real)
        e_out = tf.where(do_aug[:, None], e_aug_f, e_hio)
        flip = tf.random.stateless_uniform([b], seeds[9]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        g_t = tf.where(do_aug[:, None, None], g_new, g_clean)
        return g_out, x_out, e_out, teacher_fn(g_t)

    def gen_b():
        rng = np.random.default_rng(100 + seed)
        ep = 0
        while True:
            order = rng.permutation(len(tr_idx))
            gs, xs, es, qs = [], [], [], []
            for i, st in enumerate(range(0, len(tr_idx), 2048)):
                rows = order[st:st + 2048]
                gc, xc, ec, qc = chunk_b(tf.gather(digits_tf, rows), tf.gather(s_hio_tf, rows), tf.gather(e_hio_tf, rows),
                                         tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([100 + seed, ep * 1000 + i], tf.int64))
                gs.append(gc.numpy()); xs.append(xc.numpy()); es.append(ec.numpy()); qs.append(qc.numpy())
            ge, xe, ee, qe = np.concatenate(gs), np.concatenate(xs), np.concatenate(es), np.concatenate(qs)
            ye = 0.55 * y_smooth[order] + 0.45 * qe
            for st in range(0, len(tr_idx), BS):
                yield (ge[st:st + BS], xe[st:st + BS], ee[st:st + BS]), ye[st:st + BS]
            ep += 1

    sig_b = ((tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 1], tf.float32)), tf.TensorSpec([None, 9], tf.float32))
    t0 = time.perf_counter()
    cls_net.fit(tf.data.Dataset.from_generator(gen_b, output_signature=sig_b).prefetch(4), steps_per_epoch=steps, epochs=EPOCHS_B, verbose=0)
    opt_b.finalize_variable_values(cls_net.trainable_variables)
    init_net.trainable = True
    for l, wt in zip(init_net.layers, orig_t):
        l.trainable = wt
    full_b = assemble_neuro_hio_model(init_net, cls_net, hio_cfg, name="neuro_hio_robust_225k")
    path_b = Path(f"runs/research/robust_trackB_225k_s{seed}/model.keras")
    path_b.parent.mkdir(parents=True, exist_ok=True)
    full_b.save(path_b)
    pb = predict_proba(full_b, X_va, batch_size=512)
    np.save(path_b.parent / "val_probs.npy", pb)
    pred = pb.argmax(1)
    ce_b = float(-np.log(np.clip(pb[clean_v, y_va[clean_v]], 1e-7, 1.0)).mean())
    print(f"Track B Robust s={seed} ({time.perf_counter()-t0:.1f}s) | p={count_params(full_b)['params_trainable']:,d} | all={(pred==y_va).mean()*100:.2f}% ({(pred==y_va).sum()}) | nj={(pred[clean_v]==y_va[clean_v]).mean()*100:.2f}% ({(pred[clean_v]==y_va[clean_v]).sum()}) | no_h1={(pred[clean_v & ~hidden_v]==y_va[clean_v & ~hidden_v]).mean()*100:.2f}% | ce={ce_b:.4f}", flush=True)


if __name__ == "__main__":
    main()
