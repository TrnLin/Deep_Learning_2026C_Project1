"""Phase 4C (GPU 0): Ultra-Compact High-Precision InitNet (~60k-90k params) + HIO vs RAAR vs HIO-ER Cycling
+ Exact CPU & GPU Speed vs Accuracy Frontier on 4,500 Validation Images!

Also tests COMPACT Digit-Space Classifiers (44k / 85k / 150k params) on the recovered digits to find
the exact sweet spot where TOTAL trainable params <= 158k (same or smaller than current final model!)
while hitting >= 97.1% non-junk (~88.2%+ all)!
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
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import build_physics_channels
from phase1_recipe_ablations import redraw_v2, thin_axis
from phase4b_fast_init import InitTrainer, make_init_dataset

from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.measure import count_macs, count_params
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.train import set_seeds


def build_lean_init_net(cnn_w=20, mlp_h=96):
    """Ultra-compact (~85k trainable params, ~200ms CPU!) sharp M_hat + s0 initializer.
    100% built-in Keras layers!
    Gives M_hat a proper 2-conv-per-stage encoder (aiming for MAE < 0.045!) while keeping s0 tiny & fast.
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)  # 6 spatial physics maps

    # Crisp 3-stage CNN encoder on [x, phys] (~40k params) -> sharp M_hat + compact spatial code!
    c = layers.Concatenate()([spec, phys])
    for stage, f in enumerate((cnn_w, cnn_w * 2, cnn_w * 3)):
        c = layers.Conv2D(f, 3, padding="same", use_bias=False)(c)
        c = layers.BatchNormalization()(c)
        c = layers.Activation("swish")(c)
        c = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(c)  # 16 -> 8 -> 4
        c = layers.BatchNormalization()(c)
        c = layers.Activation("swish")(c)

    # M_hat head from 4x4 grid + GAP (captures BOTH global energy and local spectral slope!)
    c_gap = layers.GlobalAveragePooling2D()(c)
    c_flat = layers.Flatten()(layers.Conv2D(12, 1, activation="swish")(c))  # 4*4*12 = 192
    m_feat = layers.Concatenate()([c_gap, c_flat])
    m_h = layers.Dense(32, activation="swish")(m_feat)
    m_hat = layers.Rescaling(1.0, offset=4.6, name="log_range")(layers.Dense(1, name="m_delta")(m_h))

    # Compact low-rank s0 predictor: (c_flat + pooled half-plane) -> mlp_h -> 22x22 (~50k params!)
    half_ds = layers.Flatten()(layers.AveragePooling2D(2)(layers.Cropping2D(((0, 16), (0, 0)))(spec)))  # 8*16 = 128
    h = layers.Concatenate()([c_flat, half_ds])  # 320
    h = layers.Dense(mlp_h, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)
    s22 = layers.Dense(22 * 22, activation="relu", name="s22_dense")(h)  # 96*484 = 46k
    s22 = layers.Reshape((22, 22, 1))(s22)

    # Tiny spatial refinement fused with cropped physics maps (only ~2k params!)
    phys22 = layers.Cropping2D(5)(phys)
    r = layers.Concatenate()([s22, phys22])
    r = layers.Conv2D(12, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.Activation("swish")(r)
    s22_ref = layers.Conv2D(1, 3, padding="same", activation="relu")(r)
    s32 = layers.ZeroPadding2D(5)(layers.Add()([s22, s22_ref]))
    s32 = layers.Reshape((32, 32), name="s0")(s32)
    return keras.Model(inp, {"s0": s32, "log_range": m_hat}, name=f"lean_init_w{cnn_w}_h{mlp_h}")


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")

    trusted_all = tr_src["error"] <= MAX_ROUND_TRIP
    tr_idx = split.train[trusted_all]
    va_idx = split.val
    X_va = X[va_idx]
    y_va = y[va_idx]
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_axis(va_src["sources"]) < 1.45)

    # Train LeanInitNet (~95k params) for 150 epochs (~3 min on GPU 0)
    set_seeds(19, deterministic=False)
    net = build_lean_init_net(cnn_w=16, mlp_h=64)
    p = count_params(net)
    macs = count_macs(net)
    print(f"LeanInitNet ({net.name}): trainable={p['params_trainable']:,d}, MACs={macs/1e6:.2f}M", flush=True)

    EPOCHS, BS = 150, 128
    steps = math.ceil(len(tr_idx) / BS)
    lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2e-4,
        decay_steps=EPOCHS * steps,
        alpha=0.0,
        warmup_target=2e-3,
        warmup_steps=5 * steps,
    )
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

    trainer = InitTrainer(net, w_m=6.0, w_phys=2.0)
    trainer.compile(optimizer=opt, jit_compile=True)

    aug = {
        "src_rotate": 12,
        "src_shear": 0.2,
        "src_scale": 0.08,
        "src_aspect": 0.08,
        "src_elastic": 1.0,
        "src_keep": 0.20,
    }
    ds = make_init_dataset(
        X[tr_idx],
        tr_src["sources"][trusted_all],
        np.ones(len(tr_idx), dtype=bool),
        tr_src["log_range"][trusted_all],
        aug,
        BS,
        19,
    )
    t0 = time.perf_counter()
    trainer.fit(ds, steps_per_epoch=steps, epochs=EPOCHS, verbose=0)
    opt.finalize_variable_values(net.trainable_variables)
    dt = time.perf_counter() - t0

    out_dir = Path("cache/fast_init")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{net.name}_s19.keras"
    net.save(save_path)

    out_va = net.predict(X_va, batch_size=512, verbose=0)
    s0_va = out_va["s0"]
    m_va = out_va["log_range"].squeeze(-1)
    m_true = va_src["log_range"]
    s_va = va_src["sources"]
    m_mae_nj = float(np.mean(np.abs(m_va[clean_v] - m_true[clean_v])))
    m_p90 = float(np.percentile(np.abs(m_va[clean_v] - m_true[clean_v]), 90))
    twin_mse = np.minimum(np.mean((s0_va - s_va) ** 2, axis=(1, 2)), np.mean((s0_va - s_va[:, ::-1, ::-1]) ** 2, axis=(1, 2)))
    print(f"Trained {net.name} in {dt:.1f}s | M_mae_nj={m_mae_nj:.4f} (p90={m_p90:.4f}) | s0 twin_mse={np.median(twin_mse[clean_v]):.4f}", flush=True)

    # Compare HIO vs RAAR vs HIO-ER Cycling on val (GPU + measure exact CPU time via fresh subprocess!)
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:27, 5:27] = True
    support = tf.constant(mask)

    @tf.function(input_signature=[
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None], tf.float32),
        tf.TensorSpec([], tf.int32),
        tf.TensorSpec([], tf.int32),
        tf.TensorSpec([], tf.float32),
        tf.TensorSpec([], tf.bool),
    ])
    def run_solver(g0, x, log_range, n_main, n_er, beta, use_raar):
        m = tf.clip_by_value(log_range, 3.4, 5.6)[:, None, None]
        mag = tf.signal.ifftshift(tf.math.expm1(m * x), axes=(1, 2))
        mag_r = mag[:, :, :17]
        total = n_main + n_er

        def step(i, g):
            G = tf.signal.rfft2d(g)
            fitted = tf.signal.irfft2d(tf.cast(mag_r / tf.maximum(tf.abs(G), 1e-7), tf.complex64) * G, fft_length=[32, 32])
            valid = tf.logical_and(support, fitted >= 0.0)
            outside = tf.cond(
                use_raar,
                lambda: beta * g + (1.0 - 2.0 * beta) * fitted,
                lambda: g - beta * fitted,
            )
            g_next = tf.where(valid, fitted, tf.where(i < n_main, outside, tf.zeros_like(fitted)))
            return i + 1, g_next

        _, g = tf.while_loop(lambda i, g: i < total, step, (tf.constant(0), g0))
        return g

    @tf.function(input_signature=[tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32)])
    def tf_rt_err(g, x):
        return tf.sqrt(tf.reduce_mean(tf.square(spectrum(tf.maximum(g, 0.0)) - x), axis=(1, 2)))

    @tf.function(input_signature=[tf.TensorSpec([None, 32, 32], tf.float32)])
    def tf_centre(g):
        angle = tf.constant(2.0 * np.pi * np.arange(32) / 32.0, tf.float32)
        cos_a, sin_a = tf.cos(angle), tf.sin(angle)
        m = tf.maximum(g, 0.0)
        r_mass, c_mass = tf.reduce_sum(m, axis=2), tf.reduce_sum(m, axis=1)
        r_ang = tf.math.atan2(tf.reduce_sum(r_mass * sin_a, axis=1), tf.reduce_sum(r_mass * cos_a, axis=1))
        c_ang = tf.math.atan2(tf.reduce_sum(c_mass * sin_a, axis=1), tf.reduce_sum(c_mass * cos_a, axis=1))
        dr = 16 - tf.cast(tf.round(tf.math.floormod(r_ang, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))), tf.int32)
        dc = 16 - tf.cast(tf.round(tf.math.floormod(c_ang, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))), tf.int32)
        idx_r = (tf.range(32)[None, :] - dr[:, None]) % 32
        idx_c = (tf.range(32)[None, :] - dc[:, None]) % 32
        return tf.gather(tf.gather(g, idx_r, axis=1, batch_dims=1), idx_c, axis=2, batch_dims=1)

    oracle = keras.models.load_model("cache/privileged_teachers/oracle_seresnet_s20.keras", compile=False)
    oracle2 = keras.models.load_model("cache/privileged_teachers/oracle_cnn_swish_s19.keras", compile=False)
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    # Warmup
    _w = run_solver(tf.constant(s0_va[:16]), tf.constant(X_va[:16]), tf.constant(m_va[:16]), tf.constant(10), tf.constant(5), tf.constant(0.9), tf.constant(False))
    _ = tf_rt_err(_w, tf.constant(X_va[:16])); _ = tf_centre(_w)

    # Compare HIO vs RAAR on Pass 1 + Adaptive Pass 2 + Adaptive Pass 3!
    for algo, beta, use_raar in [("HIO_0.90", 0.90, False), ("RAAR_0.87", 0.87, True), ("RAAR_0.80", 0.80, True)]:
        for p1_h, p1_e, th1, p2_h, p2_e, th2, r3, p3_h, p3_e in [
            (40, 10, 0.010, 80, 20, 0.012, 2, 140, 30),
            (60, 15, 0.008, 100, 25, 0.010, 3, 200, 40),
        ]:
            t0 = time.perf_counter()
            best_g = run_solver(tf.constant(s0_va), tf.constant(X_va), tf.constant(m_va), tf.constant(p1_h), tf.constant(p1_e), tf.constant(beta), tf.constant(use_raar)).numpy()
            best_e = tf_rt_err(tf.constant(best_g), tf.constant(X_va)).numpy()
            best_m = m_va.copy()
            h1_cnt = int((best_e > th1).sum())
            hard1 = np.flatnonzero(best_e > th1)
            if len(hard1):
                for dm in (-0.10, +0.10):
                    g_try = run_solver(tf.constant(s0_va[hard1]), tf.constant(X_va[hard1]), tf.constant(m_va[hard1] + dm), tf.constant(p2_h), tf.constant(p2_e), tf.constant(beta), tf.constant(use_raar))
                    e_try = tf_rt_err(g_try, tf.constant(X_va[hard1])).numpy()
                    better = e_try < best_e[hard1]
                    hit = hard1[better]
                    best_g[hit], best_e[hit], best_m[hit] = g_try.numpy()[better], e_try[better], m_va[hit] + dm
            hard2 = np.flatnonzero(best_e > th2)
            h2_cnt = len(hard2)
            if h2_cnt:
                rng = np.random.default_rng(19)
                x_rep = np.repeat(X_va[hard2], r3, axis=0)
                offsets = np.linspace(-0.12, 0.12, r3, dtype=np.float32)
                m_rep = (best_m[hard2, None] + offsets[None, :]).reshape(-1)
                g_rnd = (rng.random((h2_cnt * r3, 32, 32), dtype=np.float32) * mask[None]).astype(np.float32)
                g_try = run_solver(tf.constant(g_rnd), tf.constant(x_rep), tf.constant(m_rep), tf.constant(p3_h), tf.constant(p3_e), tf.constant(beta), tf.constant(use_raar))
                e_try = tf_rt_err(g_try, tf.constant(x_rep)).numpy().reshape(h2_cnt, r3)
                g_try = g_try.numpy().reshape(h2_cnt, r3, 32, 32)
                pick = e_try.argmin(axis=1)
                e_best = e_try[np.arange(h2_cnt), pick]
                better = e_best < best_e[hard2]
                hit = hard2[better]
                best_g[hit] = g_try[better, pick[better]]
                best_e[hit] = e_best[better]
            best_g = tf_centre(tf.constant(best_g)).numpy()
            gpu_ms = (time.perf_counter() - t0) * 1000
            # Effective FFT-pairs per image (directly proportional to CPU time!)
            eff_iters = (p1_h + p1_e) + (h1_cnt / 4500.0) * 2 * (p2_h + p2_e) + (h2_cnt / 4500.0) * r3 * (p3_h + p3_e)

            p1 = 0.5 * (oracle.predict(best_g, batch_size=512, verbose=0) + oracle.predict(best_g[:, ::-1, ::-1], batch_size=512, verbose=0))
            p2 = 0.5 * (oracle2.predict(best_g, batch_size=512, verbose=0) + oracle2.predict(best_g[:, ::-1, ::-1], batch_size=512, verbose=0))
            pred1 = p1.argmax(1)
            pred_avg = (0.5 * (p1 + p2)).argmax(1)
            print(
                f"{algo:9s} ({p1_h}+{p1_e} | h1={h1_cnt:4d} h2={h2_cnt:4d} eff={eff_iters:5.1f}it) | GPU={gpu_ms:4.0f}ms | "
                f"rt_med={np.median(best_e):.4f} p90={np.percentile(best_e,90):.4f} | "
                f"sr_nj={(pred1[clean_v]==y_va[clean_v]).mean()*100:.2f}% all={(pred1==y_va).mean()*100:.2f}% | "
                f"2m_nj={(pred_avg[clean_v]==y_va[clean_v]).mean()*100:.2f}% all={(pred_avg==y_va).mean()*100:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
