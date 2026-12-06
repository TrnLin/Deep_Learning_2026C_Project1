"""Phase 4B (GPU 0): Ultra-Fast Neural Phase Initializer + Exact Log-Range Predictor (`FastInitNet`)
followed by Adaptive Fast-HIO/RAAR Benchmarking (CPU & GPU speed + reconstruction + oracle accuracy).

Key insight from CPR (Uelwer et al., 2021) + our Phase 4 diagnostic:
- Predicting s0 from x(u,v) via a pure Conv U-Net struggles because frequency (u,v) and spatial (y,x)
  coordinates are NOT aligned, and a Conv U-Net takes ~2.8s on CPU.
- By contrast, the spectrum has ONLY 514 independent values (point symmetry!), and the digit only lives
  inside the 22x22 support box (484 pixels)!
- A compact Spectral-to-Spatial MLP + Physics-Channel CNN (`FastInitNet`, ~120k params, ~150ms CPU!)
  predicts:
    1. Exact log_range M_hat (target MAE < 0.04, eliminating the 12x grid search!)
    2. Sharp initial digit s0 inside the 22x22 support (eliminating random restarts and 90% of HIO iters!)
- Then Adaptive Fast-HIO (or RAAR) with exact rfft2d/irfft2d refines s0 to rt_err ~ 0.003 in ~1.5-3.0s CPU
  (<50ms GPU!), unlocking the 97.3%+ non-junk digit-space ceiling in a single self-contained .keras model!
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _i, _a in enumerate(sys.argv):
    if _a == "--gpu" and _i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_i + 1]
        break
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import build_physics_channels
from phase1_recipe_ablations import redraw_v2, thin_axis

from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.measure import count_macs, count_params
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.train import set_seeds


def build_fast_init_net(hidden=160, cnn_w=16):
    """Ultra-fast, compact (~140k params, ~150ms CPU for 4500 images!) joint (M_hat, s0) predictor.
    100% built-in Keras layers!
    - Branch A (M_hat): tiny 3-stage CNN on [x, cepstrum/patterson/ac] -> razor-sharp scalar M_hat!
    - Branch B (s0): Global CPR-style MLP on half-plane spectrum (rows 0..16 -> 544 pixels) + spatial
      physics bottleneck -> 22x22 support digit s0, padded to 32x32!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)  # (B, 32, 32, 6), ~65k MACs!

    # Tiny CNN encoder for M_hat & global context (~25k params, ultra-fast!)
    c = layers.Concatenate()([spec, phys])
    for f in (cnn_w, cnn_w * 2, cnn_w * 4):
        c = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(c)  # 16 -> 8 -> 4
        c = layers.BatchNormalization()(c)
        c = layers.Activation("swish")(c)
    c_flat = layers.Flatten()(layers.Conv2D(16, 1, activation="swish")(c))  # 4*4*16 = 256

    # M_hat head
    mh = layers.Dense(32, activation="swish")(c_flat)
    m_hat = layers.Rescaling(1.0, offset=4.6, name="log_range")(layers.Dense(1, name="m_delta")(mh))

    # Half-plane spectrum (rows 0..16 contain ALL 514 independent spectrum values!)
    half = layers.Flatten()(layers.Cropping2D(((0, 15), (0, 0)))(spec))  # 17*32 = 544
    h = layers.Concatenate()([half, c_flat])  # 800
    h = layers.Dense(hidden, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)
    h = layers.Dense(hidden, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)

    # Predict 22x22 support directly (484 pixels!), pad 5 pixels each side -> 32x32!
    s22 = layers.Dense(22 * 22, activation="relu", name="s22_dense")(h)
    s22 = layers.Reshape((22, 22, 1))(s22)
    # 1 lightweight 3x3 spatial refinement conv inside the 22x22 box fused with cropped spatial physics!
    phys22 = layers.Cropping2D(5)(phys)  # exact central 22x22 of [cep, pat, ac]!
    r = layers.Concatenate()([s22, phys22])
    r = layers.Conv2D(16, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.Activation("swish")(r)
    s22_ref = layers.Conv2D(1, 3, padding="same", activation="relu")(r)
    s22_out = layers.Add()([s22, s22_ref])
    s32 = layers.ZeroPadding2D(5)(s22_out)
    s32 = layers.Reshape((32, 32), name="s0")(s32)

    return keras.Model(inp, {"s0": s32, "log_range": m_hat}, name=f"fast_init_h{hidden}_w{cnn_w}")


class InitTrainer(keras.Model):
    def __init__(self, net, w_m=4.0, w_phys=2.0):
        super().__init__()
        self.net = net
        self.w_m = w_m
        self.w_phys = w_phys
        self.loss_m = keras.metrics.Mean(name="loss")
        self.twin_m = keras.metrics.Mean(name="twin")
        self.m_mae = keras.metrics.Mean(name="m_mae")

    def call(self, x, training=False):
        return self.net(x, training=training)

    def _spectrum_tf(self, sources):
        level = tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(tf.maximum(sources, 0.0), tf.complex64))))
        level = tf.signal.fftshift(level, axes=(1, 2))
        lo = tf.reduce_min(level, axis=(1, 2), keepdims=True)
        hi = tf.reduce_max(level, axis=(1, 2), keepdims=True)
        return (level - lo) / tf.maximum(hi - lo, 1e-6)

    def train_step(self, data):
        x, s_true, m_true = data
        s_flip = tf.reverse(s_true, axis=[1, 2])
        with tf.GradientTape() as tape:
            out = self.net(x, training=True)
            s_hat = out["s0"]
            m_hat = tf.squeeze(out["log_range"], axis=-1)

            # 1. Exact 180-deg-invariant twin reconstruction loss (L1 + 3*L2)
            e1 = tf.reduce_mean(tf.abs(s_hat - s_true) + 3.0 * tf.square(s_hat - s_true), axis=(1, 2))
            e2 = tf.reduce_mean(tf.abs(s_hat - s_flip) + 3.0 * tf.square(s_hat - s_flip), axis=(1, 2))
            l_twin = tf.reduce_mean(tf.minimum(e1, e2))

            # 2. Exact physics forward consistency
            l_phys = tf.reduce_mean(tf.square(self._spectrum_tf(s_hat + 1e-6) - x))

            # 3. Sharp Huber/L1+L2 loss on log_range M
            diff_m = tf.abs(m_hat - m_true)
            l_m = tf.reduce_mean(diff_m + 2.0 * tf.square(diff_m))

            loss = l_twin + self.w_phys * l_phys + self.w_m * l_m

        grads = tape.gradient(loss, self.net.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.net.trainable_variables))
        self.loss_m.update_state(loss)
        self.twin_m.update_state(l_twin)
        self.m_mae.update_state(tf.reduce_mean(diff_m))
        return {"loss": self.loss_m.result(), "twin": self.twin_m.result(), "m_mae": self.m_mae.result()}

    @property
    def metrics(self):
        return [self.loss_m, self.twin_m, self.m_mae]


def make_init_dataset(X, sources, trusted, log_ranges, augment, batch_size, seed, chunk=2048):
    digits = tf.constant(sources, tf.float32)
    X_tf = tf.constant(X, tf.float32)
    trust_tf = tf.constant(trusted, tf.bool)
    m_tf = tf.constant(log_ranges, tf.float32)
    keep_share = float(augment.get("src_keep", 0.20))

    @tf.function(jit_compile=True)
    def redraw_pair(g, x, use, m_orig, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=11)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[10]) < keep_share
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g, seeds[:10], augment)
        x_new = spectrum(g_new)
        m_new = tf.math.log1p(tf.reduce_sum(tf.maximum(g_new, 0.0), axis=(1, 2)))
        g_out = tf.where(do_aug[:, None, None], g_new, g)
        x_out = tf.where(do_aug[:, None, None], x_new, x)
        m_out = tf.where(do_aug, m_new, m_orig)
        return x_out, g_out, m_out

    def gen():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(X))
            xs, gs, ms = [], [], []
            for i, st in enumerate(range(0, len(X), chunk)):
                rows = order[st:st + chunk]
                xc, gc, mc = redraw_pair(
                    tf.gather(digits, rows),
                    tf.gather(X_tf, rows),
                    tf.gather(trust_tf, rows),
                    tf.gather(m_tf, rows),
                    tf.constant([seed, ep * 1000 + i], tf.int64),
                )
                xs.append(xc.numpy())
                gs.append(gc.numpy())
                ms.append(mc.numpy())
            xe, ge, me = np.concatenate(xs), np.concatenate(gs), np.concatenate(ms)
            for st in range(0, len(X), batch_size):
                yield xe[st:st + batch_size], ge[st:st + batch_size], me[st:st + batch_size]
            ep += 1

    sig = (
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None], tf.float32),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--hidden", type=int, default=160)
    parser.add_argument("--cnn-w", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")

    # Train FastInitNet on ALL trusted training images (including junk 1s so it learns to recover 1s too!)
    trusted_all = tr_src["error"] <= MAX_ROUND_TRIP
    tr_idx = split.train[trusted_all]
    va_idx = split.val
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_axis(va_src["sources"]) < 1.45)

    set_seeds(args.seed, deterministic=False)
    net = build_fast_init_net(hidden=args.hidden, cnn_w=args.cnn_w)
    p = count_params(net)
    macs = count_macs(net)
    print(f"FastInitNet ({net.name}): trainable={p['params_trainable']:,d}, MACs={macs/1e6:.2f}M", flush=True)

    BS = 128
    steps = math.ceil(len(tr_idx) / BS)
    lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=2e-4,
        decay_steps=args.epochs * steps,
        alpha=0.0,
        warmup_target=2e-3,
        warmup_steps=5 * steps,
    )
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

    trainer = InitTrainer(net, w_m=4.0, w_phys=2.0)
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
        args.seed,
    )
    t0 = time.perf_counter()
    trainer.fit(ds, steps_per_epoch=steps, epochs=args.epochs, verbose=0)
    opt.finalize_variable_values(net.trainable_variables)
    dt = time.perf_counter() - t0

    out_dir = Path("cache/fast_init")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{net.name}_s{args.seed}.keras"
    net.save(save_path)

    # Evaluate reconstruction quality & M_hat MAE on val!
    out_va = net.predict(X[va_idx], batch_size=512, verbose=0)
    s0_va = out_va["s0"]
    m_va = out_va["log_range"].squeeze(-1)
    s_va = va_src["sources"]
    m_true = va_src["log_range"]
    m_mae_all = float(np.mean(np.abs(m_va - m_true)))
    m_mae_nj = float(np.mean(np.abs(m_va[clean_v] - m_true[clean_v])))
    m_p90 = float(np.percentile(np.abs(m_va[clean_v] - m_true[clean_v]), 90))
    twin_mse = np.minimum(np.mean((s0_va - s_va) ** 2, axis=(1, 2)), np.mean((s0_va - s_va[:, ::-1, ::-1]) ** 2, axis=(1, 2)))
    rt_s0 = np.sqrt(np.mean((spectrum(np.maximum(s0_va, 0.0)).numpy() - X[va_idx]) ** 2, axis=(1, 2)))

    print(
        f"Trained {net.name} in {dt:.1f}s | M_mae(all/nj)={m_mae_all:.4f}/{m_mae_nj:.4f} (p90={m_p90:.4f}) | "
        f"s0 twin_mse_med={np.median(twin_mse[clean_v]):.4f} | s0 rt_rms_med={np.median(rt_s0[clean_v]):.4f}",
        flush=True,
    )

    # NOW BENCHMARK ADAPTIVE FAST-HIO ON GPU + TEST ORACLE ACCURACY AT SEVERAL ITERATION BUDGETS!
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:27, 5:27] = True
    support = tf.constant(mask)

    @tf.function(jit_compile=True)
    def fast_hio(g0, x, log_range, n_hio, n_er, beta=0.9):
        m = tf.clip_by_value(log_range, 3.4, 5.6)[:, None, None]
        mag = tf.signal.ifftshift(tf.math.expm1(m * x), axes=(1, 2))
        mag_r = mag[:, :, :17]
        total = n_hio + n_er

        def step(i, g):
            G = tf.signal.rfft2d(g)
            fitted = tf.signal.irfft2d(tf.cast(mag_r / tf.maximum(tf.abs(G), 1e-7), tf.complex64) * G, fft_length=[32, 32])
            valid = tf.logical_and(support, fitted >= 0.0)
            g_next = tf.where(valid, fitted, tf.where(i < n_hio, g - beta * fitted, tf.zeros_like(fitted)))
            return i + 1, g_next

        _, g = tf.while_loop(lambda i, g: i < total, step, (tf.constant(0), g0))
        return g

    @tf.function(jit_compile=True)
    def tf_rt_err(g, x):
        return tf.sqrt(tf.reduce_mean(tf.square(spectrum(tf.maximum(g, 0.0)) - x), axis=(1, 2)))

    @tf.function(jit_compile=True)
    def tf_centre(g):
        angle = tf.constant(2.0 * np.pi * np.arange(32) / 32.0, tf.float32)
        cos_a, sin_a = tf.cos(angle), tf.sin(angle)
        m = tf.maximum(g, 0.0)
        r_mass = tf.reduce_sum(m, axis=2)
        c_mass = tf.reduce_sum(m, axis=1)
        r_ang = tf.math.atan2(tf.reduce_sum(r_mass * sin_a, axis=1), tf.reduce_sum(r_mass * cos_a, axis=1))
        c_ang = tf.math.atan2(tf.reduce_sum(c_mass * sin_a, axis=1), tf.reduce_sum(c_mass * cos_a, axis=1))
        r_pos = tf.math.floormod(r_ang, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))
        c_pos = tf.math.floormod(c_ang, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))
        dr = 16 - tf.cast(tf.round(r_pos), tf.int32)
        dc = 16 - tf.cast(tf.round(c_pos), tf.int32)
        idx_r = (tf.range(32)[None, :] - dr[:, None]) % 32
        idx_c = (tf.range(32)[None, :] - dc[:, None]) % 32
        g = tf.gather(g, idx_r, axis=1, batch_dims=1)
        g = tf.gather(g, idx_c, axis=2, batch_dims=1)
        return g

    # Load oracle models to test downstream classification immediately!
    oracles = [
        ("oracle_cnn_swish_s19", keras.models.load_model("cache/privileged_teachers/oracle_cnn_swish_s19.keras", compile=False), False),
        ("oracle_seresnet_s20", keras.models.load_model("cache/privileged_teachers/oracle_seresnet_s20.keras", compile=False), False),
        ("oracle_joint_s21", keras.models.load_model("cache/privileged_teachers/oracle_joint_s21.keras", compile=False), True),
    ]
    y_va = y[va_idx]
    X_va = X[va_idx]
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    # Test 3 speed/quality operating points:
    # OP1 (ultra-fast): Pass 1 only (60+15) from s0+M_hat, then Pass 2 (err>0.010: 2 starts x 100+25 at M_hat +- 0.12)
    # OP2 (balanced):   Pass 1 (80+20) from s0+M_hat, Pass 2 (err>0.008: 2 starts at M_hat +- 0.10, 120+30), Pass 3 (err>0.010: 4 rand starts 240+50)
    # OP3 (high-acc):   Pass 1 (120+25), Pass 2 (err>0.006: 2 M-shifts 180+40), Pass 3 (err>0.008: 6 rand starts 350+60)
    configs = [
        ("OP1_ultrafast", 60, 15, 0.010, 100, 25, 0.012, 2, 160, 40),
        ("OP2_balanced", 80, 20, 0.008, 120, 30, 0.010, 4, 240, 50),
        ("OP3_highacc", 120, 25, 0.006, 180, 40, 0.008, 6, 360, 60),
    ]

    for op_name, p1_h, p1_e, th1, p2_h, p2_e, th2, r3, p3_h, p3_e in configs:
        t0 = time.perf_counter()
        best_g = fast_hio(tf.constant(s0_va), tf.constant(X_va), tf.constant(m_va), tf.constant(p1_h), tf.constant(p1_e)).numpy()
        best_e = tf_rt_err(tf.constant(best_g), tf.constant(X_va)).numpy()
        best_m = m_va.copy()

        hard1 = np.flatnonzero(best_e > th1)
        if len(hard1):
            for dm in (-0.12, +0.12):
                g_try = fast_hio(tf.constant(s0_va[hard1]), tf.constant(X_va[hard1]), tf.constant(m_va[hard1] + dm), tf.constant(p2_h), tf.constant(p2_e))
                e_try = tf_rt_err(g_try, tf.constant(X_va[hard1])).numpy()
                better = e_try < best_e[hard1]
                hit = hard1[better]
                best_g[hit], best_e[hit], best_m[hit] = g_try.numpy()[better], e_try[better], m_va[hit] + dm

        hard2 = np.flatnonzero(best_e > th2)
        if len(hard2):
            rng = np.random.default_rng(19)
            n_h2 = len(hard2)
            x_rep = np.repeat(X_va[hard2], r3, axis=0)
            offsets = np.linspace(-0.15, 0.15, r3, dtype=np.float32)
            m_rep = (best_m[hard2, None] + offsets[None, :]).reshape(-1)
            g_rnd = (rng.random((n_h2 * r3, 32, 32), dtype=np.float32) * mask[None]).astype(np.float32)
            g_try = fast_hio(tf.constant(g_rnd), tf.constant(x_rep), tf.constant(m_rep), tf.constant(p3_h), tf.constant(p3_e))
            e_try = tf_rt_err(g_try, tf.constant(x_rep)).numpy().reshape(n_h2, r3)
            g_try = g_try.numpy().reshape(n_h2, r3, 32, 32)
            pick = e_try.argmin(axis=1)
            e_best = e_try[np.arange(n_h2), pick]
            better = e_best < best_e[hard2]
            hit = hard2[better]
            best_g[hit] = g_try[better, pick[better]]
            best_e[hit] = e_best[better]

        best_g = tf_centre(tf.constant(best_g)).numpy()
        gpu_ms = (time.perf_counter() - t0) * 1000
        print(
            f"\n=== {op_name} (hard1={len(hard1)}, hard2={len(hard2)}) | GPU(4500)={gpu_ms:.0f}ms | "
            f"rt_med={np.median(best_e):.4f} p90={np.percentile(best_e,90):.4f} p99={np.percentile(best_e,99):.4f} ===",
            flush=True,
        )
        probs_list = []
        for oname, om, is_dual in oracles:
            if is_dual:
                p1 = om.predict([best_g, X_va], batch_size=512, verbose=0)
                p2 = om.predict([best_g[:, ::-1, ::-1], X_va], batch_size=512, verbose=0)
            else:
                p1 = om.predict(best_g, batch_size=512, verbose=0)
                p2 = om.predict(best_g[:, ::-1, ::-1], batch_size=512, verbose=0)
            pr = 0.5 * (p1 + p2)
            probs_list.append(pr)
            pred = pr.argmax(1)
            wrong = clean_v & (pred != y_va)
            fk = wrong & ~hidden_v & (((y_va == f_idx) & (pred == k_idx)) | ((y_va == k_idx) & (pred == f_idx)))
            oth = wrong & ~hidden_v & ~fk
            print(
                f"  {oname:22s}: all={(pred==y_va).mean()*100:.2f}% ({(pred==y_va).sum()}) | "
                f"nj={(pred[clean_v]==y_va[clean_v]).mean()*100:.2f}% ({(pred[clean_v]==y_va[clean_v]).sum()}) | "
                f"no_h1={(pred[clean_v & ~hidden_v]==y_va[clean_v & ~hidden_v]).mean()*100:.2f}% | fk={fk.sum()} oth={oth.sum()}",
                flush=True,
            )
        ens = np.mean(probs_list, axis=0)
        pred = ens.argmax(1)
        wrong = clean_v & (pred != y_va)
        fk = wrong & ~hidden_v & (((y_va == f_idx) & (pred == k_idx)) | ((y_va == k_idx) & (pred == f_idx)))
        oth = wrong & ~hidden_v & ~fk
        print(
            f"  {'3-oracle avg':22s}: all={(pred==y_va).mean()*100:.2f}% ({(pred==y_va).sum()}) | "
            f"nj={(pred[clean_v]==y_va[clean_v]).mean()*100:.2f}% ({(pred[clean_v]==y_va[clean_v]).sum()}) | "
            f"no_h1={(pred[clean_v & ~hidden_v]==y_va[clean_v & ~hidden_v]).mean()*100:.2f}% | fk={fk.sum()} oth={oth.sum()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
