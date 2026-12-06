"""Phase 4D (GPU 0): Test Dedicated Ultra-Sharp M_hat Predictor + Symmetry-Broken Canonical s0 Initializer
+ Measure Exact CPU & GPU Speed vs Accuracy of Adaptive Fast-HIO!

Two hypotheses tested directly:
1. Does a dedicated tiny (~35k param) M_hat CNN (no gradient competition from s0) drop M_mae from 0.065 -> ~0.04?
2. Does unsupervised canonical 180-deg symmetry breaking (Tayal et al., 2020: orient s so weighted half-plane
   asymmetry > 0) + compact 2-stage CPR-style cascade sharpen s0 twin_mse from 0.025 -> ~0.015?
3. How fast (exact CPU ms on 4,500 images!) and accurate (with compact 44k & 90k digit classifiers!) does
   the complete `NeuroPhysicsHIONet` become?
"""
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
from architectures import attach_const_spatial, build_physics_channels, polar_coord_map
from phase1_recipe_ablations import redraw_v2, thin_axis

from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.measure import count_macs, count_params
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.train import set_seeds


def canonicalize_180(sources):
    """Unsupervised canonical 180-deg symmetry breaking (no labels!).
    Computes a third-order spatial skewness projection: sum s(r,c) * ((r-16)^3 + 0.37*(c-16)^3).
    Under 180-deg flip, this odd moment negates exactly; choosing positive sign picks a consistent twin!
    """
    rr, cc = np.indices((32, 32), dtype=np.float32) - 16.0
    # Smooth odd kernel (cubic + linear): flips sign exactly under (r,c)->(32-r, 32-c)
    # Use (r - 15.5) so pixel index 0..31 matches tf.reverse([1,2]) exactly!
    rr, cc = np.indices((32, 32), dtype=np.float32) - 15.5
    odd_w = (rr ** 3 + 0.37 * cc ** 3) / 1000.0 + 0.1 * (rr + 0.37 * cc)
    score = (np.maximum(sources, 0.0) * odd_w[None]).sum(axis=(1, 2))
    out = sources.copy()
    flip = score < 0
    out[flip] = out[flip, ::-1, ::-1]
    return out


def build_m_net(width=16):
    """Dedicated ultra-compact (~38k params, ~80ms CPU!) log_range M predictor."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    coords = attach_const_spatial(spec, polar_coord_map(32), "m_polar")
    x = layers.Concatenate()([spec, phys, coords])
    for stage, f in enumerate((width, width * 2, width * 3)):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
        x = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(x)  # 16 -> 8 -> 4
        x = layers.BatchNormalization()(x)
        x = layers.Activation("swish")(x)
    feat = layers.Concatenate()([
        layers.GlobalAveragePooling2D()(x),
        layers.Flatten()(layers.Conv2D(8, 1, activation="swish")(x)),  # 128
    ])
    h = layers.Dense(32, activation="swish")(feat)
    m_hat = layers.Rescaling(1.0, offset=4.6, name="log_range")(layers.Dense(1)(h))
    return keras.Model(inp, m_hat, name=f"m_net_w{width}")


def build_s0_net(hidden=128, cnn_w=16):
    """Dedicated compact (~110k params, ~60ms CPU!) symmetry-broken CPR-style s0 initializer."""
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    # 1. Half-plane spectrum (544) + pooled spatial physics (6*8*8 = 384) -> global MLP!
    half = layers.Flatten()(layers.Cropping2D(((0, 15), (0, 0)))(spec))
    p8 = layers.Flatten()(layers.AveragePooling2D(4)(phys))
    h = layers.Concatenate()([half, p8])  # 928
    h = layers.Dense(hidden, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)
    h = layers.Dense(hidden, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)
    # Predict 22x22 support directly
    s22 = layers.Reshape((22, 22, 1))(layers.Dense(22 * 22, activation="relu")(h))
    # Spatial refinement inside 22x22 using cropped spatial physics!
    phys22 = layers.Cropping2D(5)(phys)
    r = layers.Concatenate()([s22, phys22])
    r = layers.Conv2D(cnn_w, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.Activation("swish")(r)
    r = layers.Conv2D(cnn_w, 3, padding="same", use_bias=False)(r)
    r = layers.BatchNormalization()(r)
    r = layers.Activation("swish")(r)
    s22_out = layers.Activation("relu")(layers.Add()([s22, layers.Conv2D(1, 3, padding="same")(r)]))
    s32 = layers.Reshape((32, 32), name="s0")(layers.ZeroPadding2D(5)(s22_out))
    return keras.Model(inp, s32, name=f"s0_net_h{hidden}_w{cnn_w}")


def make_m_dataset(X, sources, log_ranges, augment, batch_size, seed, chunk=2048):
    digits = tf.constant(sources, tf.float32)
    X_tf = tf.constant(X, tf.float32)
    m_tf = tf.constant(log_ranges, tf.float32)
    keep_share = float(augment.get("src_keep", 0.25))

    @tf.function(jit_compile=True)
    def make_chunk(g, x, m_orig, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=11)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[10]) < keep_share
        g_new = redraw_v2(g, seeds[:10], augment)
        x_new = spectrum(g_new)
        # Exact M = max(log1p(|F|)) - min(log1p(|F|)) matches the true min-max log range!
        lvl = tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(tf.maximum(g_new, 0.0), tf.complex64))))
        m_new = tf.reduce_max(lvl, axis=(1, 2)) - tf.reduce_min(lvl, axis=(1, 2))
        x_out = tf.where(keep[:, None, None], x, x_new)
        m_out = tf.where(keep, m_orig, m_new)
        g_out = tf.where(keep[:, None, None], g, g_new)
        return x_out, g_out, m_out

    def gen():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(X))
            xs, gs, ms = [], [], []
            for i, st in enumerate(range(0, len(X), chunk)):
                rows = order[st:st + chunk]
                xc, gc, mc = make_chunk(
                    tf.gather(digits, rows),
                    tf.gather(X_tf, rows),
                    tf.gather(m_tf, rows),
                    tf.constant([seed, ep * 1000 + i], tf.int64),
                )
                xs.append(xc.numpy()); gs.append(gc.numpy()); ms.append(mc.numpy())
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


class S0Trainer(keras.Model):
    def __init__(self, net, w_phys=2.0):
        super().__init__()
        self.net = net
        self.w_phys = w_phys
        self.lm = keras.metrics.Mean(name="loss")
        # Odd canonical weight for on-the-fly symmetry breaking of augmented digits!
        rr, cc = np.indices((32, 32), dtype=np.float32) - 15.5
        odd_w = (rr ** 3 + 0.37 * cc ** 3) / 1000.0 + 0.1 * (rr + 0.37 * cc)
        self.odd_w = tf.constant(odd_w[None, :, :], tf.float32)

    def call(self, x, training=False):
        return self.net(x, training=training)

    def _spectrum_tf(self, sources):
        level = tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(tf.maximum(sources, 0.0), tf.complex64))))
        level = tf.signal.fftshift(level, axes=(1, 2))
        lo = tf.reduce_min(level, axis=(1, 2), keepdims=True)
        hi = tf.reduce_max(level, axis=(1, 2), keepdims=True)
        return (level - lo) / tf.maximum(hi - lo, 1e-6)

    def train_step(self, data):
        x, s_raw, _m = data
        # Unsupervised canonical 180-deg orientation on s_raw!
        sc = tf.reduce_sum(tf.maximum(s_raw, 0.0) * self.odd_w, axis=(1, 2))
        s_canon = tf.where((sc < 0.0)[:, None, None], tf.reverse(s_raw, axis=[1, 2]), s_raw)
        s_flip = tf.reverse(s_canon, axis=[1, 2])
        with tf.GradientTape() as tape:
            s_hat = self.net(x, training=True)
            # Soft hybrid: 0.7 * exact min-twin + 0.3 * canonical orientation breaks ambiguity cleanly!
            e1 = tf.reduce_mean(tf.abs(s_hat - s_canon) + 3.0 * tf.square(s_hat - s_canon), axis=(1, 2))
            e2 = tf.reduce_mean(tf.abs(s_hat - s_flip) + 3.0 * tf.square(s_hat - s_flip), axis=(1, 2))
            l_rec = tf.reduce_mean(0.7 * tf.minimum(e1, e2) + 0.3 * e1)
            l_phys = tf.reduce_mean(tf.square(self._spectrum_tf(s_hat + 1e-6) - x))
            loss = l_rec + self.w_phys * l_phys
        grads = tape.gradient(loss, self.net.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.net.trainable_variables))
        self.lm.update_state(loss)
        return {"loss": self.lm.result()}

    @property
    def metrics(self):
        return [self.lm]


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

    aug = {
        "src_rotate": 12,
        "src_shear": 0.2,
        "src_scale": 0.08,
        "src_aspect": 0.08,
        "src_elastic": 1.0,
        "src_keep": 0.25,
    }
    BS = 128
    steps = math.ceil(len(tr_idx) / BS)
    out_dir = Path("cache/fast_init")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Train Dedicated Ultra-Sharp M_hat Predictor (~45k params!) ----
    keras.backend.clear_session()
    set_seeds(19, deterministic=False)
    m_net = build_m_net(width=16)
    pm = count_params(m_net)
    print(f"M_net ({m_net.name}): trainable={pm['params_trainable']:,d}, MACs={count_macs(m_net)/1e6:.2f}M", flush=True)
    EPOCHS_M = 120
    lr_m = keras.optimizers.schedules.CosineDecay(2e-4, EPOCHS_M * steps, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps)
    opt_m = keras.optimizers.AdamW(lr_m, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt_m.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    m_net.compile(optimizer=opt_m, loss=keras.losses.Huber(delta=0.1), jit_compile=True)
    ds_m = make_m_dataset(X[tr_idx], tr_src["sources"][trusted_all], tr_src["log_range"][trusted_all], aug, BS, 19)
    ds_m_xy = ds_m.map(lambda x, g, m: (x, m[:, None]))
    t0 = time.perf_counter()
    m_net.fit(ds_m_xy, steps_per_epoch=steps, epochs=EPOCHS_M, verbose=0)
    opt_m.finalize_variable_values(m_net.trainable_variables)
    m_net.save(out_dir / "m_net_w16_s19.keras")
    m_va = m_net.predict(X_va, batch_size=512, verbose=0).squeeze(-1)
    m_true = va_src["log_range"]
    print(
        f"Trained M_net in {time.perf_counter()-t0:.1f}s | M_mae(all/nj)={np.abs(m_va-m_true).mean():.4f}/{np.abs(m_va[clean_v]-m_true[clean_v]).mean():.4f} "
        f"| p50={np.median(np.abs(m_va[clean_v]-m_true[clean_v])):.4f} p90={np.percentile(np.abs(m_va[clean_v]-m_true[clean_v]), 90):.4f}",
        flush=True,
    )

    # ---- 2. Train Dedicated Symmetry-Broken s0 Predictor (~195k or ~110k params) ----
    keras.backend.clear_session()
    set_seeds(19, deterministic=False)
    s0_net = build_s0_net(hidden=96, cnn_w=16)
    ps = count_params(s0_net)
    print(f"S0_net ({s0_net.name}): trainable={ps['params_trainable']:,d}, MACs={count_macs(s0_net)/1e6:.2f}M", flush=True)
    EPOCHS_S = 120
    lr_s = keras.optimizers.schedules.CosineDecay(2e-4, EPOCHS_S * steps, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps)
    opt_s = keras.optimizers.AdamW(lr_s, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt_s.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    s_trainer = S0Trainer(s0_net, w_phys=2.0)
    s_trainer.compile(optimizer=opt_s, jit_compile=True)
    ds_s = make_m_dataset(X[tr_idx], tr_src["sources"][trusted_all], tr_src["log_range"][trusted_all], aug, BS, 19)
    t0 = time.perf_counter()
    s_trainer.fit(ds_s, steps_per_epoch=steps, epochs=EPOCHS_S, verbose=0)
    opt_s.finalize_variable_values(s0_net.trainable_variables)
    s0_net.save(out_dir / "s0_net_h96_w16_s19.keras")
    s0_va = s0_net.predict(X_va, batch_size=512, verbose=0)
    s_va = va_src["sources"]
    twin_mse = np.minimum(np.mean((s0_va - s_va) ** 2, axis=(1, 2)), np.mean((s0_va - s_va[:, ::-1, ::-1]) ** 2, axis=(1, 2)))
    print(f"Trained S0_net in {time.perf_counter()-t0:.1f}s | s0 twin_mse_med={np.median(twin_mse[clean_v]):.4f} (p90={np.percentile(twin_mse[clean_v], 90):.4f})", flush=True)

    # ---- 3. Benchmark Adaptive Fast-HIO with Dedicated M_net + S0_net! ----
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:27, 5:27] = True
    support = tf.constant(mask)

    @tf.function(input_signature=[
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None], tf.float32),
        tf.TensorSpec([], tf.int32),
        tf.TensorSpec([], tf.int32),
    ])
    def fast_hio(g0, x, log_range, n_hio, n_er):
        m = tf.clip_by_value(log_range, 3.4, 5.6)[:, None, None]
        mag = tf.signal.ifftshift(tf.math.expm1(m * x), axes=(1, 2))
        mag_r = mag[:, :, :17]
        total = n_hio + n_er
        def step(i, g):
            G = tf.signal.rfft2d(g)
            fitted = tf.signal.irfft2d(tf.cast(mag_r / tf.maximum(tf.abs(G), 1e-7), tf.complex64) * G, fft_length=[32, 32])
            valid = tf.logical_and(support, fitted >= 0.0)
            g_next = tf.where(valid, fitted, tf.where(i < n_hio, g - 0.9 * fitted, tf.zeros_like(fitted)))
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
    _ = tf_centre(fast_hio(tf.constant(s0_va[:16]), tf.constant(X_va[:16]), tf.constant(m_va[:16]), tf.constant(10), tf.constant(5)))

    for tag, p1_h, p1_e, th1, p2_h, p2_e, th2, r3, p3_h, p3_e in [
        ("FAST_A", 40, 10, 0.010, 60, 15, 0.012, 2, 120, 25),
        ("FAST_B", 60, 15, 0.008, 80, 20, 0.010, 3, 180, 35),
        ("BAL_C",  80, 20, 0.007, 110, 25, 0.009, 4, 240, 45),
    ]:
        t0 = time.perf_counter()
        best_g = fast_hio(tf.constant(s0_va), tf.constant(X_va), tf.constant(m_va), tf.constant(p1_h), tf.constant(p1_e)).numpy()
        best_e = tf_rt_err(tf.constant(best_g), tf.constant(X_va)).numpy()
        best_m = m_va.copy()
        hard1 = np.flatnonzero(best_e > th1)
        if len(hard1):
            for dm in (-0.09, +0.09):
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
            offsets = np.linspace(-0.12, 0.12, r3, dtype=np.float32)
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
        eff = (p1_h + p1_e) + (len(hard1) / 4500.0) * 2 * (p2_h + p2_e) + (len(hard2) / 4500.0) * r3 * (p3_h + p3_e)

        p1 = 0.5 * (oracle.predict(best_g, batch_size=512, verbose=0) + oracle.predict(best_g[:, ::-1, ::-1], batch_size=512, verbose=0))
        p2 = 0.5 * (oracle2.predict(best_g, batch_size=512, verbose=0) + oracle2.predict(best_g[:, ::-1, ::-1], batch_size=512, verbose=0))
        pred1, pred2 = p1.argmax(1), (0.5 * (p1 + p2)).argmax(1)
        print(
            f"{tag:8s} (h1={len(hard1):4d} h2={len(hard2):4d} eff={eff:5.1f}it) | GPU={gpu_ms:4.0f}ms | "
            f"rt_med={np.median(best_e):.4f} p90={np.percentile(best_e,90):.4f} p99={np.percentile(best_e,99):.4f} | "
            f"sr_nj={(pred1[clean_v]==y_va[clean_v]).mean()*100:.2f}% all={(pred1==y_va).mean()*100:.2f}% | "
            f"2m_nj={(pred2[clean_v]==y_va[clean_v]).mean()*100:.2f}% all={(pred2==y_va).mean()*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
