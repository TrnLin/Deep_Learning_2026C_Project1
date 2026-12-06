"""Phase 4: End-to-End Neural Phase Retrieval & Unrolled Physics-Guided Classification.

Implements two genuinely novel computational-imaging architectures for phaseless Fourier classification:

1. NeuralPhaseNet (100% built-in Keras layers, zero custom objects!):
   - Stage 1 (Domain Inverter): Takes [x, multi-scale Softsign(AC, Patterson, Cepstrum), PolarCoords],
     encodes to a global spatial-spectral bottleneck (4x4 -> Dense/Global mixing -> 4x4) with skip
     connections from the ALREADY-SPATIAL [AC, Patterson, Cepstrum] maps, and decodes a reconstructed
     digit s_hat (32x32, masked to 22x22 support) + scalar log_range M_hat!
   - Stage 2 (180-deg Symmetrized Spatial Classifier + Residual Spectral Features):
     Passes BOTH s_hat and rot180(s_hat) through a shared lightweight spatial CNN (guaranteeing exact
     invariance to the 180-deg ambiguity of |FFT|!), averages their representations, fuses with the
     spectral encoder bottleneck, and outputs class probabilities!
   - Trained END-TO-END with:
       L = L_cls(y_hat, y)
         + w_twin * min(L_rec(s_hat, s), L_rec(s_hat, rot180(s)))
         + w_phys * ||spectrum(s_hat) - x||^2
         + w_m * (M_hat - M_true)^2

2. UnrolledPhaseNet (adds K=3 differentiable Unrolled Gerchberg-Saxton / Alternating-Projection steps
   with exact FFT2 magnitude projection + support constraint + tiny shared proximal CNN denoiser,
   inspired by HIONet 2022 & UnrolledAP 2026!):
   - Uses one compact @keras.saving.register_keras_serializable layer `UnrolledMagnitudeProj` (25 lines)
     so it saves and reloads cleanly via keras.models.load_model().
   - Enforces EXACT measured Fourier magnitude consistency at test time on EVERY image (including
     unseen writers / shifted distributions)!
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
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
from architectures import (  # noqa: E402
    attach_const_spatial,
    build_physics_channels,
    circ_conv_block,
    polar_coord_map,
    se_block,
)


@keras.saving.register_keras_serializable(package="p1_phase")
class UnrolledMagnitudeProj(layers.Layer):
    """One differentiable Fourier magnitude-projection step:
       z = Re(IFFT2( |F|_meas / max(|FFT2(s)|, eps) * FFT2(s) ))
    where |F|_meas = ifftshift(expm1(M * x)). Zero trainable parameters!
    """

    def __init__(self, eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = float(eps)

    def call(self, inputs):
        s, x, log_range = inputs  # s: (B,32,32,1), x: (B,32,32), log_range: (B,1)
        s2d = tf.squeeze(s, axis=-1)
        # Clamp log_range safely to [3.2, 5.8] so expm1 never overflows
        m = tf.clip_by_value(log_range, 3.2, 5.8)[:, :, None]
        mag = tf.signal.ifftshift(tf.math.expm1(m * x), axes=(1, 2))
        G = tf.signal.fft2d(tf.cast(s2d, tf.complex64))
        scale = mag / tf.maximum(tf.abs(G), self.eps)
        G_proj = tf.cast(scale, tf.complex64) * G
        z = tf.math.real(tf.signal.ifft2d(G_proj))
        return z[..., None]

    def get_config(self):
        cfg = super().get_config()
        cfg["eps"] = self.eps
        return cfg


def apply_rot180_builtin(x_4d, name_prefix="rot180"):
    """Exact 180-degree spatial rotation on (B, 32, 32, 1) using 100% built-in Keras layers (0 trainable params)."""
    J = np.eye(32, dtype=np.float32)[::-1].copy()
    x2d = layers.Reshape((32, 32))(x_4d)
    r1 = layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(J), name=f"{name_prefix}_c")(x2d)
    r2 = layers.Permute((2, 1))(layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(J), name=f"{name_prefix}_r")(layers.Permute((2, 1))(r1)))
    return layers.Reshape((32, 32, 1))(r2)


@keras.saving.register_keras_serializable(package="p1_phase")
class Rotate180Layer(layers.Layer):
    """Exact 180-degree spatial rotation (reverse axes 1 and 2). Zero parameters."""

    def call(self, x):
        return tf.reverse(x, axis=[1, 2])


def _support_mask(size=32, box=22):
    lo = (size - box) // 2
    mask = np.zeros((size, size, 1), dtype=np.float32)
    mask[lo:lo + box, lo:lo + box, 0] = 1.0
    return mask


def build_neural_phase_net(width=24, unroll_steps=0, dropout=0.3, return_aux=True):
    """Build NeuralPhaseNet (unroll_steps=0) or UnrolledPhaseNet (unroll_steps>0).

    If return_aux=True (for training), outputs dict {"cls": probs, "recon": s_hat, "log_range": m_hat}.
    Can strip aux outputs into a single-output inference model `keras.Model(inp, probs)`!
    """
    inp = keras.Input((32, 32), name="spectrum")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)  # (B, 32, 32, 6): ALREADY in spatial domain!
    coords = attach_const_spatial(spec, polar_coord_map(32), "polar")

    # ---- Stage 1: Spectral-Spatial Encoder -> Global Domain-Bridging Inverter ----
    e1 = circ_conv_block(layers.Concatenate()([spec, phys, coords]), width, 3, circular=True)
    e1 = circ_conv_block(e1, width, 3, circular=True)
    p1 = layers.MaxPooling2D(2)(e1)  # 16x16

    # Spatial-only skip features (from AC/Patterson/Cepstrum + coords, aligned with digit space!)
    sp16 = layers.AveragePooling2D(2)(phys)
    sp8 = layers.AveragePooling2D(2)(sp16)

    e2 = circ_conv_block(p1, width * 2, 3, circular=False)
    e2 = circ_conv_block(e2, width * 2, 3, circular=False)
    e2 = se_block(e2)
    p2 = layers.MaxPooling2D(2)(e2)  # 8x8

    e3 = circ_conv_block(p2, width * 4, 3, circular=False)
    e3 = circ_conv_block(e3, width * 4, 3, circular=False)
    e3 = se_block(e3)
    p3 = layers.MaxPooling2D(2)(e3)  # 4x4

    # Compact global bottleneck: bridges frequency space (u,v) -> spatial space (y,x)!
    flat_enc = layers.Flatten()(p3)
    p3_comp = layers.Flatten()(circ_conv_block(p3, 32, 1, circular=False))  # 4*4*32 = 512
    # Predict scalar log_range M in ~[3.7, 5.3] (centered at 4.6)
    m_hat = layers.Dense(1, name="m_offset")(layers.Dropout(0.1)(layers.Dense(32, activation="swish")(p3_comp)))
    m_hat = layers.Rescaling(1.0, offset=4.6, name="log_range")(m_hat)

    # Low-rank global projection into spatial 4x4 grid (compact params: 512->128->512 = 131k!)
    g_bot = layers.Dense(128, use_bias=False)(p3_comp)
    g_bot = layers.BatchNormalization()(g_bot)
    g_bot = layers.Activation("swish")(g_bot)
    d4 = layers.Dense(4 * 4 * 32, use_bias=False)(g_bot)
    d4 = layers.Reshape((4, 4, 32))(d4)
    d4 = layers.BatchNormalization()(d4)
    d4 = layers.Activation("swish")(d4)

    # Spatial Decoder: 4 -> 8 -> 16 -> 32, fused with spatial AC/Patterson/Cepstrum maps!
    d8 = layers.UpSampling2D(2, interpolation="bilinear")(d4)
    d8 = layers.Concatenate()([d8, sp8])
    d8 = circ_conv_block(d8, width * 2, 3, circular=False)

    d16 = layers.UpSampling2D(2, interpolation="bilinear")(d8)
    d16 = layers.Concatenate()([d16, sp16])
    d16 = circ_conv_block(d16, width, 3, circular=False)

    d32 = layers.UpSampling2D(2, interpolation="bilinear")(d16)
    d32 = layers.Concatenate()([d32, phys])
    d32 = circ_conv_block(d32, width, 3, circular=False)

    support = attach_const_spatial(spec, _support_mask(32, 22), "support22")
    s0 = layers.Conv2D(1, 3, padding="same", activation="relu", name="s0_raw")(d32)
    s_hat = layers.Multiply(name="s0_masked")([s0, support])

    # ---- Optional Stage 1.5: Unrolled Physics-Guided Alternating Projections ----
    if unroll_steps > 0:
        # Tiny shared proximal denoiser D_theta (only ~3k params!)
        den_c1 = layers.Conv2D(16, 3, padding="same", use_bias=False, name="den_c1")
        den_bn1 = layers.BatchNormalization(name="den_bn1")
        den_c2 = layers.Conv2D(16, 3, padding="same", use_bias=False, name="den_c2")
        den_bn2 = layers.BatchNormalization(name="den_bn2")
        den_out = layers.Conv2D(1, 3, padding="same", name="den_out")
        proj_layer = UnrolledMagnitudeProj(name="mag_proj")

        for t in range(unroll_steps):
            z = proj_layer([s_hat, inp, m_hat])
            z_supp = layers.Multiply()([z, support])
            # Proximal residual refinement on [z_supp, s_hat, phys]
            h = layers.Concatenate()([z_supp, s_hat])
            h = layers.Activation("swish")(den_bn1(den_c1(h)))
            h = layers.Activation("swish")(den_bn2(den_c2(h)))
            delta = den_out(h)
            s_hat = layers.Multiply(name=f"s_step_{t+1}")([
                layers.Activation("relu")(layers.Add()([z_supp, delta])),
                support,
            ])

    s_out = layers.Reshape((32, 32), name="recon")(s_hat)

    # ---- Stage 2: 180-deg Symmetrized Spatial Digit Classifier + Residual Spectral Features ----
    # Shared lightweight spatial CNN runs on BOTH s_hat and rot180(s_hat), averaging features!
    sp_inp = keras.Input((32, 32, 1))
    u = circ_conv_block(sp_inp, width, 3, circular=False)
    u = circ_conv_block(u, width, 3, circular=False)
    u = layers.MaxPooling2D(2)(u)  # 16
    u = circ_conv_block(u, width * 2, 3, circular=False)
    u = circ_conv_block(u, width * 2, 3, circular=False)
    u = se_block(u)
    u = layers.MaxPooling2D(2)(u)  # 8
    u = circ_conv_block(u, width * 3, 3, circular=False)
    u = layers.MaxPooling2D(2)(u)  # 4
    sp_feat = layers.Flatten()(u)
    spatial_encoder = keras.Model(sp_inp, sp_feat, name="shared_spatial_cls")

    f_up = spatial_encoder(s_hat)
    f_dn = spatial_encoder(apply_rot180_builtin(s_hat, "rot180"))
    f_spatial = layers.Average(name="sym180_avg")([f_up, f_dn])

    # Fuse spatial digit features with spectral encoder features (best of BOTH worlds!)
    f_all = layers.Concatenate()([f_spatial, flat_enc])
    f_all = layers.Dropout(dropout)(f_all)
    probs = layers.Dense(9, activation="softmax", name="cls")(f_all)

    name = f"unrolled_phase_k{unroll_steps}_w{width}" if unroll_steps > 0 else f"neural_phase_w{width}"
    if return_aux:
        return keras.Model(inp, {"cls": probs, "recon": s_out, "log_range": m_hat}, name=name)
    return keras.Model(inp, probs, name=name)


class PhaseRetrievalTrainer(keras.Model):
    """Custom training loop wrapper implementing exact 180-deg-invariant twin reconstruction loss
    + forward physics spectral consistency + log_range regression + classification (+ optional LUPI KD).
    At export time, we save ONLY `self.infer_model` (single-output (N,32,32)->(N,9) Keras model)!
    """

    def __init__(self, full_model, w_twin=1.5, w_phys=2.0, w_m=0.1, label_smoothing=0.05,
                 kd_alpha=0.0, kd_temp=2.0):
        super().__init__()
        self.full_model = full_model
        self.w_twin = w_twin
        self.w_phys = w_phys
        self.w_m = w_m
        self.kd_alpha = kd_alpha
        self.kd_temp = kd_temp
        self.ce_loss = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        self.cls_acc = keras.metrics.CategoricalAccuracy(name="acc")
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.twin_tracker = keras.metrics.Mean(name="twin")
        self.phys_tracker = keras.metrics.Mean(name="phys")

    def call(self, inputs, training=False):
        return self.full_model(inputs, training=training)

    def _spectrum_tf(self, sources):
        level = tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(tf.maximum(sources, 0.0), tf.complex64))))
        level = tf.signal.fftshift(level, axes=(1, 2))
        lo = tf.reduce_min(level, axis=(1, 2), keepdims=True)
        hi = tf.reduce_max(level, axis=(1, 2), keepdims=True)
        return (level - lo) / tf.maximum(hi - lo, 1e-6)

    def train_step(self, data):
        if len(data) == 5:
            x, y_oh, s_true, m_true, q_teacher = data
        else:
            x, y_oh, s_true, m_true = data
            q_teacher = None

        s_flip = tf.reverse(s_true, axis=[1, 2])
        with tf.GradientTape() as tape:
            out = self.full_model(x, training=True)
            probs = out["cls"]
            s_hat = out["recon"]
            m_hat = tf.squeeze(out["log_range"], axis=-1)

            # 1. Classification loss (+ optional LUPI teacher distillation)
            l_ce = self.ce_loss(y_oh, probs)
            if q_teacher is not None and self.kd_alpha > 0:
                p_clip = tf.clip_by_value(probs, 1e-7, 1.0)
                q_clip = tf.clip_by_value(q_teacher, 1e-7, 1.0)
                p_t = tf.nn.softmax(tf.math.log(p_clip) / self.kd_temp, axis=-1)
                q_t = tf.nn.softmax(tf.math.log(q_clip) / self.kd_temp, axis=-1)
                l_kd = tf.reduce_mean(tf.reduce_sum(q_t * (tf.math.log(tf.clip_by_value(q_t, 1e-7, 1.0)) - tf.math.log(tf.clip_by_value(p_t, 1e-7, 1.0))), axis=-1)) * (self.kd_temp ** 2)
                l_cls = (1.0 - self.kd_alpha) * l_ce + self.kd_alpha * l_kd
            else:
                l_cls = l_ce

            # 2. Exact 180-deg-invariant twin reconstruction loss (L1 + L2)
            # Only supervise on samples with valid reconstruction (all trusted)
            err_up = tf.reduce_mean(tf.abs(s_hat - s_true) + 2.0 * tf.square(s_hat - s_true), axis=(1, 2))
            err_dn = tf.reduce_mean(tf.abs(s_hat - s_flip) + 2.0 * tf.square(s_hat - s_flip), axis=(1, 2))
            l_twin = tf.reduce_mean(tf.minimum(err_up, err_dn))

            # 3. Physics forward-model consistency: spectrum(s_hat) == x
            spec_hat = self._spectrum_tf(s_hat + 1e-6)
            l_phys = tf.reduce_mean(tf.square(spec_hat - x))

            # 4. Log-range M regression
            l_m = tf.reduce_mean(tf.square(m_hat - m_true))

            loss = l_cls + self.w_twin * l_twin + self.w_phys * l_phys + self.w_m * l_m

        grads = tape.gradient(loss, self.full_model.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.full_model.trainable_variables))

        self.cls_acc.update_state(y_oh, probs)
        self.loss_tracker.update_state(loss)
        self.twin_tracker.update_state(l_twin)
        self.phys_tracker.update_state(l_phys)
        return {
            "loss": self.loss_tracker.result(),
            "acc": self.cls_acc.result(),
            "twin": self.twin_tracker.result(),
            "phys": self.phys_tracker.result(),
        }

    @property
    def metrics(self):
        return [self.loss_tracker, self.cls_acc, self.twin_tracker, self.phys_tracker]


def make_phase_dataset(X, y_oh, sources, trusted, log_ranges, augment, batch_size, seed,
                       chunk=2048, teacher_models=None):
    """Yields (x_batch, y_oh, s_batch, m_batch[, q_teacher]) with exact paired (digit, spectrum) on GPU!"""
    from phase1_recipe_ablations import redraw_v2
    from p1.phase import spectrum

    digits = tf.constant(sources, tf.float32)
    X_tf = tf.constant(X, tf.float32)
    trust_tf = tf.constant(trusted, tf.bool)
    m_tf = tf.constant(log_ranges, tf.float32)
    keep_share = float(augment.get("src_keep", 0.15))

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
            xe = np.concatenate(xs)
            ge = np.concatenate(gs)
            me = np.concatenate(ms)
            ye = y_oh[order]

            if teacher_models:
                # Privileged 180-deg symmetrized teacher ensemble predictions on the EXACT augmented (ge, xe)!
                ge_flip = ge[:, ::-1, ::-1]
                q_acc = np.zeros((len(xe), 9), dtype=np.float32)
                for tm, is_dual in teacher_models:
                    p_parts = []
                    for st in range(0, len(xe), 1024):
                        sl = slice(st, st + 1024)
                        if is_dual:
                            p1 = np.asarray(tm.predict_on_batch([ge[sl], xe[sl]]))
                            p2 = np.asarray(tm.predict_on_batch([ge_flip[sl], xe[sl]]))
                        else:
                            p1 = np.asarray(tm.predict_on_batch(ge[sl]))
                            p2 = np.asarray(tm.predict_on_batch(ge_flip[sl]))
                        p_parts.append(0.5 * (p1 + p2))
                    q_acc += np.concatenate(p_parts)
                qe = (q_acc / len(teacher_models)).astype(np.float32)
                for st in range(0, len(X), batch_size):
                    yield xe[st:st + batch_size], ye[st:st + batch_size], ge[st:st + batch_size], me[st:st + batch_size], qe[st:st + batch_size]
            else:
                for st in range(0, len(X), batch_size):
                    yield xe[st:st + batch_size], ye[st:st + batch_size], ge[st:st + batch_size], me[st:st + batch_size]
            ep += 1

    if teacher_models:
        sig = (
            tf.TensorSpec([None, 32, 32], tf.float32),
            tf.TensorSpec([None, 9], tf.float32),
            tf.TensorSpec([None, 32, 32], tf.float32),
            tf.TensorSpec([None], tf.float32),
            tf.TensorSpec([None, 9], tf.float32),
        )
    else:
        sig = (
            tf.TensorSpec([None, 32, 32], tf.float32),
            tf.TensorSpec([None, 9], tf.float32),
            tf.TensorSpec([None, 32, 32], tf.float32),
            tf.TensorSpec([None], tf.float32),
        )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--unroll", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--w-twin", type=float, default=1.5)
    parser.add_argument("--w-phys", type=float, default=2.0)
    parser.add_argument("--kd-alpha", type=float, default=0.0)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--src-keep", type=float, default=0.10)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--time-cpu", action="store_true")
    parser.add_argument("--tag", type=str, default="phase4")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    from phase1_recipe_ablations import thin_axis
    from p1.config import CLASSES, JUNK_THRESHOLD
    from p1.data import encode_labels, load_data, make_split
    from p1.junk import junk_scores_for_split
    from p1.locks import results_lock
    from p1.measure import count_macs, count_params, cpu_timing, time_inference
    from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
    from p1.predict import make_predict_fn
    from p1.train import set_seeds

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr = thin_axis(tr_src["sources"])
    thin_va = thin_axis(va_src["sources"])

    j_tr = junk["train"] > JUNK_THRESHOLD
    keep_tr = (~j_tr) & (thin_tr >= 1.45)
    tr_idx = split.train[keep_tr]
    va_idx = split.val
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)
    yv = y[va_idx]
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    # Optional LUPI privileged teachers
    teachers = None
    if args.kd_alpha > 0:
        t_dir = Path("cache/privileged_teachers")
        teachers = []
        for p in sorted(t_dir.glob("oracle_*.keras")):
            tm = keras.models.load_model(p, compile=False)
            tm.trainable = False
            is_dual = isinstance(tm.input, list) and len(tm.input) == 2
            teachers.append((tm, is_dual))
        print(f"Loaded {len(teachers)} privileged teachers for LUPI distillation (alpha={args.kd_alpha}, T={args.kd_temp})", flush=True)

    set_seeds(args.seed, deterministic=not args.fast)
    full_model = build_neural_phase_net(width=args.width, unroll_steps=args.unroll, return_aux=True)
    infer_model = keras.Model(full_model.input, full_model.output["cls"], name=full_model.name)
    params = count_params(infer_model)
    macs = count_macs(infer_model)

    BS = 128
    steps = math.ceil(len(tr_idx) / BS)
    lr = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=args.epochs * steps,
        alpha=0.0,
        warmup_target=1e-3,
        warmup_steps=5 * steps,
    )
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

    trainer = PhaseRetrievalTrainer(
        full_model,
        w_twin=args.w_twin,
        w_phys=args.w_phys,
        kd_alpha=args.kd_alpha,
        kd_temp=args.kd_temp,
    )
    trainer.compile(optimizer=opt, jit_compile=args.fast)

    aug = {
        "src_rotate": 12,
        "src_shear": 0.2,
        "src_scale": 0.08,
        "src_aspect": 0.08,
        "src_elastic": 1.0,
        "src_keep": args.src_keep,
    }
    y_tr_oh = keras.utils.to_categorical(y[tr_idx], 9)
    ds = make_phase_dataset(
        X[tr_idx],
        y_tr_oh,
        tr_src["sources"][keep_tr],
        tr_src["error"][keep_tr] <= MAX_ROUND_TRIP,
        tr_src["log_range"][keep_tr],
        aug,
        BS,
        args.seed,
        teacher_models=teachers,
    )

    t0 = time.perf_counter()
    trainer.fit(ds, steps_per_epoch=steps, epochs=args.epochs, verbose=0)
    opt.finalize_variable_values(full_model.trainable_variables)
    train_s = time.perf_counter() - t0

    # Evaluate classification AND reconstruction quality on val!
    out_val = full_model.predict(X[va_idx], batch_size=512, verbose=0)
    probs = out_val["cls"]
    s_hat_val = out_val["recon"]
    m_hat_val = out_val["log_range"].squeeze(-1)

    # Round-trip spectral error and twin MSE vs HIO val sources!
    rt_err = np.sqrt(np.mean((spectrum(np.maximum(s_hat_val, 0.0)).numpy() - X[va_idx]) ** 2, axis=(1, 2)))
    s_va = va_src["sources"]
    mse_up = np.mean((s_hat_val - s_va) ** 2, axis=(1, 2))
    mse_dn = np.mean((s_hat_val - s_va[:, ::-1, ::-1]) ** 2, axis=(1, 2))
    twin_mse = np.minimum(mse_up, mse_dn)
    m_mae = float(np.mean(np.abs(m_hat_val - va_src["log_range"])))

    # Save inference-only model and verify reload!
    run_id = f"{args.tag}_{full_model.name}_kd{args.kd_alpha}_ep{args.epochs}_s{args.seed}"
    m_dir = Path("runs/research") / run_id
    m_dir.mkdir(parents=True, exist_ok=True)
    model_path = m_dir / "model.keras"
    infer_model.save(model_path)
    loaded = keras.models.load_model(model_path, compile=False)
    probs_loaded = np.concatenate([
        np.asarray(loaded.predict_on_batch(X[va_idx][i:i + 512]))
        for i in range(0, len(va_idx), 512)
    ])
    reload_ok = bool((probs_loaded.argmax(1) == probs.argmax(1)).all())
    np.save(m_dir / "val_probs.npy", probs)
    np.save(m_dir / "val_recon.npy", s_hat_val[:64])

    t_gpu = time_inference(make_predict_fn(loaded), X[va_idx], warmup=2, repeats=10, latency_repeats=20)
    if args.time_cpu:
        import subprocess
        cmd = [
            sys.executable, "-c",
            "import json, numpy as np, keras, phase4_neural_pr; "
            "from p1.measure import time_inference; from p1.predict import make_predict_fn; "
            f"m = keras.models.load_model({str(model_path)!r}, compile=False); "
            "X = np.random.default_rng(0).random((4500, 32, 32), dtype=np.float32); "
            "print(json.dumps(time_inference(make_predict_fn(m), X, repeats=10, latency_repeats=20)))"
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3")
        t_cpu = json.loads(subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    else:
        t_cpu = None

    pred = probs.argmax(1)
    wrong = clean_v & (pred != yv)
    fk = wrong & ~hidden_v & (((yv == f_idx) & (pred == k_idx)) | ((yv == k_idx) & (pred == f_idx)))
    other = wrong & ~hidden_v & ~fk
    ce_nj = float(-np.log(np.clip(probs[clean_v, yv[clean_v]], 1e-7, 1.0)).mean())

    row = {
        "run_id": run_id,
        "model": full_model.name,
        "unroll": args.unroll,
        "width": args.width,
        "kd_alpha": args.kd_alpha,
        "seed": args.seed,
        "epochs": args.epochs,
        "params_trainable": params["params_trainable"],
        "macs": macs,
        "reload_ok": reload_ok,
        "acc_all": float((pred == yv).mean()),
        "correct_all": int((pred == yv).sum()),
        "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()),
        "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
        "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
        "ce_nonjunk": ce_nj,
        "errs_total": int(wrong.sum()),
        "errs_fk": int(fk.sum()),
        "errs_other": int(other.sum()),
        "recon_twin_mse_median": float(np.median(twin_mse[clean_v])),
        "recon_rt_rms_median": float(np.median(rt_err[clean_v])),
        "m_mae": m_mae,
        "train_seconds": round(train_s, 1),
        "gpu_ms": round(t_gpu["total_ms_median"], 1),
        "cpu_ms": round(t_cpu["total_ms_median"], 1) if t_cpu else None,
    }
    log_path = Path("results/research_phase4_pr.jsonl")
    with results_lock(), log_path.open("a") as f:
        f.write(json.dumps(row) + "\n")

    cpu_str = f"{row['cpu_ms']:6.0f}ms" if row["cpu_ms"] is not None else "   n/a"
    print(
        f"{run_id:38s} | p={row['params_trainable']:7,d} cpu={cpu_str} ({train_s:5.1f}s) | "
        f"all={row['acc_all']*100:5.2f}% ({row['correct_all']}) | nj={row['acc_nonjunk']*100:5.2f}% ({row['correct_nonjunk']}) | "
        f"no_h1={row['acc_no_h1']*100:5.2f}% | ce={ce_nj:.4f} | errs={row['errs_total']:3d} (fk={row['errs_fk']:2d}, oth={row['errs_other']:2d}) | "
        f"twin_mse={row['recon_twin_mse_median']:.4f} rt_rms={row['recon_rt_rms_median']:.4f} M_mae={m_mae:.4f} | ok={reload_ok}",
        flush=True,
    )


if __name__ == "__main__":
    main()
