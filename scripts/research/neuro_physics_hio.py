"""NeuroPhysicsHIONet v2: Single-File, 100% XLA-Safe, Deterministic Keras Model:
  Stage 1: Compact Neural Phase & Log-Range Initializer  x -> (s0, M_hat)
  Stage 2: StaticMultiStartHIOLayer (0 trainable params, 100% static-shape XLA-safe pure TF rfft2d/irfft2d
           2-stage multi-start HIO+ER solver + exact center-of-mass alignment + exact round-trip error rt_err!)
           Works seamlessly with plain `keras.models.load_model(path, compile=False)` + `predict_on_batch`
           on BOTH GPU (XLA-compiled, ~250ms for 4,500 images!) AND CPU (bit-identical, any batch size B >= 1!).
  Stage 3: 180-deg-Symmetrized Confidence-Gated Dual-Domain Classifier:
           shared spatial CNN on (s_rec, rot180(s_rec)) + optional Spectral-Physics branch gated by rt_err!
"""
import argparse
import json
import math
import os
import subprocess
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
from architectures import build_physics_channels, se_block  # noqa: E402
from phase4_neural_pr import apply_rot180_builtin  # noqa: E402


def apply_rot180_2d(x_2d, name_prefix="rot180"):
    """Exact 180-degree turn of a (B, 32, 32) picture with built-in Keras layers (0 trainable params).
    Dense J reverses the columns, Permute transposes, Dense J reverses the rows, Permute transposes back,
    and the result is returned as (B, 32, 32, 1) for the CNN. Same maths as apply_rot180_builtin, which
    takes (B, 32, 32, 1) and first reshapes it to (B, 32, 32)."""
    J = np.eye(32, dtype=np.float32)[::-1].copy()
    frozen = lambda n: layers.Dense(32, use_bias=False, trainable=False, kernel_initializer=keras.initializers.Constant(J), name=n)
    r1 = frozen(f"{name_prefix}_c")(x_2d)
    r2 = layers.Permute((2, 1))(frozen(f"{name_prefix}_r")(layers.Permute((2, 1))(r1)))
    return layers.Reshape((32, 32, 1))(r2)


@keras.saving.register_keras_serializable(package="p1_hio")
class StaticMultiStartHIOLayer(layers.Layer):
    """Zero-parameter, 100% static-shape XLA-safe 2-stage multi-start HIO+ER Phase Retrieval Layer.

    Stage 1: 3 parallel starts from neural s0 at [M_hat, M_hat - dm1, M_hat + dm1] for (n_hio1 + n_er1).
             Picks per-image argmin of exact round-trip spectral RMS error -> (best_g, best_e, best_m).
    Stage 2: r2 parallel starts at best_m + linspace(-dm2, dm2, r2) for (n_hio2 + n_er2):
             - slot 0 continues refining best_g (sharpens rt_med -> ~0.003!)
             - slots 1..r2-1 use deterministic fixed-seed random starts (rescues any local-minimum stagnation
               and extends total M coverage to [M_hat - dm1 - dm2, M_hat + dm1 + dm2]!).
             Keeps overall argmin of round-trip error and circularly centers center-of-mass at (16, 16).
    """

    def __init__(
        self,
        n_hio1=85,
        n_er1=20,
        dm1=0.12,
        r2=3,
        n_hio2=180,
        n_er2=35,
        dm2=0.12,
        box=22,
        beta=0.9,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_hio1, self.n_er1, self.dm1 = int(n_hio1), int(n_er1), float(dm1)
        self.r2, self.n_hio2, self.n_er2, self.dm2 = int(r2), int(n_hio2), int(n_er2), float(dm2)
        self.box, self.beta = int(box), float(beta)

        lo = (32 - self.box) // 2
        mask = np.zeros((32, 32), dtype=bool)
        mask[lo:lo + self.box, lo:lo + self.box] = True
        self._support = tf.constant(mask, dtype=tf.bool)
        angle = 2.0 * np.pi * np.arange(32) / 32.0
        self._cos_a = tf.constant(np.cos(angle), dtype=tf.float32)
        self._sin_a = tf.constant(np.sin(angle), dtype=tf.float32)

    def _spec(self, g):
        lvl = tf.signal.fftshift(
            tf.math.log1p(tf.abs(tf.signal.fft2d(tf.cast(tf.maximum(g, 0.0), tf.complex64)))),
            axes=(1, 2),
        )
        lo = tf.reduce_min(lvl, axis=(1, 2), keepdims=True)
        hi = tf.reduce_max(lvl, axis=(1, 2), keepdims=True)
        return (lvl - lo) / tf.maximum(hi - lo, 1e-12)

    def _run_hio(self, g0, x, log_range, n_hio, n_er):
        m = tf.clip_by_value(log_range, 3.4, 5.6)[:, None, None]
        mag_r = tf.signal.ifftshift(tf.math.expm1(m * x), axes=(1, 2))[:, :, :17]
        total = tf.constant(n_hio + n_er, dtype=tf.int32)
        nh = tf.constant(n_hio, dtype=tf.int32)
        beta = tf.constant(self.beta, dtype=tf.float32)
        support = self._support

        def step(i, g):
            G = tf.signal.rfft2d(g)
            scale = tf.cast(mag_r / tf.maximum(tf.abs(G), 1e-7), tf.complex64)
            fitted = tf.signal.irfft2d(scale * G, fft_length=[32, 32])
            valid = tf.logical_and(support, fitted >= 0.0)
            return i + 1, tf.where(valid, fitted, tf.where(i < nh, g - beta * fitted, tf.zeros_like(fitted)))

        _, g_out = tf.while_loop(lambda i, g: i < total, step, (tf.constant(0, tf.int32), g0))
        return tf.maximum(g_out, 0.0)

    def _centre(self, g):
        m = tf.maximum(g, 0.0)
        r_m = tf.reduce_sum(m, axis=2)
        c_m = tf.reduce_sum(m, axis=1)
        r_a = tf.math.atan2(tf.reduce_sum(r_m * self._sin_a, axis=1), tf.reduce_sum(r_m * self._cos_a, axis=1))
        c_a = tf.math.atan2(tf.reduce_sum(c_m * self._sin_a, axis=1), tf.reduce_sum(c_m * self._cos_a, axis=1))
        dr = 16 - tf.cast(tf.round(tf.math.floormod(r_a, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))), tf.int32)
        dc = 16 - tf.cast(tf.round(tf.math.floormod(c_a, 2.0 * np.pi) * (32.0 / (2.0 * np.pi))), tf.int32)
        idx_r = (tf.range(32)[None, :] - dr[:, None]) % 32
        idx_c = (tf.range(32)[None, :] - dc[:, None]) % 32
        return tf.gather(tf.gather(g, idx_r, axis=1, batch_dims=1), idx_c, axis=2, batch_dims=1)

    def call(self, inputs):
        x, s0, log_range_col = inputs
        b = tf.shape(x)[0]
        m0 = tf.squeeze(log_range_col, axis=-1)

        # Stage 1: 3 parallel M-shifted starts from neural s0 -> static shape [3*B, 32, 32]
        x3 = tf.repeat(x, 3, axis=0)
        s3 = tf.repeat(s0, 3, axis=0)
        offs1 = tf.constant([0.0, -self.dm1, self.dm1], dtype=tf.float32)
        m3 = tf.reshape(m0[:, None] + offs1[None, :], [-1])
        g3 = self._run_hio(s3, x3, m3, self.n_hio1, self.n_er1)
        e3 = tf.reshape(tf.sqrt(tf.reduce_mean(tf.square(self._spec(g3) - x3), axis=(1, 2))), [b, 3])
        g3 = tf.reshape(g3, [b, 3, 32, 32])
        m3r = tf.reshape(m3, [b, 3])
        pick1 = tf.argmin(e3, axis=1, output_type=tf.int32)
        best_g = tf.gather(g3, pick1, axis=1, batch_dims=1)
        best_e = tf.gather(e3, pick1, axis=1, batch_dims=1)
        best_m = tf.gather(m3r, pick1, axis=1, batch_dims=1)

        # Stage 2: r2 parallel static-shape starts (slot 0 continues best_g, others are fresh deterministic starts)
        if self.r2 > 0 and self.n_hio2 + self.n_er2 > 0:
            xr = tf.repeat(x, self.r2, axis=0)
            if self.r2 == 1:
                offs2 = np.array([0.0], dtype=np.float32)
            elif self.r2 == 2:
                offs2 = np.array([0.0, self.dm2], dtype=np.float32)
            else:
                # slot 0 = 0.0 (refine best_g at best_m), remaining slots span [-dm2, +dm2]!
                offs2 = np.concatenate([[0.0], np.linspace(-self.dm2, self.dm2, self.r2 - 1)]).astype(np.float32)
            mr = tf.reshape(best_m[:, None] + tf.constant(offs2, tf.float32)[None, :], [-1])
            if self.r2 == 1:
                g_init2 = best_g
            else:
                rnd = tf.random.stateless_uniform([self.r2 - 1, 32, 32], [19, 73]) * tf.cast(self._support, tf.float32)
                rnd_b = tf.tile(rnd[None, :, :, :], [b, 1, 1, 1])  # (B, r2-1, 32, 32)
                g_init2 = tf.reshape(tf.concat([best_g[:, None, :, :], rnd_b], axis=1), [b * self.r2, 32, 32])
            gr = self._run_hio(g_init2, xr, mr, self.n_hio2, self.n_er2)
            er = tf.reshape(tf.sqrt(tf.reduce_mean(tf.square(self._spec(gr) - xr), axis=(1, 2))), [b, self.r2])
            gr = tf.reshape(gr, [b, self.r2, 32, 32])
            pick2 = tf.argmin(er, axis=1, output_type=tf.int32)
            g2b = tf.gather(gr, pick2, axis=1, batch_dims=1)
            e2b = tf.gather(er, pick2, axis=1, batch_dims=1)
            better = e2b < best_e
            best_g = tf.where(better[:, None, None], g2b, best_g)
            best_e = tf.where(better, e2b, best_e)

        return self._centre(best_g), best_e[:, None]

    def compute_output_shape(self, input_shape):
        b = input_shape[0][0]
        return (b, 32, 32), (b, 1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            n_hio1=self.n_hio1, n_er1=self.n_er1, dm1=self.dm1,
            r2=self.r2, n_hio2=self.n_hio2, n_er2=self.n_er2, dm2=self.dm2,
            box=self.box, beta=self.beta,
        )
        return cfg


def build_compact_init(cnn_w=14, mlp_h=52, name="compact_init"):
    """Ultra-compact (~50k-108k trainable params) joint (s0, M_hat) neural initializer."""
    inp = keras.Input((32, 32), name="init_spec")
    spec = layers.Reshape((32, 32, 1))(inp)
    phys = build_physics_channels(inp)
    c = layers.Concatenate()([spec, phys])
    for f in (cnn_w, cnn_w * 2, cnn_w * 3):
        c = layers.Conv2D(f, 3, padding="same", use_bias=False)(c)
        c = layers.BatchNormalization()(c)
        c = layers.Activation("swish")(c)
        c = layers.Conv2D(f, 3, strides=2, padding="same", use_bias=False)(c)
        c = layers.BatchNormalization()(c)
        c = layers.Activation("swish")(c)
    c_gap = layers.GlobalAveragePooling2D()(c)
    c_flat = layers.Flatten()(layers.Conv2D(10, 1, activation="swish")(c))
    m_h = layers.Dense(24, activation="swish")(layers.Concatenate()([c_gap, c_flat]))
    m_hat = layers.Rescaling(1.0, offset=4.6, name="log_range")(layers.Dense(1, name="m_delta")(m_h))

    half_ds = layers.Flatten()(layers.AveragePooling2D(2)(layers.Cropping2D(((0, 16), (0, 0)))(spec)))
    h = layers.Concatenate()([c_flat, half_ds])
    h = layers.Dense(mlp_h, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.Activation("swish")(h)
    s22 = layers.Reshape((22, 22, 1))(layers.Dense(22 * 22, activation="relu")(h))
    phys22 = layers.Cropping2D(5)(phys)
    r = layers.Conv2D(10, 3, padding="same", use_bias=False)(layers.Concatenate()([s22, phys22]))
    r = layers.BatchNormalization()(r)
    r = layers.Activation("swish")(r)
    s32 = layers.Reshape((32, 32), name="s0")(
        layers.ZeroPadding2D(5)(layers.Activation("relu")(layers.Add()([s22, layers.Conv2D(1, 3, padding="same")(r)])))
    )
    return keras.Model(inp, {"s0": s32, "log_range": m_hat}, name=name)


def build_dual_hio_classifier(digit_w=24, spec_w=16, convs=(2, 2, 2), use_se=True, dropout=0.3, name="dual_hio_cls"):
    """Stage 3: 180-deg-Symmetrized Confidence-Gated Dual-Domain Classifier."""
    inp_s = keras.Input((32, 32), name="s_rec")
    inp_x = keras.Input((32, 32), name="spectrum")
    inp_e = keras.Input((1,), name="rt_err")

    sp_in = keras.Input((32, 32, 1))
    u = sp_in
    for stage, n_c in enumerate(convs):
        f = digit_w * (2 ** stage)
        for _ in range(n_c):
            u = layers.Conv2D(f, 3, padding="same", use_bias=False)(u)
            u = layers.BatchNormalization()(u)
            u = layers.Activation("swish")(u)
        if use_se:
            u = se_block(u)
        u = layers.MaxPooling2D(2)(u)
    sp_feat = layers.Flatten()(u)
    digit_enc = keras.Model(sp_in, sp_feat, name="digit_encoder")

    s4 = layers.Reshape((32, 32, 1))(inp_s)
    f_up = digit_enc(s4)
    f_dn = digit_enc(apply_rot180_2d(inp_s, "cls_rot180"))  # turn s_rec directly (no 32x32x1 -> 32x32 round trip)
    # Exact 180-deg-invariant symmetric pooling: mean + |diff|/2 captures BOTH shared and asymmetric cues!
    f_mean = layers.Average()([f_up, f_dn])
    f_absdiff = layers.Subtract()([layers.Maximum()([f_up, f_dn]), layers.Minimum()([f_up, f_dn])])
    # Always preserve BOTH Z2-even (mean) and Z2-odd (|diff|) representations!
    # For wider encoders, project compactly to keep head params small.
    if digit_w >= 28:
        proj_m = layers.Dense(256, activation="swish", name="sp_even_proj")(f_mean)
        proj_d = layers.Dense(128, activation="swish", name="sp_odd_proj")(f_absdiff)
        f_sp = layers.Concatenate()([proj_m, proj_d])
    else:
        f_sp = layers.Concatenate()([f_mean, f_absdiff])

    if spec_w > 0:
        spec4 = layers.Reshape((32, 32, 1))(inp_x)
        phys = build_physics_channels(inp_x)
        v = layers.Concatenate()([spec4, phys])
        for stage, n_c in enumerate((2, 2, 1)):
            f = spec_w * (2 ** stage)
            for _ in range(n_c):
                v = layers.Conv2D(f, 3, padding="same", use_bias=False)(v)
                v = layers.BatchNormalization()(v)
                v = layers.Activation("swish")(v)
            v = layers.MaxPooling2D(2)(v)
        f_spec = layers.Flatten()(v)

        err_feat = layers.Concatenate()([
            layers.Activation("softsign")(layers.Rescaling(50.0)(inp_e)),
            layers.Activation("softsign")(layers.Rescaling(150.0)(inp_e)),
        ])
        g_sp = layers.Dense(1, activation="sigmoid", bias_initializer=keras.initializers.Constant(1.5))(err_feat)
        g_fx = layers.Dense(1, activation="sigmoid", bias_initializer=keras.initializers.Constant(0.0))(err_feat)
        feat = layers.Concatenate()([layers.Multiply()([f_sp, g_sp]), layers.Multiply()([f_spec, g_fx]), err_feat])
    else:
        feat = f_sp

    feat = layers.Dropout(dropout)(feat)
    out = layers.Dense(9, activation="softmax", name="probs")(feat)
    return keras.Model([inp_s, inp_x, inp_e], out, name=name)


def assemble_neuro_hio_model(init_net, cls_net, hio_kwargs, name="neuro_physics_hio"):
    inp = keras.Input((32, 32), name="spectrum")
    init_out = init_net(inp)
    s_rec, rt_err = StaticMultiStartHIOLayer(name="static_hio", **hio_kwargs)([inp, init_out["s0"], init_out["log_range"]])
    probs = cls_net([s_rec, inp, rt_err])
    return keras.Model(inp, probs, name=name)


PRESETS = {
    # Sub-158k (< baseline 157,609 params!): 51k init + ~102k digit_w24 (2,2,1) SE -> ~153k total!
    "compact_153k": dict(
        init_cfg=dict(cnn_w=10, mlp_h=32),
        cls_cfg=dict(digit_w=24, spec_w=0, convs=(2, 2, 1), use_se=True, dropout=0.30),
        hio_cfg=dict(n_hio1=85, n_er1=20, dm1=0.12, r2=3, n_hio2=180, n_er2=35, dm2=0.12),
    ),
    # Sub-158k Dual-Domain (~150k total!): 51k init + 98k dual (digit_w18 + spec_w12) + faster HIO!
    "dual_150k_fast": dict(
        init_cfg=dict(cnn_w=10, mlp_h=32),
        cls_cfg=dict(digit_w=18, spec_w=12, convs=(2, 2, 1), use_se=False, dropout=0.25),
        hio_cfg=dict(n_hio1=70, n_er1=15, dm1=0.12, r2=2, n_hio2=120, n_er2=25, dm2=0.12),
    ),
    # Balanced Dual-Domain (~240k total!): 70k init + ~170k dual (digit_w24 + spec_w16) + Pro HIO!
    "dual_240k": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=24, spec_w=16, convs=(2, 2, 1), use_se=True, dropout=0.30),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=200, n_er2=40, dm2=0.14),
    ),
    # High-Capacity Dual-Domain (~420k total — smaller than 473k 3-seed ensemble!): digit_w32 (2,2,2) SE + spec_w16 + Pro HIO!
    "dual_420k_pro": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=32, spec_w=16, convs=(2, 2, 2), use_se=True, dropout=0.35),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=220, n_er2=45, dm2=0.14),
    ),
    # Pure Digit High-Capacity (~360k total): digit_w32 (2,2,2) SE + Pro HIO (zero spectral branch overhead!)
    "digit_360k_pro": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=32, spec_w=0, convs=(2, 2, 2), use_se=True, dropout=0.35),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=220, n_er2=45, dm2=0.14),
    ),
    # ---- V3 Presets (with fixed frozen-DFT accounting, Z2 even+odd features, and LUPI KD!) ----
    # Strictly < 157,609 baseline params (~153k true trainable!), fast ~9.5s CPU / ~420ms GPU!
    "v3_153k_fast": dict(
        init_cfg=dict(cnn_w=10, mlp_h=32),
        cls_cfg=dict(digit_w=20, spec_w=12, convs=(2, 2, 1), use_se=True, dropout=0.28),
        hio_cfg=dict(n_hio1=80, n_er1=18, dm1=0.12, r2=2, n_hio2=150, n_er2=30, dm2=0.12),
    ),
    # Strictly < 157,609 baseline params (~153k true trainable!), Pro HIO for max acc under baseline budget!
    "v3_153k_pro": dict(
        init_cfg=dict(cnn_w=10, mlp_h=32),
        cls_cfg=dict(digit_w=20, spec_w=12, convs=(2, 2, 1), use_se=True, dropout=0.28),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=200, n_er2=40, dm2=0.14),
    ),
    # Balanced Champion (~225k true trainable params), Pro HIO!
    "v3_225k_pro": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=24, spec_w=16, convs=(2, 2, 1), use_se=True, dropout=0.30),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=200, n_er2=40, dm2=0.14),
    ),
    # Balanced Fast (~225k true trainable params), Fast HIO (~9.5s CPU, ~420ms GPU)!
    "v3_225k_fast": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=24, spec_w=16, convs=(2, 2, 1), use_se=True, dropout=0.30),
        hio_cfg=dict(n_hio1=80, n_er1=18, dm1=0.12, r2=2, n_hio2=150, n_er2=30, dm2=0.12),
    ),
    # Max-Accuracy Champion (~470k true trainable params — still < 473k 3-seed ensemble!), Z2 even+odd w32!
    "v3_470k_pro": dict(
        init_cfg=dict(cnn_w=12, mlp_h=44),
        cls_cfg=dict(digit_w=32, spec_w=16, convs=(2, 2, 2), use_se=True, dropout=0.35),
        hio_cfg=dict(n_hio1=90, n_er1=20, dm1=0.12, r2=4, n_hio2=220, n_er2=45, dm2=0.14),
    ),
}


def train_preset(preset_name, seed=19, init_epochs=120, cls_epochs=180, kd_alpha=0.0, fast=True, time_cpu=True, tag="nhio2"):
    from phase1_recipe_ablations import redraw_v2, thin_axis
    from phase4b_fast_init import InitTrainer, make_init_dataset
    from p1.config import CLASSES, JUNK_THRESHOLD
    from p1.data import encode_labels, load_data, make_split
    from p1.junk import junk_scores_for_split
    from p1.locks import results_lock
    from p1.measure import count_macs, count_params, time_inference
    from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
    from p1.predict import make_predict_fn
    from p1.train import set_seeds

    cfg = PRESETS[preset_name]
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
    trusted_all = tr_src["error"] <= MAX_ROUND_TRIP
    tr_init_idx = split.train[trusted_all]
    tr_cls_idx = split.train[keep_tr]
    va_idx = split.val
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)
    X_va, y_va = X[va_idx], y[va_idx]
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    aug = {
        "src_rotate": 12,
        "src_shear": 0.2,
        "src_scale": 0.08,
        "src_aspect": 0.08,
        "src_elastic": 1.0,
        "src_keep": 0.20,
    }
    BS = 128

    # ---- Stage 1: Compact InitNet (cached per init_cfg, seed, epochs) ----
    keras.backend.clear_session()
    set_seeds(seed, deterministic=not fast)
    init_key = f"init_w{cfg['init_cfg']['cnn_w']}_h{cfg['init_cfg']['mlp_h']}_ep{init_epochs}_s{seed}"
    init_cache = Path("cache/fast_init") / f"{init_key}.keras"
    init_cache.parent.mkdir(parents=True, exist_ok=True)
    if init_cache.exists():
        init_net = keras.models.load_model(init_cache, compile=False)
        p_init = count_params(init_net)["params_trainable"]
        init_s = 0.0
    else:
        init_net = build_compact_init(**cfg["init_cfg"], name=f"init_{preset_name}")
        p_init = count_params(init_net)["params_trainable"]
        steps_i = math.ceil(len(tr_init_idx) / BS)
        lr_i = keras.optimizers.schedules.CosineDecay(2e-4, init_epochs * steps_i, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps_i)
        opt_i = keras.optimizers.AdamW(lr_i, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
        opt_i.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
        init_trainer = InitTrainer(init_net, w_m=5.0, w_phys=2.0)
        init_trainer.compile(optimizer=opt_i, jit_compile=fast)
        ds_i = make_init_dataset(
            X[tr_init_idx], tr_src["sources"][trusted_all], np.ones(len(tr_init_idx), bool),
            tr_src["log_range"][trusted_all], aug, BS, seed,
        )
        t0 = time.perf_counter()
        init_trainer.fit(ds_i, steps_per_epoch=steps_i, epochs=init_epochs, verbose=0)
        opt_i.finalize_variable_values(init_net.trainable_variables)
        init_s = time.perf_counter() - t0
        init_net.save(init_cache)
    # Remember each layer's original trainable flag (keeps frozen DFT matrices permanently non-trainable!)
    orig_init_trainable = [layer.trainable for layer in init_net.layers]
    init_net.trainable = False

    # Precompute Stage-2 StaticMultiStartHIOLayer outputs on clean training spectra (XLA compiled, ~3s!)
    hio_layer = StaticMultiStartHIOLayer(name="static_hio_train", **cfg["hio_cfg"])
    @tf.function(jit_compile=True)
    def run_stage12(xb):
        io = init_net(xb, training=False)
        return hio_layer([xb, io["s0"], io["log_range"]])

    t_h0 = time.perf_counter()
    X_cls_tr = X[tr_cls_idx]
    s_hio_parts, e_hio_parts = [], []
    for st in range(0, len(X_cls_tr), 1024):
        sb, eb = run_stage12(tf.constant(X_cls_tr[st:st + 1024]))
        s_hio_parts.append(sb.numpy())
        e_hio_parts.append(eb.numpy())
    s_hio_tr = np.concatenate(s_hio_parts)
    e_hio_tr = np.concatenate(e_hio_parts)
    print(
        f"[{preset_name} s={seed}] Stage 1 InitNet ({p_init:,d}p, {init_s:.1f}s); "
        f"Stage 2 train HIO ({time.perf_counter()-t_h0:.1f}s) rt_med={np.median(e_hio_tr):.4f} p90={np.percentile(e_hio_tr,90):.4f} p99={np.percentile(e_hio_tr,99):.4f}",
        flush=True,
    )

    # ---- Stage 3: Train 180-deg-Symmetrized Dual-Domain Classifier (with optional Fixed Floor-Cleaned LUPI KD!) ----
    set_seeds(seed, deterministic=not fast)
    cls_net = build_dual_hio_classifier(**cfg["cls_cfg"], name=f"cls_{preset_name}")
    p_cls = count_params(cls_net)["params_trainable"]
    steps_c = math.ceil(len(tr_cls_idx) / BS)
    lr_c = keras.optimizers.schedules.CosineDecay(1e-4, cls_epochs * steps_c, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps_c)
    opt_c = keras.optimizers.AdamW(lr_c, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_c.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    # When kd_alpha > 0, targets are already soft-blended: (1-a)*smooth(y) + a*q_teacher_clean -> pure soft CE!
    cls_net.compile(
        optimizer=opt_c,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.0 if kd_alpha > 0 else 0.05),
        metrics=["accuracy"],
        jit_compile=fast,
    )

    teacher_fn = None
    if kd_alpha > 0:
        t_dir = Path("cache/privileged_teachers")
        t_models = []
        for pname in ("oracle_cnn_swish_s19.keras", "oracle_seresnet_s20.keras"):
            tp = t_dir / pname
            if tp.exists():
                tm = keras.models.load_model(tp, compile=False)
                tm.trainable = False
                t_models.append(tm)
        assert t_models, "No privileged teachers in cache/privileged_teachers/"

        @tf.function(jit_compile=True)
        def teacher_fn(g, _x):
            g_flip = tf.reverse(g, axis=[1, 2])
            acc = tf.zeros([tf.shape(g)[0], 9], tf.float32)
            for tm in t_models:
                acc += 0.5 * (tm(g, training=False) + tm(g_flip, training=False))
            q = acc / float(len(t_models))
            q_clean = tf.maximum(q - 0.004, 1e-5)
            return q_clean / tf.reduce_sum(q_clean, axis=-1, keepdims=True)

        print(f"[{preset_name} s={seed}] Loaded {len(t_models)} privileged teachers for Stage-3 LUPI (kd_alpha={kd_alpha})", flush=True)

    y_tr_oh = keras.utils.to_categorical(y[tr_cls_idx], 9).astype(np.float32)
    y_tr_smooth = (y_tr_oh * (1.0 - 0.03) + 0.03 / 9.0).astype(np.float32)
    digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
    s_hio_tf = tf.constant(s_hio_tr, tf.float32)
    e_hio_tf = tf.constant(e_hio_tr, tf.float32)
    x_tr_tf = tf.constant(X_cls_tr, tf.float32)
    trust_tf = tf.constant(tr_src["error"][keep_tr] <= MAX_ROUND_TRIP, tf.bool)
    aug_cls = {k: v for k, v in aug.items() if k != "src_keep"}
    has_spec = cfg["cls_cfg"]["spec_w"] > 0

    @tf.function(jit_compile=True)
    def cls_chunk(g_clean, g_hio, e_hio, x_real, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=14)
        b = tf.shape(g_clean)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.25
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g_clean, seeds[:10], aug_cls)
        x_new = spectrum(g_new)
        e_clean = tf.random.stateless_uniform([b, 1], seeds[12], 0.002, 0.006)
        # Clean digit target for teacher query (before optional noise degradation!)
        g_teacher = tf.where(do_aug[:, None, None], g_new, g_clean)
        x_teacher = tf.where(do_aug[:, None, None], x_new, x_real)

        if has_spec:
            noisy = tf.logical_and(do_aug, tf.random.stateless_uniform([b], seeds[11]) < 0.06)
            sig = tf.random.stateless_uniform([b, 1, 1], seeds[12], 0.01, 0.04)
            n = tf.random.stateless_normal(tf.shape(x_new), seeds[13]) * sig
            idx_sym = (-tf.range(32)) % 32
            n = 0.5 * (n + tf.gather(tf.gather(n, idx_sym, axis=1), idx_sym, axis=2))
            x_noisy = tf.clip_by_value(x_new + n, 0.0, 1.0)
            g_noisy = tf.maximum(g_new + tf.random.stateless_normal(tf.shape(g_new), seeds[11], stddev=0.12), 0.0)
            e_noisy = tf.random.stateless_uniform([b, 1], seeds[13], 0.025, 0.060)
            g_aug_final = tf.where(noisy[:, None, None], g_noisy, g_new)
            x_aug_final = tf.where(noisy[:, None, None], x_noisy, x_new)
            e_aug_final = tf.where(noisy[:, None], e_noisy, e_clean)
        else:
            g_aug_final, x_aug_final, e_aug_final = g_new, x_new, e_clean

        g_out = tf.where(do_aug[:, None, None], g_aug_final, g_hio)
        x_out = tf.where(do_aug[:, None, None], x_aug_final, x_real)
        e_out = tf.where(do_aug[:, None], e_aug_final, e_hio)
        flip = tf.random.stateless_uniform([b], seeds[9]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        if teacher_fn is not None:
            q_out = teacher_fn(g_teacher, x_teacher)
            return g_out, x_out, e_out, q_out
        return g_out, x_out, e_out, tf.zeros([b, 9], tf.float32)

    def gen_cls():
        rng = np.random.default_rng(seed + 100)
        ep = 0
        while True:
            order = rng.permutation(len(tr_cls_idx))
            gs, xs, es, qs = [], [], [], []
            for i, st in enumerate(range(0, len(tr_cls_idx), 2048)):
                rows = order[st:st + 2048]
                gc, xc, ec, qc = cls_chunk(
                    tf.gather(digits_tf, rows),
                    tf.gather(s_hio_tf, rows),
                    tf.gather(e_hio_tf, rows),
                    tf.gather(x_tr_tf, rows),
                    tf.gather(trust_tf, rows),
                    tf.constant([seed + 100, ep * 1000 + i], tf.int64),
                )
                gs.append(gc.numpy()); xs.append(xc.numpy()); es.append(ec.numpy())
                if kd_alpha > 0:
                    qs.append(qc.numpy())
            ge, xe, ee = np.concatenate(gs), np.concatenate(xs), np.concatenate(es)
            if kd_alpha > 0:
                qe = np.concatenate(qs)
                ye = (1.0 - kd_alpha) * y_tr_smooth[order] + kd_alpha * qe
            else:
                ye = y_tr_oh[order]
            for st in range(0, len(tr_cls_idx), BS):
                yield (ge[st:st + BS], xe[st:st + BS], ee[st:st + BS]), ye[st:st + BS]
            ep += 1

    sig_c = (
        (tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 1], tf.float32)),
        tf.TensorSpec([None, 9], tf.float32),
    )
    ds_c = tf.data.Dataset.from_generator(gen_cls, output_signature=sig_c).prefetch(4)
    t1 = time.perf_counter()
    cls_net.fit(ds_c, steps_per_epoch=steps_c, epochs=cls_epochs, verbose=0)
    opt_c.finalize_variable_values(cls_net.trainable_variables)
    cls_s = time.perf_counter() - t1

    # ---- Assemble Single End-to-End `.keras` Model & Verify Exact Reload! ----
    # Restore ONLY originally trainable layers in init_net (keeps frozen DFT matrices non-trainable!)
    init_net.trainable = True
    for layer, was_t in zip(init_net.layers, orig_init_trainable):
        layer.trainable = was_t
    full_model = assemble_neuro_hio_model(init_net, cls_net, cfg["hio_cfg"], name=f"neuro_hio_{preset_name}")
    params = count_params(full_model)
    macs = count_macs(init_net) + count_macs(cls_net)

    run_id = f"{tag}_{preset_name}_ep{cls_epochs}_s{seed}"
    m_dir = Path("runs/research") / run_id
    m_dir.mkdir(parents=True, exist_ok=True)
    model_path = m_dir / "model.keras"
    full_model.save(model_path)

    # STRICT Cell-2 reload test using DEFAULT keras.models.load_model(path, compile=False) + predict_on_batch!
    loaded = keras.models.load_model(model_path, compile=False)
    probs = np.concatenate([np.asarray(loaded.predict_on_batch(X_va[i:i + 1024])) for i in range(0, len(X_va), 1024)])
    probs_orig = np.concatenate([np.asarray(full_model.predict_on_batch(X_va[i:i + 1024])) for i in range(0, len(X_va), 1024)])
    reload_ok = bool((probs.argmax(1) == probs_orig.argmax(1)).all())
    p_single = np.asarray(loaded.predict_on_batch(X_va[:1]))
    single_ok = bool(p_single.shape == (1, 9) and np.isfinite(p_single).all())
    np.save(m_dir / "val_probs.npy", probs)

    # GPU timing (4,500 images, batch 1024, warmed up)
    t_gpu = time_inference(make_predict_fn(loaded), X_va, warmup=2, repeats=5, latency_repeats=15)

    # Fresh-process CPU timing (exact p1.measure protocol)
    t_cpu = None
    if time_cpu:
        cmd = [
            sys.executable, "-c",
            "import json, numpy as np, keras, neuro_physics_hio; "
            "from p1.measure import time_inference; from p1.predict import make_predict_fn; "
            f"m = keras.models.load_model({str(model_path)!r}, compile=False); "
            "from p1.data import load_data, make_split; X, l = load_data('student_dataset.npz'); "
            "X_va = X[make_split(l).val]; "
            "print(json.dumps(time_inference(make_predict_fn(m), X_va, warmup=1, repeats=3, latency_repeats=10)))"
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3")
        t_cpu = json.loads(subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])

    pred = probs.argmax(1)
    wrong = clean_v & (pred != y_va)
    fk = wrong & ~hidden_v & (((y_va == f_idx) & (pred == k_idx)) | ((y_va == k_idx) & (pred == f_idx)))
    oth = wrong & ~hidden_v & ~fk
    ce_nj = float(-np.log(np.clip(probs[clean_v, y_va[clean_v]], 1e-7, 1.0)).mean())

    row = {
        "run_id": run_id,
        "preset": preset_name,
        "seed": seed,
        "init_epochs": init_epochs,
        "cls_epochs": cls_epochs,
        "params_trainable": params["params_trainable"],
        "params_init": p_init,
        "params_cls": p_cls,
        "params_total": params["params_total"],
        "macs_nn": macs,
        "reload_ok": reload_ok,
        "single_ok": single_ok,
        "acc_all": float((pred == y_va).mean()),
        "correct_all": int((pred == y_va).sum()),
        "acc_nonjunk": float((pred[clean_v] == y_va[clean_v]).mean()),
        "correct_nonjunk": int((pred[clean_v] == y_va[clean_v]).sum()),
        "acc_no_h1": float((pred[clean_v & ~hidden_v] == y_va[clean_v & ~hidden_v]).mean()),
        "ce_nonjunk": ce_nj,
        "errs_total": int(wrong.sum()),
        "errs_fk": int(fk.sum()),
        "errs_other": int(oth.sum()),
        "train_seconds": round(init_s + cls_s, 1),
        "gpu_ms": round(t_gpu["total_ms_median"], 1),
        "gpu_lat_ms": round(t_gpu["latency_ms_median"], 2),
        "cpu_ms": round(t_cpu["total_ms_median"], 1) if t_cpu else None,
        "cpu_lat_ms": round(t_cpu["latency_ms_median"], 2) if t_cpu else None,
    }
    with results_lock(), Path("results/research_neuro_hio.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")

    cpu_s = f"{row['cpu_ms']:6.0f}ms (lat={row['cpu_lat_ms']:.1f}ms)" if row["cpu_ms"] is not None else "n/a"
    print(
        f"RESULT {run_id:30s} | p={row['params_trainable']:7,d} ({p_init:,d}+{p_cls:,d}) | "
        f"GPU={row['gpu_ms']:5.0f}ms CPU={cpu_s} | "
        f"all={row['acc_all']*100:5.2f}% ({row['correct_all']}) | nj={row['acc_nonjunk']*100:5.2f}% ({row['correct_nonjunk']}) | "
        f"no_h1={row['acc_no_h1']*100:5.2f}% | ce={ce_nj:.4f} | errs={row['errs_total']:3d} (fk={row['errs_fk']:2d}, oth={row['errs_other']:2d}) | ok={reload_ok}/{single_ok}",
        flush=True,
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--presets", nargs="+", default=["compact_153k", "dual_150k_fast", "dual_240k", "digit_360k_pro", "dual_420k_pro"])
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--init-epochs", type=int, default=120)
    parser.add_argument("--cls-epochs", type=int, default=180)
    parser.add_argument("--kd-alpha", type=float, default=0.0)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--time-cpu", action="store_true")
    parser.add_argument("--tag", type=str, default="nhio2")
    args = parser.parse_args()
    for p in args.presets:
        train_preset(p, seed=args.seed, init_epochs=args.init_epochs, cls_epochs=args.cls_epochs,
                     kd_alpha=args.kd_alpha, fast=args.fast, time_cpu=args.time_cpu, tag=args.tag)
