"""Custom layer needed to load the second proposal model (NeuroHIO B2), plus a Cell-2 style predict_fn.

    import keras, second_proposal_hio
    model = keras.models.load_model("second_proposal_model.keras", compile=False)
    letters = second_proposal_hio.predict_fn(model, X)   # X: (N, 32, 32) spectra -> letters "abcdefghk"

Importing this module registers StaticMultiStartHIOLayer (the 0-weight HIO + ER phase-retrieval "Fixer") under the
name the saved files use, "p1_hio>StaticMultiStartHIOLayer". Every other layer in the files is built-in Keras.
The class body is copied unchanged from scripts/research/neuro_physics_hio.py in the research worktree.
"""
import keras
import numpy as np
import tensorflow as tf
from keras import layers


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


def predict_fn(model, X32x32, batch_size=1024):
    """Letters for (N, 32, 32) spectra. HIO amplifies float rounding, so a different batch size or device can
    change a handful of labels (about 1-20 of 4,500); 1,024 is the batch size the reported numbers use."""
    images = np.asarray(X32x32, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError(f"expected (N, 32, 32) images, got {images.shape}")
    classes = np.array(list("abcdefghk"))
    if len(images) == 0:
        return classes[:0]
    batches = [np.asarray(model.predict_on_batch(images[i:i + batch_size])).argmax(axis=1)
               for i in range(0, len(images), batch_size)]
    return classes[np.concatenate(batches)]
