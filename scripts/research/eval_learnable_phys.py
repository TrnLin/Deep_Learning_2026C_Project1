"""B2 with learnable physics-map constants, against a fresh rerun of the fixed B2 (same seeds, same code path).

The six physics maps (cepstrum, IFFT|G|, IFFT|G|^2, each softsign-compressed at two contrasts) normally use fixed
constants: M = 4.6 and k = (15, 120, 25, 250, 60, 600). Here those 7 numbers become trainable variables in every
place the maps are built (the Guesser and the Reader's spectrum eye: 2 x 7 = 14 extra weights). They start at the
fixed values, so the model is identical to B2 at initialisation. Everything else is eval_100ep_fair.run_track_b.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts/research python3 scripts/research/eval_learnable_phys.py --mode learn
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src:scripts/research python3 scripts/research/eval_learnable_phys.py --mode fixed

Pre-registered rule (2026-11-29, before any result): "learnable" counts as an improvement only if it beats the fresh
fixed rerun at all three seeds AND by more than 0.3 points on average (all validation images). Validation only.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf
from keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuro_physics_hio  # noqa: E402
from architectures import _dft_matrices  # noqa: E402

LOG = "results/research_learnable_phys.jsonl"
K0 = (15.0, 120.0, 25.0, 250.0, 60.0, 600.0)


@keras.saving.register_keras_serializable(package="p1_learnphys")
class LearnablePhysicsChannels(layers.Layer):
    """Same six maps as architectures.build_physics_channels, with M and the six softsign gains trainable.

    Variables are stored as logs (stay positive) and their names contain "bias", so the project's
    exclude_from_weight_decay(var_names=["bias", ...]) keeps weight decay off them.
    """

    def build(self, input_shape):
        self.log_m_bias = self.add_weight(name="log_m_bias", shape=(), initializer=keras.initializers.Constant(math.log(4.6)))
        self.log_k_bias = self.add_weight(name="log_k_bias", shape=(6,), initializer=keras.initializers.Constant(np.log(K0)))
        c, s = _dft_matrices(32, centered=True)
        self._c = tf.constant(c)
        self._s = tf.constant(s)

    def _ifft(self, f):  # C^T F C - S^T F S, as apply_real_even_ifft2d
        return (tf.einsum("ji,bjk,kl->bil", self._c, f, self._c) - tf.einsum("ji,bjk,kl->bil", self._s, f, self._s))

    def call(self, x):
        m = tf.clip_by_value(tf.exp(self.log_m_bias), 3.4, 5.6)
        k = tf.clip_by_value(tf.exp(self.log_k_bias), 1.0, 5000.0)
        sc = tf.exp(-m)
        mag = tf.exp(m * x) * sc - sc
        maps = [self._ifft(x), self._ifft(x), self._ifft(mag), self._ifft(mag), self._ifft(mag * mag), self._ifft(mag * mag)]
        out = [tf.math.softsign(k[i] * maps[i]) for i in range(6)]
        return tf.stack(out, axis=-1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 32, 32, 6)


def learnable_physics_channels(inp, log_range=4.6):
    return LearnablePhysicsChannels()(inp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["learn", "fixed"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    args = ap.parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    assert gpus, "No GPU visible"
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    if args.mode == "learn":
        neuro_physics_hio.build_physics_channels = learnable_physics_channels  # used by both Guesser and Reader

    import eval_100ep_fair as ev
    from p1.data import encode_labels, load_data, make_split
    from p1.junk import junk_scores_for_split
    from p1.phase import sources_for_part

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr, thin_va = ev.thin_axis(tr_src["sources"]), ev.thin_axis(va_src["sources"])

    tag = "b2_learnphys" if args.mode == "learn" else "b2_rerun"
    for seed in args.seeds:
        ev.run_track_b(tag, "v3_153k_pro", seed, X, y, split, junk, tr_src, thin_tr, thin_va, LOG)
        if args.mode == "learn":
            m = keras.models.load_model(f"runs/research/fair100_{tag}_s{seed}/model.keras", compile=False)
            found = []
            for sub in m.layers:
                for l in getattr(sub, "layers", []):
                    if isinstance(l, LearnablePhysicsChannels):
                        found.append({"where": sub.name, "M": float(np.exp(l.log_m_bias.numpy())),
                                      "k": np.exp(l.log_k_bias.numpy()).round(2).tolist()})
            print("learned constants", json.dumps(found), flush=True)
            with Path(LOG).open("a") as f:
                f.write(json.dumps({"tag": tag, "seed": seed, "learned_constants": found}) + "\n")


if __name__ == "__main__":
    main()
