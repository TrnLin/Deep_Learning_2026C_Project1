"""Phase 1A (GPU 0): Train a diverse 3-model Privileged Digit+Spectrum Oracle Ensemble on split.train only.

Evaluates on split.val (NEVER touches split.test). Serves two purposes:
1. Establishes a tight lower bound on the Bayes-optimal accuracy achievable from |FFT(s)| alone.
2. Saves the privileged teacher models (cache/privileged_teachers/) for Phase 5 LUPI distillation.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from p1.augment import redraw
from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.train import set_seeds


def thin_axis(sources):
    """Minor-axis ink std in pixels (single strokes / hidden 1s sit below ~1.45)."""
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


def build_digit_cnn_swish(width=48, dropout=0.35):
    """Deep Swish CNN taking (s, x) or s alone. Here takes 2 channels: (s_norm, s_raw)."""
    inp = keras.Input((32, 32), name="digit")
    x = layers.Reshape((32, 32, 1))(inp)
    for f, n in [(width, 2), (width * 2, 2), (width * 4, 2)]:
        for _ in range(n):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("swish")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"oracle_cnn_swish_w{width}")


def se_block(x, ratio=8):
    ch = x.shape[-1]
    s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(ch // ratio, 8), activation="swish")(s)
    s = layers.Dense(ch, activation="sigmoid")(s)
    s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])


def res_block(x, filters, strides=1):
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("swish")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    y = se_block(y)
    if strides != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=strides, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.Activation("swish")(layers.Add()([y, shortcut]))


def build_digit_seresnet(width=40, dropout=0.35):
    inp = keras.Input((32, 32), name="digit")
    x = layers.Reshape((32, 32, 1))(inp)
    x = layers.Conv2D(width, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    for stage, f in enumerate([width, width * 2, width * 4]):
        x = res_block(x, f, strides=1 if stage == 0 else 2)
        x = res_block(x, f, strides=1)
    x = layers.MaxPooling2D(2)(x)  # 8 -> 4
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    out = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inp, out, name=f"oracle_seresnet_w{width}")


def build_joint_digit_spec(width=40, dropout=0.35):
    """Privileged dual-input teacher: sees BOTH the reconstructed digit s AND exact spectrum x!"""
    inp_s = keras.Input((32, 32), name="digit")
    inp_x = keras.Input((32, 32), name="spectrum")

    def enc(t, w):
        t = layers.Reshape((32, 32, 1))(t)
        for stage, f in enumerate([w, w * 2, w * 4]):
            t = res_block(t, f, strides=1 if stage == 0 else 2)
            t = res_block(t, f, strides=1)
        t = layers.MaxPooling2D(2)(t)
        return layers.Flatten()(t)

    fs = enc(inp_s, width)
    fx = enc(inp_x, width // 2)
    h = layers.Dropout(dropout)(layers.Concatenate()([fs, fx]))
    out = layers.Dense(9, activation="softmax")(h)
    return keras.Model([inp_s, inp_x], out, name=f"oracle_joint_w{width}")


def make_oracle_dataset(X_tr, s_tr, trusted_tr, y_tr_oh, aug, batch_size, seed, dual=False, keep_share=0.20):
    digits_tf = tf.constant(s_tr, tf.float32)
    specs_tf = tf.constant(X_tr, tf.float32)
    trust_tf = tf.constant(trusted_tr, tf.bool)

    @tf.function(jit_compile=True)
    def aug_chunk(g, x, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=10)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[8]) < keep_share
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw(g, seeds[:7], aug)
        g_out = tf.where(do_aug[:, None, None], g_new, g)
        x_out = tf.where(do_aug[:, None, None], spectrum(g_new), x)
        flip = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[7]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        # Also random +-1 px roll on digit (doesn't change spectrum!)
        return g_out, x_out

    def gen():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(s_tr))
            g_parts, x_parts = [], []
            for i, st in enumerate(range(0, len(s_tr), 2048)):
                rows = order[st:st + 2048]
                g_c, x_c = aug_chunk(
                    tf.gather(digits_tf, rows),
                    tf.gather(specs_tf, rows),
                    tf.gather(trust_tf, rows),
                    tf.constant([seed, ep * 1000 + i], tf.int64),
                )
                g_parts.append(g_c.numpy())
                if dual:
                    x_parts.append(x_c.numpy())
            ge = np.concatenate(g_parts)
            ye = y_tr_oh[order]
            if dual:
                xe = np.concatenate(x_parts)
                for st in range(0, len(s_tr), batch_size):
                    yield (ge[st:st + batch_size], xe[st:st + batch_size]), ye[st:st + batch_size]
            else:
                for st in range(0, len(s_tr), batch_size):
                    yield ge[st:st + batch_size], ye[st:st + batch_size]
            ep += 1

    if dual:
        sig = (
            (tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32)),
            tf.TensorSpec([None, 9], tf.float32),
        )
    else:
        sig = (tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 9], tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")

    thin_tr = thin_axis(tr_src["sources"])
    thin_va = thin_axis(va_src["sources"])
    j_tr = junk["train"] > JUNK_THRESHOLD
    j_va = junk["val"] > JUNK_THRESHOLD
    clean_v = ~j_va
    hidden_v = clean_v & (thin_va < 1.45)

    keep_tr = (~j_tr) & (thin_tr >= 1.45)
    print(f"Train kept: {keep_tr.sum()} / {len(split.train)} (dropped {j_tr.sum()} junk + {((~j_tr) & (thin_tr < 1.45)).sum()} hidden 1s)", flush=True)

    X_tr = X[split.train[keep_tr]]
    s_tr = tr_src["sources"][keep_tr].astype(np.float32)
    trusted_tr = tr_src["error"][keep_tr] <= MAX_ROUND_TRIP
    y_tr = y[split.train[keep_tr]]
    y_tr_oh = keras.utils.to_categorical(y_tr, 9)

    X_va = X[split.val]
    s_va = va_src["sources"].astype(np.float32)
    y_va = y[split.val]

    AUG = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    EPOCHS, BS = 160, 128
    steps = math.ceil(len(s_tr) / BS)

    out_dir = Path("cache/privileged_teachers")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("oracle_cnn_swish_s19", lambda: build_digit_cnn_swish(48), 19, False),
        ("oracle_seresnet_s20", lambda: build_digit_seresnet(40), 20, False),
        ("oracle_joint_s21", lambda: build_joint_digit_spec(40), 21, True),
        ("oracle_joint_s19", lambda: build_joint_digit_spec(40), 19, True),
    ]

    all_probs = {}
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    for name, builder, seed, dual in specs:
        save_path = out_dir / f"{name}.keras"
        if save_path.exists():
            keras.backend.clear_session()
            model = keras.models.load_model(save_path, compile=False)
            dt = 0.0
        else:
            keras.backend.clear_session()
            set_seeds(seed, deterministic=False)
            model = builder()
            lr = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=1e-4,
                decay_steps=EPOCHS * steps,
                alpha=0.0,
                warmup_target=1e-3,
                warmup_steps=5 * steps,
            )
            opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
            opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
            model.compile(
                optimizer=opt,
                loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                metrics=["accuracy"],
                jit_compile=True,
            )
            ds = make_oracle_dataset(X_tr, s_tr, trusted_tr, y_tr_oh, AUG, BS, seed, dual=dual, keep_share=0.20)
            t0 = time.perf_counter()
            model.fit(ds, steps_per_epoch=steps, epochs=EPOCHS, verbose=0)
            opt.finalize_variable_values(model.trainable_variables)
            dt = time.perf_counter() - t0
            model.save(save_path)

        if dual:
            p1 = model.predict([s_va, X_va], batch_size=512, verbose=0)
            p2 = model.predict([s_va[:, ::-1, ::-1], X_va], batch_size=512, verbose=0)
        else:
            p1 = model.predict(s_va, batch_size=512, verbose=0)
            p2 = model.predict(s_va[:, ::-1, ::-1], batch_size=512, verbose=0)
        probs = 0.5 * (p1 + p2)
        all_probs[name] = probs
        pred = probs.argmax(1)
        wrong = clean_v & (pred != y_va)
        fk = wrong & ~hidden_v & (((y_va == f_idx) & (pred == k_idx)) | ((y_va == k_idx) & (pred == f_idx)))
        other = wrong & ~hidden_v & ~fk
        print(
            f"{name:22s} ({dt:5.1f}s) | all={((pred == y_va).mean())*100:.2f}% ({(pred == y_va).sum()}/4500) | "
            f"nj={((pred[clean_v] == y_va[clean_v]).mean())*100:.2f}% | "
            f"no_h1={((pred[clean_v & ~hidden_v] == y_va[clean_v & ~hidden_v]).mean())*100:.2f}% | "
            f"errs={wrong.sum()} (h1={(wrong & hidden_v).sum()}, fk={fk.sum()}, other={other.sum()})",
            flush=True,
        )

    ens_probs = np.mean(list(all_probs.values()), axis=0)
    pred = ens_probs.argmax(1)
    wrong = clean_v & (pred != y_va)
    fk = wrong & ~hidden_v & (((y_va == f_idx) & (pred == k_idx)) | ((y_va == k_idx) & (pred == f_idx)))
    other = wrong & ~hidden_v & ~fk
    print("=" * 100, flush=True)
    print(
        f"PRIVILEGED ENSEMBLE (4 models) | all={((pred == y_va).mean())*100:.2f}% ({(pred == y_va).sum()}/4500) | "
        f"nj={((pred[clean_v] == y_va[clean_v]).mean())*100:.2f}% ({(pred[clean_v] == y_va[clean_v]).sum()}/{clean_v.sum()}) | "
        f"no_h1={((pred[clean_v & ~hidden_v] == y_va[clean_v & ~hidden_v]).mean())*100:.2f}% | "
        f"errs={wrong.sum()} (h1={(wrong & hidden_v).sum()}, fk={fk.sum()}, other={other.sum()})",
        flush=True,
    )
    # Confusion matrix of ensemble
    conf = np.zeros((9, 9), dtype=int)
    np.add.at(conf, (y_va[clean_v], pred[clean_v]), 1)
    print("\nPRIVILEGED ENSEMBLE Confusion matrix (nonjunk):", flush=True)
    print("    " + " ".join(f"{c:>4}" for c in CLASSES), flush=True)
    for i, c in enumerate(CLASSES):
        errs = conf[i].sum() - conf[i, i]
        print(f"{c}:  " + " ".join(f"{v:4d}" for v in conf[i]) + f"  | errs={errs:2d} rec={conf[i, i]/conf[i].sum():.3f}", flush=True)

    np.save(out_dir / "ensemble_val_probs.npy", ens_probs)
    summary = {
        "models": {
            k: {
                "acc_all": float((v.argmax(1) == y_va).mean()),
                "acc_nonjunk": float((v.argmax(1)[clean_v] == y_va[clean_v]).mean()),
            }
            for k, v in all_probs.items()
        },
        "ensemble": {
            "acc_all": float((pred == y_va).mean()),
            "acc_nonjunk": float((pred[clean_v] == y_va[clean_v]).mean()),
            "acc_no_hidden1": float((pred[clean_v & ~hidden_v] == y_va[clean_v & ~hidden_v]).mean()),
            "errors_total": int(wrong.sum()),
            "errors_hidden1": int((wrong & hidden_v).sum()),
            "errors_fk": int(fk.sum()),
            "errors_other": int(other.sum()),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
