"""Re-run the adopted Reader fine-tune (arm "measured", seed 19) with a log after every epoch, for the learning curve.

Same recipe as scripts/research/train_b2_measured_reader.py; only the logging is added. The exported model is NOT
replaced: the re-run model is not saved. Run from this repo root (the research worktree holds caches and teachers):

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src <main checkout>/.venv/bin/python3 \
        personal/pages/b2-finetuned-benchmark/curves/finetune_logged.py <pre-fine-tune export> <research worktree>

Per epoch (EMA weights, as exported): soft-target loss on the epoch's training batches; accuracy and loss on the
real training spectra (their real Fixer rebuilds); validation accuracy (all, non-junk) and loss; noise sigma 0.05 set.
Epoch 0 is the checkpoint before the fine-tune. Validation part only; the hold-out is never touched.
"""
import json
import math
import sys
from contextlib import chdir
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from p1.augment import redraw
from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.phase import MAX_ROUND_TRIP, spectrum

HERE = Path(__file__).resolve().parent


def batches(fn, *arrays, size=512):
    pieces = []
    for start in range(0, len(arrays[0]), size):
        idx = np.arange(start, start + size).clip(max=len(arrays[0]) - 1)
        count = min(size, len(arrays[0]) - start)
        pieces.append([v.numpy()[:count] for v in fn(*(tf.constant(a[idx]) for a in arrays))])
    return tuple(np.concatenate(part) for part in zip(*pieces))


def main():
    checkpoint, root = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    seed = 19
    sys.path.insert(0, str(root / "scripts/research"))
    sys.path.insert(0, str(checkpoint.resolve().parent))
    import second_proposal_hio  # noqa: F401
    from eval_100ep_fair import load_2_teachers, thin_axis

    gpu, = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(checkpoint, compile=False)
    init, fixer, reader = model.layers[1:]
    with chdir(root):
        teacher = load_2_teachers()

    images, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    labels = encode_labels(letters)
    cache = root / "cache"
    fp = split.fingerprint()
    with np.load(next(cache.glob(f"junk_{fp}_*.npz"))) as z:
        clean_train = z["train"] <= JUNK_THRESHOLD
        clean_val = z["val"] <= JUNK_THRESHOLD
    with np.load(next(cache.glob(f"sources_{fp}_*.npz"))) as z:
        sources = z["sources"].astype("float32")
        keep = clean_train & (thin_axis(sources) >= 1.45)
        sources = sources[keep]
        trusted = z["error"][keep] <= MAX_ROUND_TRIP
    train = split.train[keep]
    y = labels[train]
    hard = np.eye(9, dtype="float32")[y] * 0.97 + 0.03 / 9

    @tf.function(jit_compile=True)
    def solve(x):
        q = init(x, training=False)
        return fixer([x, q["s0"], q["log_range"]])

    @tf.function(jit_compile=True)
    def targets(g):
        return (teacher(g),)

    aug = dict(src_rotate=12, src_shear=0.2, src_scale=0.08, src_aspect=0.08, src_elastic=1.0)

    @tf.function(jit_compile=True)
    def draw(g, key):
        keys = tf.random.experimental.stateless_split(key, num=7)
        v = redraw(g, keys, aug)
        return v, spectrum(v)

    original = images[train]
    g, e = batches(solve, original)
    q, = batches(targets, sources)
    views = [(original, g, e, g, e, 0.55 * hard + 0.45 * q)]
    noise_rng = np.random.default_rng(seed)
    for view in range(2):
        parts = [draw(tf.constant(sources[i:i + 512]), tf.constant([seed + view * 100, i])) for i in range(0, len(train), 512)]
        source, x = (np.concatenate(part) for part in zip(*parts))
        g, e = batches(solve, x)
        q, = batches(targets, source)
        fake = noise_rng.uniform(0.002, 0.006, e.shape).astype("float32")
        views.append((x, g, e, source, fake, 0.55 * hard + 0.45 * q))
        print("Prepared view", view + 1, flush=True)

    val = images[split.val]
    val_y = labels[split.val]
    with np.load(next(cache.glob(f"sources_val_{fp}_*.npz"))) as z:
        eligible = np.flatnonzero(clean_val & (z["error"] <= MAX_ROUND_TRIP))
        rows = np.random.default_rng(19).choice(eligible, 1024, replace=False)
        src = z["sources"][rows].astype("float32")
    noisy = spectrum(tf.maximum(src + tf.random.stateless_normal(src.shape, [42, 19], stddev=0.05), 0)).numpy()
    ev = {}
    for name, x in (("val", val), ("noisy", noisy)):
        g, e = batches(solve, x, size=1024)
        ev[name] = (g, x, e)
    ev["train"] = (views[0][1], views[0][0], views[0][2])  # real training spectra and their real Fixer rebuilds

    def predict(inputs):
        return np.concatenate([reader([a[i:i + 512] for a in inputs], training=False).numpy() for i in range(0, len(inputs[0]), 512)])

    def snapshot(epoch, train_loss):
        out = {"epoch": epoch, "train_soft_loss": train_loss}
        for name, yy, mask in (("train", y, None), ("val", val_y, clean_val), ("noisy", val_y[rows], None)):
            P = predict(ev[name])
            ok = P.argmax(1) == yy
            ce = -np.log(np.clip(P[np.arange(len(yy)), yy], 1e-12, 1))
            out[f"{name}_acc"] = float(ok.mean())
            out[f"{name}_ce"] = float(ce.mean())
            if mask is not None:
                out[f"{name}_acc_nj"] = float(ok[mask].mean())
                out[f"{name}_ce_nj"] = float(ce[mask].mean())
        print(json.dumps(out), flush=True)
        return out

    log = [snapshot(0, None)]
    epochs, bs = 12, 128
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(checkpoint, compile=False)
    reader = model.layers[-1]
    steps = math.ceil(len(train) / bs)
    lr = keras.optimizers.schedules.CosineDecay(0.00015, steps * epochs)
    opt = keras.optimizers.AdamW(lr, weight_decay=0.0002, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    reader.compile(optimizer=opt, loss="categorical_crossentropy", jit_compile=True)
    rng = np.random.default_rng(seed + 100)
    for epoch in range(epochs):
        selected = rng.integers(1, 3, size=len(train))
        selected[(rng.random(len(train)) < 0.25) | ~trusted] = 0
        arrays = []
        for col in (1, 0, 2, 5):
            arr = np.empty_like(views[0][col])
            for v, bank in enumerate(views):
                mask = selected == v
                arr[mask] = bank[col][mask]
            arrays.append(arr)
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(train), bs):
            ix = order[start:start + bs]
            losses.append(float(reader.train_on_batch(tuple(a[ix] for a in arrays[:3]), arrays[3][ix])))
        raw = [v.numpy() for v in reader.trainable_variables]
        opt.finalize_variable_values(reader.trainable_variables)  # evaluate with the EMA weights, as exported
        log.append(snapshot(epoch + 1, float(np.mean(losses))))
        for v, w in zip(reader.trainable_variables, raw):
            v.assign(w)
    (HERE / "finetune_s19.json").write_text(json.dumps({"seed": seed, "n_train": int(len(train)), "log": log}, indent=1))
    print("wrote finetune_s19.json")


if __name__ == "__main__":
    main()
