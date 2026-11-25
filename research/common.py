"""Shared helpers for the overnight search (research/). Validation only; the hold-out test part is never read."""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "research" / "out"
SRC_AUG = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}


def setup(gpu):
    os.chdir(ROOT)
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")  # several small runs share one GPU
    from p1.config import select_gpu
    select_gpu(gpu)


def load():
    """Data, cleaned training rows, reconstructed digits for train and val, junk flags."""
    from p1.runner import prepare_data, training_indices
    from p1.phase import MAX_ROUND_TRIP, sources_for_part
    data = prepare_data()
    tr = training_indices(data, 0.5)
    rows = np.searchsorted(data.split.train, tr)
    st = sources_for_part(data.X, data.split, "train")
    sv = sources_for_part(data.X, data.split, "val")
    return {
        "data": data, "tr": tr, "va": data.split.val,
        "Xtr": data.X[tr], "ytr": data.y[tr], "Xva": data.X[data.split.val], "yva": data.y[data.split.val],
        "Str": st["sources"][rows], "trusted_tr": st["error"][rows] <= MAX_ROUND_TRIP,
        "Sva": sv["sources"], "trusted_va": sv["error"] <= MAX_ROUND_TRIP,
        "junk_va": data.val_junk_flags(),
    }


def report(y, pred, junk):
    ok = pred == y
    return {"correct": int(ok.sum()), "acc_all": float(ok.mean()),
            "nonjunk_correct": int(ok[~junk].sum()), "acc_nonjunk": float(ok[~junk].mean())}


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def cosine_adamw(model, steps, lr=1e-3, wd=1e-4, loss=None):
    import keras
    sched = keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps, alpha=0.0)
    opt = keras.optimizers.AdamW(learning_rate=sched, weight_decay=wd)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=loss or keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                  metrics=["accuracy"])
    return model


def epoch_stream(make_epoch, n, batch_size, x_shape=(32, 32), y_dim=9):
    """tf.data stream of batches from make_epoch(epoch) -> (x, y) numpy arrays of n rows."""
    import tensorflow as tf

    def gen():
        epoch = 0
        while True:
            x, y = make_epoch(epoch)
            for s in range(0, n, batch_size):
                yield x[s:s + batch_size], y[s:s + batch_size]
            epoch += 1
    sig = (tf.TensorSpec([None, *x_shape], tf.float32), tf.TensorSpec([None, y_dim], tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


def redrawer(digits, augment, seed, chunk=2048):
    """Returns f(rows, epoch) -> redrawn digits (numpy, same order as rows), on the GPU."""
    import tensorflow as tf
    from p1.augment import redraw
    digits = tf.constant(digits, tf.float32)

    @tf.function(jit_compile=True)
    def one(g, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=8)
        return redraw(g, seeds[:7], augment)

    def f(rows, epoch):
        parts = []
        for i, s in enumerate(range(0, len(rows), chunk)):
            parts.append(one(tf.gather(digits, rows[s:s + chunk]), tf.constant([seed, epoch * 1000 + i], tf.int64)))
        return tf.concat(parts, 0)
    return f


def load_fold(fold=-1):
    """Like load(), but fold >= 0 gives fold `fold` of a 3-fold split of the development images (train + val)."""
    if fold < 0:
        return load()
    from sklearn.model_selection import StratifiedKFold
    from p1.config import SEED
    from p1.data import encode_labels, load_data, make_split
    from p1.junk import JUNK_PARAMS, fit_junk_detector
    from p1.phase import MAX_ROUND_TRIP, sources_for_part
    X, letters = load_data(ROOT / "student_dataset.npz")
    y = encode_labels(letters)
    split = make_split(letters)
    dev = np.sort(np.concatenate([split.train, split.val]))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(dev, letters[dev]))
    S, trusted = np.zeros_like(X), np.zeros(len(X), bool)
    for part in ("train", "val"):
        found = sources_for_part(X, split, part)
        rows = getattr(split, part)
        S[rows], trusted[rows] = found["sources"], found["error"] <= MAX_ROUND_TRIP
    tr, va = dev[folds[fold][0]], dev[folds[fold][1]]
    path = OUT / f"junk_fold{fold}.npz"
    if not path.exists():
        oof, detector = fit_junk_detector(X[tr], letters[tr], SEED, **JUNK_PARAMS)
        tmp = OUT / f"junk_fold{fold}_{os.getpid()}.npz"
        np.savez(tmp, train=oof, val=detector.score(X[va]))
        os.replace(tmp, path)
    with np.load(path) as j:
        jt, jv = j["train"], j["val"]
    tr = tr[jt <= 0.5]
    return {"tr": tr, "va": va, "Xtr": X[tr], "ytr": y[tr], "Xva": X[va], "yva": y[va], "Str": S[tr],
            "trusted_tr": trusted[tr], "Sva": S[va], "trusted_va": trusted[va], "junk_va": jv > 0.5}
