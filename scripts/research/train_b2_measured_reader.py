"""Matched Reader fine-tuning from a B2 checkpoint; run one process per GPU/seed."""
import argparse
from contextlib import chdir
import json
import math
from pathlib import Path
import sys

import keras
import numpy as np
import tensorflow as tf

from p1.augment import redraw
from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.phase import MAX_ROUND_TRIP, spectrum


def batches(fn, *arrays, size=512):
    """Pad the final batch so XLA compiles a single graph for each function."""
    pieces = []
    for start in range(0, len(arrays[0]), size):
        idx = np.arange(start, start + size).clip(max=len(arrays[0]) - 1)
        count = min(size, len(arrays[0]) - start)
        pieces.append([v.numpy()[:count] for v in fn(*(tf.constant(a[idx]) for a in arrays))])
    return tuple(np.concatenate(part) for part in zip(*pieces))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("research_root", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--options", action="store_true", help="Compare fine-tuning depths and fusion designs")
    args = parser.parse_args()
    seed = args.seed
    root = args.research_root.resolve()
    sys.path.insert(0, str(root / "scripts/research"))
    sys.path.insert(0, str(args.checkpoint.resolve().parent))
    import second_proposal_hio  # register the saved model
    from eval_100ep_fair import load_2_teachers, thin_axis

    gpu, = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    out = Path("runs/b2_finetune_options" if args.options else "runs/b2_measured_reader") / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(seed)
    model = keras.models.load_model(args.checkpoint, compile=False)
    init, fixer, reader = model.layers[1:]
    with chdir(root):
        teacher = load_2_teachers()

    images, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    labels = encode_labels(letters)
    cache = root / "cache"
    fingerprint = split.fingerprint()
    with np.load(next(cache.glob(f"junk_{fingerprint}_*.npz"))) as z:
        clean_train = z["train"] <= JUNK_THRESHOLD
        clean_val = z["val"] <= JUNK_THRESHOLD
    with np.load(next(cache.glob(f"sources_{fingerprint}_*.npz"))) as z:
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
    # Each view contains (spectrum, measured image/error, control image/error, target).
    views = [(original, g, e, g, e, 0.55 * hard + 0.45 * q)]
    noise_rng = np.random.default_rng(seed)
    for view in range(2):
        parts = [draw(tf.constant(sources[i:i + 512]), tf.constant([seed + view * 100, i]))
                 for i in range(0, len(train), 512)]
        source, x = (np.concatenate(part) for part in zip(*parts))
        g, e = batches(solve, x)
        q, = batches(targets, source)
        fake = noise_rng.uniform(0.002, 0.006, e.shape).astype("float32")
        views.append((x, g, e, source, fake, 0.55 * hard + 0.45 * q))
        print("Prepared view", view + 1, flush=True)

    val = images[split.val]
    with np.load(next(cache.glob(f"sources_val_{fingerprint}_*.npz"))) as z:
        eligible = np.flatnonzero(clean_val & (z["error"] <= MAX_ROUND_TRIP))
        rows = np.random.default_rng(19).choice(eligible, 1024, replace=False)
        src = z["sources"][rows].astype("float32")
    noisy = spectrum(tf.maximum(src + tf.random.stateless_normal(src.shape, [42, 19], stddev=0.05), 0)).numpy()
    evaluation = []
    for x in (val, noisy):
        g, e = batches(solve, x, size=1024)
        evaluation.append((g, x, e))

    def evaluate(name):
        probs = [np.concatenate([reader([a[i:i + 512] for a in inputs], training=False).numpy()
                                 for i in range(0, len(inputs[0]), 512)]) for inputs in evaluation]
        np.savez(out / f"{name}.npz", val=probs[0], noisy=probs[1])
        return [p.argmax(1) for p in probs]

    baseline = evaluate("baseline")
    preds = {"baseline": baseline}
    epochs = 12
    bs = 128
    if args.options:
        original_weights = reader.get_weights()
        measured = keras.models.load_model(Path("runs/b2_measured_reader") / str(seed) / "measured.keras", compile=False)
        reader = measured.layers[-1]
        tuned_weights = reader.get_weights()
        preds["measured"] = evaluate("measured")
        reader.set_weights([(a + b) * 0.5 for a, b in zip(original_weights, tuned_weights)])
        preds["half"] = evaluate("half")
        measured.save(out / "half.keras")
        arms = ("output", "gates_output", "branch", "measured_image_only", "measured_error_only")
    else:
        arms = ("control", "measured")
    for arm in arms:
        # Fresh load also resets dropout RNG state and batch-normalization statistics.
        keras.utils.set_random_seed(seed)
        model = keras.models.load_model(args.checkpoint, compile=False)
        reader = model.layers[-1]
        if arm in ("output", "gates_output", "branch"):
            for layer in reader.layers:
                layer.trainable = (layer.name == "probs" or
                                   (arm == "gates_output" and isinstance(layer, keras.layers.Dense)))
            if arm == "branch":
                from b2_finetune_options import branch_reader
                reader = branch_reader(reader)
                x = keras.Input((32, 32), name="spectrum")
                initial = model.layers[1](x)
                g, err = model.layers[2]([x, initial["s0"], initial["log_range"]])
                model = keras.Model(x, reader([g, x, err]), name="b2_branch_fusion")
                assert sum(np.prod(w.shape) for w in reader.trainable_weights) == 177
        steps = math.ceil(len(train) / bs)
        lr = keras.optimizers.schedules.CosineDecay(0.00015, steps * epochs)
        opt = keras.optimizers.AdamW(lr, weight_decay=0.0002, use_ema=True, ema_momentum=0.995)
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
        reader.compile(optimizer=opt, loss="categorical_crossentropy", jit_compile=True)
        rng = np.random.default_rng(seed + 100)
        for epoch in range(epochs):
            selected = rng.integers(1, 3, size=len(train))
            selected[(rng.random(len(train)) < 0.25) | ~trusted] = 0
            digit_col = 3 if arm in ("control", "measured_error_only") else 1
            error_col = 4 if arm in ("control", "measured_image_only") else 2
            cols = (digit_col, 0, error_col, 5)
            arrays = []
            for col in cols:
                arr = np.empty_like(views[0][col])
                for v, bank in enumerate(views):
                    mask = selected == v
                    arr[mask] = bank[col][mask]
                arrays.append(arr)
            order = rng.permutation(len(train))
            for start in range(0, len(train), bs):
                ix = order[start:start + bs]
                reader.train_on_batch(tuple(a[ix] for a in arrays[:3]), arrays[3][ix])
        opt.finalize_variable_values(reader.trainable_variables)
        preds[arm] = evaluate(arm)
        model.save(out / f"{arm}.keras")
        print("Completed", arm, flush=True)

    val_y = labels[split.val]
    summary = {}
    for name, (pred, stress) in preds.items():
        fk = clean_val & (((pred == 5) & (val_y == 8)) | ((pred == 8) & (val_y == 5)))
        summary[name] = dict(all=int((pred == val_y).sum()), nonjunk=int((pred[clean_val] == val_y[clean_val]).sum()),
                             fk=int(fk.sum()), noisy=int((stress == val_y[rows]).sum()))
    for name in (("baseline", "half") if args.options else ("baseline", "control")):
        a = preds[name][0] == val_y
        b = preds["measured"][0] == val_y
        summary[f"measured_vs_{name}"] = dict(gains=int((~a & b).sum()), losses=int((a & ~b).sum()))
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
