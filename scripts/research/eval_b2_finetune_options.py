"""Reload each B2 alternative and score common HIO outputs, including new noise and geometry draws."""
import argparse
from pathlib import Path
import sys

import keras
import numpy as np
import tensorflow as tf

from p1.augment import redraw
from p1.data import encode_labels, load_data, make_split
from p1.phase import MAX_ROUND_TRIP, spectrum
from train_b2_measured_reader import batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("research_cache", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.export.resolve()))
    import second_proposal_hio

    gpu, = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    images, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters[split.val])
    fingerprint = split.fingerprint()
    with np.load(next(args.research_cache.glob(f"junk_{fingerprint}_*.npz"))) as z:
        clean = z["val"] <= 0.5
    with np.load(next(args.research_cache.glob(f"sources_val_{fingerprint}_*.npz"))) as z:
        eligible = np.flatnonzero(clean & (z["error"] <= MAX_ROUND_TRIP))
        old_rows = np.random.default_rng(19).choice(eligible, 1024, replace=False)
        rows = np.random.default_rng(731).choice(np.setdiff1d(eligible, old_rows), 1024, replace=False)
        src = tf.constant(z["sources"][rows], dtype=tf.float32)
    noise = tf.random.stateless_normal(src.shape, [731, 5])
    geometry = redraw(src, tf.random.experimental.stateless_split([731, 9], 7),
                      dict(src_rotate=24, src_shear=0.4, src_scale=0.16, src_aspect=0.16, src_elastic=2.0))
    tests = {"val": images[split.val], "noise02": spectrum(tf.maximum(src + 0.02 * noise, 0)).numpy(),
             "noise05": spectrum(tf.maximum(src + 0.05 * noise, 0)).numpy(), "geometry": spectrum(geometry).numpy()}
    for seed in args.seeds:
        folder = Path("runs/b2_finetune_options") / str(seed)
        previous = Path("runs/b2_measured_reader") / str(seed)
        suffix = "" if seed == 19 else f"_seed{seed}"
        base = keras.models.load_model(args.export / f"second_proposal_model{suffix}.keras", compile=False)
        init, hio, reader = base.layers[1:]
        models = {"baseline": reader}
        for arm in ["control", "measured", "half", "output", "gates_output", "branch",
                    "measured_image_only", "measured_error_only"]:
            path = (previous if arm in ("control", "measured") else folder) / f"{arm}.keras"
            m = keras.models.load_model(path, compile=False)
            assert all(np.array_equal(a, b) for a, b in zip(m.layers[1].get_weights(), init.get_weights()))
            assert m.layers[2].get_config() == hio.get_config()
            models[arm] = m.layers[-1]

        @tf.function(jit_compile=True)
        def solve(x):
            q = init(x, training=False)
            return hio([x, q["s0"], q["log_range"]])

        scores = {"y_val": y, "y_stress": y[rows], "clean": clean, "rows": rows}
        diag = keras.Model(models["branch"].inputs,
                           [models["branch"].get_layer(k).output for k in ("spatial_logits", "spectral_logits")])
        for name, x in tests.items():
            g, e = batches(solve, x, size=1024)
            for arm, classifier in models.items():
                p, = batches(lambda a, b, c: (classifier([a, b, c], training=False),), g, x, e)
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
                scores[f"{arm}_{name}"] = p
            if name == "val":
                a, b = batches(lambda a, b, c: diag([a, b, c], training=False), g, x, e)
                scores["spatial_pred"] = a.argmax(1)
                scores["spectral_pred"] = b.argmax(1)
        np.savez(folder / "evaluation.npz", **scores)
        print("Evaluated", seed, flush=True)


if __name__ == "__main__":
    main()
