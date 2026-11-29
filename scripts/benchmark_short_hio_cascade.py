"""Compare 800 and 200 HIO steps in the fixed width-32 cascade on two validation sets.

Run from the repository root with one visible GPU:
    CUDA_VISIBLE_DEVICES=1 TF_FORCE_GPU_ALLOW_GROWTH=true OPENBLAS_NUM_THREADS=1 \
        TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 PYTHONPATH=src \
        .venv/bin/python scripts/benchmark_short_hio_cascade.py
"""
import json
from pathlib import Path
from time import perf_counter

import keras
import numpy as np
import tensorflow as tf
from scipy.stats import binomtest

from p1.data import encode_labels, make_split
from p1.locks import timing_exclusive
from p1.phase import PHASE_PARAMS
from p1.source_predict import predict_cascade


def benchmark_split(x, y, config):
    primary, source = [keras.models.load_model(config[key], compile=False) for key in ("spectrum", "source")]
    seconds = {800: [], 200: []}
    labels = {}
    common_route = None
    # Warm both paths, then time twice in opposite order. Exclude lock and loading.
    for budget in (800, 200, 800, 200, 200, 800):
        with timing_exclusive():
            start = perf_counter()
            proba, route = predict_cascade(x, primary, source, margin=0.5, reconstruction_seed=0,
                                         max_routed=900, hio_iterations=budget)
            prediction = proba.argmax(axis=1)
            elapsed = perf_counter() - start
        seconds[budget].append(elapsed)
        if budget in labels:
            np.testing.assert_array_equal(labels[budget], prediction)
        labels[budget] = prediction
        if common_route is not None:
            np.testing.assert_array_equal(common_route, route)
        common_route = route
        print(budget, round(elapsed, 3), int(np.count_nonzero(prediction == y)), flush=True)
    before, after = labels[800] == y, labels[200] == y
    wins = int(np.sum(~before & after))
    losses = int(np.sum(before & ~after))
    if int(before.sum()) != config["correct"] or int(common_route.sum()) != config["routed"]:
        raise ValueError("Default solver did not reproduce the previous result")
    return {
        "n": len(y), "routed": int(common_route.sum()), "params_total": primary.count_params() + source.count_params(),
        "source": config["source"], "spectrum": config["spectrum"],
        "correct": {str(b): int(np.sum(p == y)) for b, p in labels.items()},
        "accuracy": {str(b): float(np.mean(p == y)) for b, p in labels.items()},
        "first_seconds": {str(b): t[0] for b, t in seconds.items()},
        "warm_seconds": {str(b): t[1:] for b, t in seconds.items()},
        "warm_median_seconds": {str(b): float(np.median(t[1:])) for b, t in seconds.items()},
        "warm_speedup": float(np.median(seconds[800][1:]) / np.median(seconds[200][1:])),
        "changed_labels": int(np.sum(labels[800] != labels[200])), "wins": wins, "losses": losses,
        "mcnemar_exact_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.,
    }


def main():
    baseline = json.loads(Path("results/budget-cascade-validation.json").read_text())
    gpu, = tf.config.list_physical_devices("GPU")
    with np.load("student_dataset.npz") as data:
        letters = data["labels"]
        original = make_split(letters)
        with np.load("runs/alternate_split/split.npz") as split:
            validations = {"original": original.val, "alternate": split["val"]}
        for indices in validations.values():
            assert len(indices) == 4500 and not np.intersect1d(indices, original.test).size
        images = data["images"]
    result = {
        "device": tf.config.experimental.get_device_details(gpu)["device_name"], "tensorflow": tf.__version__,
        "train_seed": 19, "margin": 0.5, "reconstruction_seed": 0, "max_routed": 900,
        "frozen_retrieval_settings": PHASE_PARAMS, "candidate_n_hio": 200,
        "timing": "Raw validation spectra to NumPy labels in one call, using an exclusive timing lock. "
                  "One warm-up per setting per split, followed by two timed runs in reverse order. Excludes model loading.",
        "splits": {},
    }
    for name, indices in validations.items():
        print(name, flush=True)
        result["splits"][name] = benchmark_split(images[indices], encode_labels(letters[indices]), baseline["splits"][name])
    Path("results/short-hio-cascade.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
