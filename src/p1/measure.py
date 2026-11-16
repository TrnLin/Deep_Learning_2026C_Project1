"""Accuracy, size and speed measurements shared by every experiment.

Inference-time protocol (the same for every model, reported with the hardware):
* what is timed: predict_fn end to end (array conversion, forward pass, argmax, letter lookup), because
  that is what the evaluation calls;
* batch size: PREDICT_BATCH_SIZE inside predict_fn; the input is the 4,500 validation images;
* the first call on a freshly loaded model is recorded separately as the cold start (graph tracing / XLA
  compilation), since a grader timing one Cell 3 call would see it; then 1 more warm-up call, then the
  median and interquartile range of 20 timed calls; batch-1 latency is the median of 50 single-image calls;
* GPU: one RTX A6000 in the experiment process. CPU: a separate process with no GPU visible
  (`python3 -m p1.measure <model.keras>`), because the evaluation hardware is unknown.
MACs (multiply-accumulates) are counted analytically for convolution and dense layers only; they are a
hardware-independent cost that complements the timings.
"""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .config import CLASSES
from .predict import PREDICT_BATCH_SIZE, make_predict_fn


def accuracy_report(y_true, y_pred, junk):
    """Accuracy on all / non-junk / junk images, the junk-implied ceiling, and non-junk recall + confusion.

    y_true, y_pred: integer class indices. junk: boolean flags from the training-fitted detector.
    """
    y_true, y_pred, junk = np.asarray(y_true), np.asarray(y_pred), np.asarray(junk, dtype=bool)
    ok = y_true == y_pred
    clean = ~junk
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (y_true[clean], y_pred[clean]), 1)
    recall = confusion.diagonal() / np.maximum(confusion.sum(axis=1), 1)
    return {
        "acc_all": float(ok.mean()),
        "acc_nonjunk": float(ok[clean].mean()),
        "acc_junk": float(ok[junk].mean()) if junk.any() else None,
        "ceiling": float(1 - junk.mean() * (len(CLASSES) - 1) / len(CLASSES)),
        "junk_share": float(junk.mean()),
        "recall_nonjunk": {c: float(r) for c, r in zip(CLASSES, recall)},
        "confusion_nonjunk": confusion.tolist(),  # rows: true class, columns: predicted class
    }


def count_params(model):
    """Trainable parameters (the efficiency criterion) and non-trainable ones (e.g. BatchNorm statistics)."""
    trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    non_trainable = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
    return {"params_trainable": trainable, "params_non_trainable": non_trainable,
            "params_total": trainable + non_trainable}


def stored_values(estimator):
    """Numbers a fitted scikit-learn pipeline keeps for prediction: the classical analogue of a parameter
    count (EDA §9.2). They are not trainable parameters, so they are logged under their own name."""
    from sklearn.decomposition import PCA
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.svm import SVC

    total = 0
    for _, est in getattr(estimator, "steps", [(None, estimator)]):
        if isinstance(est, PCA):
            total += est.components_.size + est.mean_.size
        elif isinstance(est, StandardScaler):
            total += est.mean_.size + est.scale_.size
        elif isinstance(est, LogisticRegression):
            total += est.coef_.size + est.intercept_.size
        elif isinstance(est, SVC):
            total += est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size
        elif isinstance(est, (DummyClassifier, FunctionTransformer)):
            pass  # a single stored label / a fixed pixel selection
        else:
            return None
    return int(total)


def count_macs(model):
    """Multiply-accumulates per image for convolution and dense layers (nested models included)."""
    import keras

    total = 0
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            total += count_macs(layer)
            continue
        out_positions = int(np.prod(layer.output.shape[1:-1])) if len(layer.output.shape) > 2 else 1
        if hasattr(layer, "pointwise_kernel"):  # SeparableConv: depthwise then pointwise
            total += out_positions * (int(np.prod(layer.depthwise_kernel.shape))
                                      + int(np.prod(layer.pointwise_kernel.shape)))
        elif getattr(layer, "kernel", None) is not None:  # Conv*D, DepthwiseConv*D, Dense
            total += out_positions * int(np.prod(layer.kernel.shape))
    return total


def time_inference(predict_fn, X, warmup=2, repeats=20, latency_repeats=50):
    """Time predict_fn on X (see the module docstring for the protocol). Returns milliseconds.

    `first_call_ms` is a cold start only if predict_fn's model has not predicted before.
    """
    t0 = time.perf_counter()
    predict_fn(X)
    first_call = 1000 * (time.perf_counter() - t0)
    for _ in range(warmup - 1):
        predict_fn(X)
    batch = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        batch.append(1000 * (time.perf_counter() - t0))
    one = X[:1]
    for _ in range(warmup):
        predict_fn(one)
    single = []
    for _ in range(latency_repeats):
        t0 = time.perf_counter()
        predict_fn(one)
        single.append(1000 * (time.perf_counter() - t0))
    q1, med, q3 = np.percentile(batch, [25, 50, 75])
    return {"n_images": len(X), "batch_size": PREDICT_BATCH_SIZE, "first_call_ms": float(first_call),
            "total_ms_median": float(med),
            "total_ms_iqr": float(q3 - q1), "ms_per_image": float(med / len(X)),
            "latency_ms_median": float(np.median(single))}


def cpu_timing(model_path, n_images=4500, seed=0):
    """Time predict_fn for a saved model in a fresh process with no GPU visible."""
    src = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3",
               PYTHONPATH=os.pathsep.join(filter(None, [str(src), os.environ.get("PYTHONPATH")])))
    out = subprocess.run([sys.executable, "-m", "p1.measure", str(model_path), "--n", str(n_images),
                          "--seed", str(seed)], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def environment_info():
    """Versions and hardware, stored with every run (the report must state them for any timing)."""
    import keras
    import sklearn
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    gpu = tf.config.experimental.get_device_details(gpus[0]).get("device_name") if gpus else None
    cpu = None
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = platform.processor() or None
    return {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
            "numpy": np.__version__, "sklearn": sklearn.__version__, "gpu": gpu, "gpus_visible": len(gpus),
            "cpu": cpu, "cpu_count": os.cpu_count(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


if __name__ == "__main__":  # CPU timing worker, started by cpu_timing()
    import argparse

    parser = argparse.ArgumentParser(description="Time predict_fn of a saved .keras model")
    parser.add_argument("model_path")
    parser.add_argument("--n", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import keras

    model = keras.models.load_model(args.model_path)
    X = np.random.default_rng(args.seed).random((args.n, 32, 32), dtype=np.float32)  # content does not affect time
    result = time_inference(make_predict_fn(model), X, repeats=10, latency_repeats=20)
    result["device"] = "cpu"
    print(json.dumps(result))
