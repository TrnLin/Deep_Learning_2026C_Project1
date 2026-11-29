"""Inference-only speed option for the submitted width-32 CNN: fold BatchNorm into the convolutions and compare.

    PYTHONPATH=src python3 scripts/benchmark_fused_inference.py [--rounds 40]

No training, and the submission file is only read. CPU only (CUDA_VISIBLE_DEVICES=""); the hold-out test split is
never touched, only the 4,500 validation images of the fixed split.

1. Fold. Each Conv2D (3x3, no bias) -> BatchNormalization -> ReLU block becomes one Conv2D with a bias and a built-in
   ReLU activation. At inference BatchNorm computes gamma * (z - mean) / sqrt(var + eps) + beta from its stored moving
   statistics, an affine map per output channel, so with s = gamma / sqrt(var + eps) it is exact to scale the kernel's
   output-channel slices by s and add the bias beta - s * mean. Dropout is the identity at inference and is dropped.
   Reshape, MaxPooling2D, Flatten and the softmax Dense layer are copied unchanged.
   The conjugate symmetry of the spectra (cnn_half) is not used: the trained convolutions see all 32 rows with zero
   "same" padding, so cropping rows would change the outputs; only the exact fold is applied.
2. Save as exports/s4043097_project1_model_fused.keras (built-in layers only), reload it without compiling, and check
   on the validation images: predictions, accuracy and the largest probability difference against the original.
3. Time both models in this one process, interleaved (A B B A order per round), with predict_on_batch as Cell 2 calls
   it: one 1,024-image batch, one 128-image batch, and all 4,500 images in Cell 2's 128-image loop.
   Writes results/fused-inference-speed.json.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["KERAS_BACKEND"] = "tensorflow"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402

from p1.config import CLASSES, find_root  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402

SOURCE = "s4043097_project1_model.keras"
FUSED = "s4043097_project1_model_fused.keras"
SPLIT_FINGERPRINT = "ce1ae4ceb3b1"


def fold(model):
    """Return a new model with every Conv2D -> BatchNormalization -> ReLU folded into one Conv2D(activation="relu")."""
    blocks = model.layers[1:]  # skip the InputLayer
    inputs = keras.Input(model.input_shape[1:], name="spectrum")
    x, i, folded = inputs, 0, 0
    while i < len(blocks):
        layer = blocks[i]
        if isinstance(layer, layers.Conv2D):
            bn, relu = blocks[i + 1], blocks[i + 2]
            assert isinstance(bn, layers.BatchNormalization) and isinstance(relu, layers.ReLU), (bn, relu)
            assert not layer.use_bias and layer.activation is keras.activations.linear
            assert bn.axis in (-1, [-1], [3], 3) and bn.center and bn.scale
            assert relu.max_value is None and relu.negative_slope == 0 and relu.threshold == 0
            kernel = layer.kernel.numpy().astype(np.float64)
            gamma, beta, mean, var = (w.numpy().astype(np.float64) for w in
                                      (bn.gamma, bn.beta, bn.moving_mean, bn.moving_variance))
            scale = gamma / np.sqrt(var + bn.epsilon)
            conv = layers.Conv2D(layer.filters, layer.kernel_size, strides=layer.strides, padding=layer.padding,
                                 dilation_rate=layer.dilation_rate, use_bias=True, activation="relu",
                                 name=f"{layer.name}_bn_relu")
            x = conv(x)
            conv.set_weights([(kernel * scale).astype(np.float32), (beta - scale * mean).astype(np.float32)])
            i, folded = i + 3, folded + 1
        elif isinstance(layer, layers.Dropout):
            i += 1  # identity at inference
        elif isinstance(layer, (layers.Reshape, layers.MaxPooling2D, layers.Flatten, layers.Dense)):
            clone = layer.__class__.from_config(layer.get_config())
            x = clone(x)
            clone.set_weights(layer.get_weights())
            i += 1
        else:
            raise TypeError(f"unexpected layer {layer.name} ({type(layer).__name__})")
    return keras.Model(inputs, x, name=f"{model.name}_fused"), folded


def predict(model, images, batch=128):
    """Cell 2's loop: predict_on_batch over 128-image batches, probabilities concatenated."""
    return np.concatenate([model.predict_on_batch(images[i:i + batch]) for i in range(0, len(images), batch)])


def summary(ms):
    ms = np.asarray(ms)
    return {"median_ms": float(np.median(ms)), "p25_ms": float(np.percentile(ms, 25)),
            "p75_ms": float(np.percentile(ms, 75)), "min_ms": float(ms.min()), "n": int(len(ms))}


def benchmark(models, workloads, rounds, warmup=5):
    """Interleaved timing: per round, A B B A for every workload, so drift and thermal effects hit both alike."""
    for run in workloads.values():
        for m in models.values():
            for _ in range(warmup):
                run(m)
    times = {w: {k: [] for k in models} for w in workloads}
    names = list(models)
    for r in range(rounds):
        order = names + names[::-1] if r % 2 == 0 else names[::-1] + names
        for w, run in workloads.items():
            for k in order:
                t0 = time.perf_counter()
                run(models[k])
                times[w][k].append((time.perf_counter() - t0) * 1e3)
    out = {}
    for w in workloads:
        out[w] = {k: summary(v) for k, v in times[w].items()}
        a, b = np.asarray(times[w][names[0]]), np.asarray(times[w][names[1]])
        out[w]["speedup_median"] = float(np.median(a) / np.median(b))
        out[w]["paired_ratio_median"] = float(np.median(a / b))  # per-slot pairs, robust to drift
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=40)
    args = parser.parse_args()
    assert not tf.config.list_physical_devices("GPU"), "GPU visible; this benchmark is CPU only"

    repo = find_root()
    src_path, fused_path = repo / "exports" / SOURCE, repo / "exports" / FUSED
    source_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    original = keras.models.load_model(src_path, compile=False)
    fused, n_folded = fold(original)
    fused.save(fused_path)
    fused = keras.models.load_model(fused_path, compile=False)  # check and time the saved file, not the in-memory one
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == source_sha, "submission file changed"

    images, letters = load_data(repo / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == SPLIT_FINGERPRINT, split.fingerprint()
    X, y = images[split.val], letters[split.val]
    p_orig, p_fused = predict(original, X), predict(fused, X)
    classes = np.array(list(CLASSES))
    pred_orig, pred_fused = classes[p_orig.argmax(1)], classes[p_fused.argmax(1)]
    diff = np.abs(p_orig - p_fused)
    # Margin of the original between its top two classes: how close any image is to an argmax flip.
    top2 = np.sort(p_orig, axis=1)[:, -2:]
    parity = {
        "n_val": int(len(y)),
        "val_correct_original": int((pred_orig == y).sum()),
        "val_correct_fused": int((pred_fused == y).sum()),
        "val_acc_original": float((pred_orig == y).mean()),
        "val_acc_fused": float((pred_fused == y).mean()),
        "n_prediction_disagreements": int((pred_orig != pred_fused).sum()),
        "max_abs_prob_diff": float(diff.max()),
        "mean_abs_prob_diff": float(diff.mean()),
        "min_top2_margin_original": float((top2[:, 1] - top2[:, 0]).min()),
        "probabilities_bitwise_equal": bool(np.array_equal(p_orig, p_fused)),
    }

    batch1024, batch128 = X[:1024], X[:128]
    workloads = {
        "batch_1024": lambda m: m.predict_on_batch(batch1024),
        "batch_128": lambda m: m.predict_on_batch(batch128),
        "cell2_loop_4500": lambda m: predict(m, X),
    }
    timing = benchmark({"original": original, "fused": fused}, workloads, args.rounds)

    record = {
        "purpose": "inference-only speed option: BatchNorm folded into Conv2D, ReLU fused, Dropout removed",
        "source_file": f"exports/{SOURCE}", "source_sha256": source_sha,
        "fused_file": f"exports/{FUSED}", "fused_sha256": hashlib.sha256(fused_path.read_bytes()).hexdigest(),
        "fused_size_mb": round(fused_path.stat().st_size / 1e6, 3),
        "blocks_folded": n_folded,
        "layers_original": len(original.layers), "layers_fused": len(fused.layers),
        "layer_types_fused": sorted({type(l).__name__ for l in fused.layers}),
        "params_original": int(original.count_params()), "params_fused": int(fused.count_params()),
        "split": SPLIT_FINGERPRINT, "data": "validation part only (4,500 images); hold-out test split not used",
        "parity": parity,
        "timing_protocol": {"device": "CPU (CUDA_VISIBLE_DEVICES='')", "call": "model.predict_on_batch",
                            "rounds": args.rounds, "warmup_per_model_and_workload": 5,
                            "order": "interleaved A B B A per round, alternating which model leads"},
        "timing": timing,
        "environment": {"python": platform.python_version(), "keras": keras.__version__, "tensorflow": tf.__version__,
                        "cpu_count": os.cpu_count(), "machine": platform.machine(),
                        "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads() or "default",
                        "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads() or "default"},
    }
    out = repo / "results" / "fused-inference-speed.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    sys.exit(main())
