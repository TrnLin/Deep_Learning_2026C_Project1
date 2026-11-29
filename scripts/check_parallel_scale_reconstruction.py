"""Time one-image width-32 inference and check parallel scale trials against the original GPU views.

From the project root:
    CUDA_VISIBLE_DEVICES=1 TF_FORCE_GPU_ALLOW_GROWTH=true PYTHONPATH=src .venv/bin/python \
        scripts/check_parallel_scale_reconstruction.py --verify-all

The normal check uses 128 fixed validation rows. --verify-all additionally checks every stored view.
"""

import argparse
import json
from time import perf_counter

import keras
import numpy as np
import tensorflow as tf

from p1.config import CLASSES
from p1.data import make_split
from p1.locks import timing_exclusive
from p1.multiview_predict import make_early_exit_predict_fn, source_views, views_proba


def check_views(model, x, truth, rows, reference, expected):
    counts = dict(images=len(rows), validation_chunk=16, seeds=[0, 1, 2], source_pixel_differences=0,
                  range_differences=0, max_abs_source_difference=0.0, max_abs_error_difference=0.0,
                  label_differences_vs_original_gpu=0, correct=0)
    for start in range(0, len(rows), 512):
        idx = rows[start:start + 512]
        with timing_exclusive():
            fresh = source_views(x[idx], chunk=16, parallel_scales=True)
            pred = views_proba(model, fresh["sources"]).argmax(1)
        delta = np.abs(fresh["sources"] - reference["sources"][:, idx])
        err = np.abs(fresh["error"] - reference["error"][:, idx])
        counts["source_pixel_differences"] += int(np.count_nonzero(delta))
        counts["range_differences"] += int(np.count_nonzero(fresh["log_range"] != reference["log_range"][:, idx]))
        counts["max_abs_source_difference"] = max(counts["max_abs_source_difference"], float(delta.max()))
        counts["max_abs_error_difference"] = max(counts["max_abs_error_difference"], float(err.max()))
        counts["label_differences_vs_original_gpu"] += int(np.count_nonzero(pred != expected[idx]))
        counts["correct"] += int((np.asarray(CLASSES)[pred] == truth[idx]).sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    gpu = tf.config.list_physical_devices("GPU")
    if not gpu:
        raise RuntimeError("The comparison requires a GPU.")
    with np.load("student_dataset.npz") as data:
        labels = data["labels"]
        split = make_split(labels)
        assert split.fingerprint() == "ce1ae4ceb3b1"
        x, truth = data["images"][split.val], labels[split.val]
    model = keras.models.load_model("exports/source_w32_min.keras", compile=False)
    reference_file = "runs/multiview/val-views-seeds-0-1-2.npz"
    with np.load(reference_file) as data:
        reference = {name: data[name] for name in ("sources", "error", "log_range")}
    expected = np.load("runs/multiview/val-pred-w32-19.npy")
    idx = np.random.default_rng(314).choice(len(x), 128, replace=False)
    predict = [make_early_exit_predict_fn(model, parallel_scales=p) for p in (False, True)]
    times = [[], []]
    changed = 0
    with timing_exclusive():
        for k, fn in enumerate(predict):
            source_views(x[:1], parallel_scales=bool(k))
            fn(x[:1])
        for i in range(12):
            calls = [None, None]
            for k in ((0, 1) if i % 2 == 0 else (1, 0)):
                start = perf_counter()
                calls[k] = predict[k](x[idx[i:i + 1]]).item()
                times[k].append(perf_counter() - start)
            changed += int(calls[0] != calls[1])
    sample = check_views(model, x, truth, idx, reference, expected)
    result = {
        "device": tf.config.experimental.get_device_details(gpu[0])["device_name"],
        "split": split.fingerprint(), "width": 32, "weights": "source_w32_min.keras",
        "sample_seed": 314, "sample_ordinals": idx.tolist(), "single_label_changes": changed,
        "baseline_s": times[0], "parallel_s": times[1],
        "baseline_median_s": float(np.median(times[0])), "parallel_median_s": float(np.median(times[1])),
        "max_abs_source_delta_vs_cached": sample["max_abs_source_difference"],
        "source_pixels_changed": sample["source_pixel_differences"],
        "max_abs_error_delta": sample["max_abs_error_difference"], "log_range_changes": sample["range_differences"],
        "labels_changed_vs_saved": sample["label_differences_vs_original_gpu"],
    }
    if args.verify_all:
        result["full_validation"] = check_views(model, x, truth, np.arange(len(x)), reference, expected)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
