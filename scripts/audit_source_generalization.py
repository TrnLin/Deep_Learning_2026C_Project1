"""Audit existing source checkpoints and split integrity. Run from the project root with PYTHONPATH=src.

The held-out images are fingerprinted for duplicate detection. No predictor is applied to them.
"""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import keras
import numpy as np

from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, make_split
from p1.phase import sources_for_part
from p1.predict import predict_proba


def split_checks(images, parts):
    hashes = {}
    for part, indices in parts.items():
        hashes[part] = {hashlib.sha256(images[i].tobytes()).digest() for i in indices}
    pairs = list(combinations(parts, 2))
    return {
        "sizes": {part: len(indices) for part, indices in parts.items()},
        "all_indices_partition_dataset": np.array_equal(
            np.sort(np.concatenate(list(parts.values()))), np.arange(len(images))
        ),
        "intersecting_indices": {
            f"{a}-{b}": len(np.intersect1d(parts[a], parts[b])) for a, b in pairs
        },
        "identical_spectra_across_splits": {
            f"{a}-{b}": len(hashes[a] & hashes[b]) for a, b in pairs
        },
        "identical_spectra_within_splits_extra_rows": {
            part: len(indices) - len(hashes[part]) for part, indices in parts.items()
        },
    }


def nearest_train_spectra(train, val):
    """Exhaustive untransformed pixel RMS nearest neighbour. Bound working memory by chunking."""
    train = train.reshape(len(train), -1)
    val = val.reshape(len(val), -1)
    squared_norm = np.einsum("ij,ij->i", train, train)
    distances = []
    for start in range(0, len(val), 128):
        q = val[start:start + 128]
        nearest = (squared_norm[None, :] - 2 * (q @ train.T)).argmin(axis=1)
        distances.extend(np.sqrt(np.mean((q - train[nearest]) ** 2, axis=1)))
    return {"pairs_compared": len(train) * len(val), "minimum_rms": float(np.min(distances)),
            "median_nearest_rms": float(np.median(distances))}


def cache_alignment(spectra, sources, stored_error):
    """Recompute the forward spectrum independently and compare each cache row's recorded error."""
    errors = []
    for start in range(0, len(sources), 256):
        stop = start + 256
        level = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(sources[start:stop]), axes=(-2, -1))))
        level -= level.min(axis=(-2, -1), keepdims=True)
        level /= np.maximum(level.max(axis=(-2, -1), keepdims=True), 1e-12)
        errors.extend(np.sqrt(np.mean((level - spectra[start:stop]) ** 2, axis=(1, 2))))
    return {"rows": len(errors),
            "max_abs_difference_from_recorded_roundtrip_rms": float(np.max(np.abs(errors - stored_error)))}


def main():
    with np.load("student_dataset.npz") as data:
        images, labels = data["images"], data["labels"]
        keys = data.files
    split = make_split(labels)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    parts = {"train": split.train, "val": split.val, "test": split.test}
    audit = {"dataset_keys": keys, "split": split.fingerprint(), "overlap": split_checks(images, parts),
             "nearest_val_to_train_spectra": nearest_train_spectra(images[split.train], images[split.val])}
    truth = encode_labels(labels)
    with np.load(f"cache/junk_{split.fingerprint()}_s19_50_30_0.97_5.npz") as scores:
        clean = {part: scores[part] <= JUNK_THRESHOLD for part in ("train", "val")}
    cache = {part: sources_for_part(images, split, part) for part in clean}
    audit["source_cache_alignment"] = {
        part: cache_alignment(images[parts[part]], data["sources"], data["error"]) for part, data in cache.items()
    }
    audit["matched_clean_counts"] = {p: int(mask.sum()) for p, mask in clean.items()}
    audit["inference"] = "One ordinary unaugmented reconstruction, inference mode, same clean threshold on both splits"
    audit["families"] = {}
    for width, directory in ((16, Path("runs/source_cnn_w16")), (32, Path("runs/source_cnn"))):
        family = []
        for seed in (19, 20, 21):
            model = keras.models.load_model(directory / f"seed-{seed}.keras", compile=False)
            history = json.loads((directory / f"seed-{seed}-history.json").read_text())["history"]
            row = {"seed": seed, "epochs": len(history["accuracy"])}
            for part, mask in clean.items():
                predicted = predict_proba(model, cache[part]["sources"][mask]).argmax(axis=1)
                row[f"{part}_clean_correct"] = int((predicted == truth[parts[part]][mask]).sum())
            row["clean_gap_pp"] = 100 * (row["train_clean_correct"] / clean["train"].sum()
                                         - row["val_clean_correct"] / clean["val"].sum())
            row["validation_accuracy_peak_minus_final_pp"] = 100 * (max(history["val_accuracy"])
                                                                    - history["val_accuracy"][-1])
            for metric in ("accuracy", "val_accuracy", "val_loss"):
                row[f"{metric}_epochs_81_90"] = float(np.mean(history[metric][80:90]))
                row[f"{metric}_epochs_91_100"] = float(np.mean(history[metric][90:100]))
            family.append(row)
        audit["families"][str(width)] = family
    gains = {}
    val_truth = truth[split.val]
    for width in (16, 32):
        gains[str(width)] = {}
        for seed in (19, 20, 21):
            source = np.load(f"runs/multiview/val-pred-w{width}-{seed}.npy") == val_truth
            with np.load(f"runs/source_cnn/validation-probs-{seed}.npz") as saved:
                incumbent = saved["spectrum"].argmax(axis=1) == val_truth
            gains[str(width)][str(seed)] = {
                name: int(source[mask].sum() - incumbent[mask].sum())
                for name, mask in (("clean", clean["val"]), ("flagged", ~clean["val"]))
            }
    audit["three_view_net_correct_vs_same_seed_incumbent"] = gains
    log = [json.loads(line) for line in Path("results/runs.jsonl").read_text().splitlines()]
    audit["logged_runs_on_same_validation"] = sum(row["split"] == split.fingerprint() for row in log)
    Path("results/source-generalization-audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
