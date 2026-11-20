"""Evaluate fixed three-view and three-seed averages on validation. Run with PYTHONPATH=src."""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from p1.augment import rotate, settle
from p1.data import encode_labels, load_data, make_split
from p1.predict import predict_proba

RUNS = {
    19: "20261119-075715_cnn_base_24742d0d",
    20: "20261119-100421_cnn_base_94c91c2b",
    21: "20261119-100421_cnn_base_1d863d35",
}


def rotated_view(images, degrees):
    blocks = []
    for start in range(0, len(images), 128):
        batch = tf.convert_to_tensor(images[start:start + 128])
        angles = tf.fill([len(batch)], np.float32(np.deg2rad(degrees)))
        blocks.append(settle(rotate(batch, angles)).numpy())
    return np.concatenate(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Project directory containing runs/, cache/ and student_dataset.npz")
    args = parser.parse_args()
    images, letters = load_data(args.project / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    images, labels = images[split.val], encode_labels(letters[split.val])
    with np.load(args.project / "cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz") as cache:
        clean = cache["val"] < 0.5

    views = [images, rotated_view(images, -5), rotated_view(images, 5)]
    direct, averaged = [], []
    output = {}
    for seed, run in RUNS.items():
        path = args.project / "runs" / run
        model = keras.models.load_model(path / "model.keras", compile=False)
        probabilities = [predict_proba(model, view, batch_size=128) for view in views]
        direct.append(probabilities[0])
        averaged.append(np.mean(probabilities, axis=0))
        predictions = direct[-1].argmax(axis=1)
        saved = np.load(path / "val_pred.npy")
        output[f"seed_{seed}_logged_disagreements"] = int(np.sum(predictions != saved))
    reference = direct[-1].argmax(axis=1) == labels
    settings = {f"seed_{seed}": p for seed, p in zip(RUNS, direct)}
    settings.update({f"seed_{seed}_views": p for seed, p in zip(RUNS, averaged)})
    settings["three_seeds"] = np.mean(direct, axis=0)
    settings["three_seeds_views"] = np.mean(averaged, axis=0)
    output["counts"] = {"all": len(labels), "nonjunk": int(clean.sum())}
    for name, p in settings.items():
        correct = p.argmax(axis=1) == labels
        output[name] = {
            "correct": int(correct.sum()),
            "nonjunk_correct": int(correct[clean].sum()),
            "fixed_vs_seed21": int(np.sum(correct & ~reference)),
            "lost_vs_seed21": int(np.sum(~correct & reference)),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
