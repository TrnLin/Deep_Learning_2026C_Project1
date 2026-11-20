"""Compare one independently trained forest with two neural checkpoints on validation.

Run with PYTHONPATH=src python scripts/evaluate_forest_blends.py PROJECT_WITH_RUNS.
"""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from p1.data import encode_labels, load_data, make_split
from p1.models.classical import select_half_plane
from p1.models.cnn import ring_weights
from p1.predict import predict_proba

CHECKPOINTS = {"cnn": "20261119-100421_cnn_base_1d863d35",
               "resnet50": "20261119-120030_resnet50_8a058a66"}


def forest_features(images):
    flat = images.reshape(len(images), -1)
    return np.column_stack([select_half_plane(flat), flat @ ring_weights()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    root = parser.parse_args().project
    images, letters = load_data(root / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    with np.load(root / "cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz") as cache:
        train = split.train[cache["train"] <= 0.5]
        clean = cache["val"] <= 0.5
    val = images[split.val]
    truth = labels[split.val]
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                    n_jobs=12, random_state=21)
    forest.fit(forest_features(images[train]), labels[train])
    np.testing.assert_array_equal(forest.classes_, np.arange(9))
    forest_prob = forest.predict_proba(forest_features(val))
    forest_correct = forest_prob.argmax(axis=1) == truth

    def counts(correct):
        return {"correct": int(correct.sum()), "nonjunk_correct": int(correct[clean].sum())}

    results = {"split": split.fingerprint(), "n_train": len(train), "n_val": len(val),
               "n_nonjunk": int(clean.sum()), "forest": counts(forest_correct),
               "forest_parameters": forest.get_params(), "members": CHECKPOINTS}
    for name, run in CHECKPOINTS.items():
        model = keras.models.load_model(root / "runs" / run / "model.keras", compile=False)
        neural = predict_proba(model, val, 128)
        base = neural.argmax(axis=1) == truth
        results[name] = {**counts(base), "forest_only_correct": int((forest_correct & ~base).sum()),
                         "neural_only_correct": int((base & ~forest_correct).sum())}
        for w in (0.5, 0.75):
            correct = (w * neural + (1 - w) * forest_prob).argmax(axis=1) == truth
            results[f"{name}_weight_{w}"] = {**counts(correct), "fixed": int((correct & ~base).sum()),
                                             "lost": int((~correct & base).sum())}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
