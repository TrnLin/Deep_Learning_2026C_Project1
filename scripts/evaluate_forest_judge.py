"""Run 'fold 0', 'fold 1', then 'judge', each followed by the project path (PYTHONPATH=src).

The folds may run concurrently on separate GPUs. Each fold refits the cleaning detector,
CNN, and forest on its fitting partition, and scores its untouched half of the training set.
"""
import argparse
import json
import os
from pathlib import Path

import keras
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from evaluate_forest_blends import CHECKPOINTS, forest_features
from p1.data import encode_labels, load_data, make_split
from p1.junk import fit_junk_detector
from p1.models.cnn import cnn_base
from p1.predict import predict_proba
from p1.train import set_seeds, train_model

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/forest_judge"
SEED = 21


def fit_forest(images, labels, fit):
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt",
                                   n_jobs=12, random_state=SEED)
    model.fit(forest_features(images[fit]), labels[fit])
    np.testing.assert_array_equal(model.classes_, np.arange(9))
    return model


def fit_fold(images, labels, fit, excluded, fold, fingerprint):
    set_seeds(SEED)
    scores, _ = fit_junk_detector(images[fit], labels[fit], seed=19)
    cleaned = fit[scores <= 0.5]
    model = cnn_base(width=32)
    print(f"Fold {fold}: {len(cleaned)} fit images, {len(excluded)} excluded images", flush=True)
    train_model(model, images[cleaned], labels[cleaned], schedule="cosine", epochs=100,
                label_smoothing=0.05, augment={"rotate": 10}, seed=SEED)
    cnn = predict_proba(model, images[excluded], 128)
    forest = fit_forest(images, labels, cleaned)
    features = np.column_stack((cnn, forest.predict_proba(forest_features(images[excluded]))))
    CACHE.mkdir(parents=True, exist_ok=True)
    temp = CACHE / f"fold-{fold}-{os.getpid()}.npz"
    np.savez(temp, indices=excluded, features=features, n_fit=len(cleaned), fingerprint=fingerprint)
    temp.replace(CACHE / f"fold-{fold}.npz")
    print(f"Fold {fold} complete", flush=True)


def evaluate(project, images, labels, split, folds):
    blocks, indices, fit_counts = [], [], []
    for fold, (_, excluded) in enumerate(folds):
        with np.load(CACHE / f"fold-{fold}.npz") as f:
            assert f["fingerprint"].item() == split.fingerprint()
            np.testing.assert_array_equal(f["indices"], excluded)
            blocks.append(f["features"])
            indices.append(excluded)
            fit_counts.append(int(f["n_fit"]))
    rows = np.concatenate(indices)
    np.testing.assert_array_equal(np.sort(rows), split.train)
    x = np.concatenate(blocks)
    assert x.shape == (len(rows), 18) and np.isfinite(x).all()
    judge = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(x, labels[rows])
    cnn_only = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(x[:, :9], labels[rows])
    assert cnn_only.n_iter_.max() < cnn_only.max_iter
    assert judge.n_iter_.max() < judge.max_iter
    np.testing.assert_array_equal(judge.classes_, np.arange(9))

    with np.load(project / "cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz") as cache:
        clean_train = split.train[cache["train"] <= 0.5]
        clean_val = cache["val"] <= 0.5
    val = images[split.val]
    truth = labels[split.val]
    model = keras.models.load_model(project / "runs" / CHECKPOINTS["cnn"] / "model.keras", compile=False)
    cnn = predict_proba(model, val, 128)
    forest = fit_forest(images, labels, clean_train).predict_proba(forest_features(val))
    scores = np.column_stack((cnn, forest))
    hybrid = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    predictions = {"cnn": cnn.argmax(1), "forest": forest.argmax(1),
                   "blend75": (0.75 * cnn + 0.25 * forest).argmax(1),
                   "hybrid_cnn": predict_proba(hybrid, val, 128).argmax(1),
                   "cnn_only_judge": cnn_only.predict(cnn), "judge": judge.predict(scores)}
    correct = {key: value == truth for key, value in predictions.items()}
    result = {"split": split.fingerprint(), "protocol": "2-fold stratified stacking",
              "fold_split_seed": SEED, "cnn_checkpoint": CHECKPOINTS["cnn"],
              "fold_clean_train_counts": fit_counts, "judge_training_rows": len(rows),
              "judge": "18 probability inputs, 9 softmax outputs, L2 logistic regression C=1",
              "validation_images": len(val), "nonjunk_images": int(clean_val.sum()),
              "metrics": {k: {"correct": int(v.sum()), "nonjunk_correct": int(v[clean_val].sum()),
                              "fixed_by_judge": int((~v & correct["judge"]).sum()),
                              "lost_by_judge": int((v & ~correct["judge"]).sum())}
                          for k, v in correct.items()}}
    disagreement = predictions["cnn"] != predictions["forest"]
    result["cnn_forest_disagreements"] = int(disagreement.sum())
    result["disagreements_correct"] = {k: int((v & disagreement).sum()) for k, v in correct.items()}
    path = ROOT / "results/forest-judge-validation.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    f = modes.add_parser("fold")
    f.add_argument("number", type=int, choices=(0, 1))
    f.add_argument("project", type=Path)
    modes.add_parser("judge").add_argument("project", type=Path)
    args = parser.parse_args()
    images, letters = load_data(args.project / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds = [(split.train[a], split.train[b]) for a, b in cv.split(split.train, labels[split.train])]
    if args.mode == "fold":
        fit_fold(images, labels, *folds[args.number], args.number, split.fingerprint())
    else:
        evaluate(args.project, images, labels, split, folds)


if __name__ == "__main__":
    main()
