"""Cross-fit ResNet50 for the saved two-fold CNN scores. Run with PYTHONPATH=src.

Run fold 0 and fold 1 (one GPU each), then judge. Each command takes the project
directory containing student_dataset.npz and the two original full-fit checkpoints.
"""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from p1.data import encode_labels, load_data, make_split
from p1.junk import fit_junk_detector
from p1.models.pretrained import resnet50
from p1.predict import predict_proba
from p1.train import set_seeds, train_model

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/resnet_judge"
MEMBERS = {"cnn": "20261119-100421_cnn_base_1d863d35",
           "resnet50": "20261119-120030_resnet50_8a058a66"}


def train_fold(images, labels, split, folds, n):
    fit, excluded = folds[n]
    with np.load(ROOT / f"cache/forest_judge/fold-{n}.npz") as saved:
        assert saved["fingerprint"].item() == split.fingerprint()
        np.testing.assert_array_equal(excluded, saved["indices"])
        cnn = saved["features"][:, :9]
        fit_count = int(saved["n_fit"])
    set_seeds(21)
    scores, _ = fit_junk_detector(images[fit], labels[fit], seed=19)
    cleaned = fit[scores <= 0.5]
    assert len(cleaned) == fit_count
    model = resnet50(size=224)
    stats = train_model(model, images[cleaned], labels[cleaned], epochs=100,
                        schedule="cosine", fine_tune={"after": 20, "learning_rate": 1e-4},
                        augment={"rotate": 10}, seed=21, verbose=2)
    assert stats["epochs_run"] == 100
    resnet = predict_proba(model, images[excluded], 128)
    temp = CACHE / f"pending-{n}.npz"
    np.savez(temp, indices=excluded, x=np.column_stack([cnn, resnet]), fit_count=len(cleaned),
             split=split.fingerprint(), train_seconds=stats["train_seconds"])
    temp.replace(CACHE / f"fold-{n}.npz")


def judge(project, images, labels, split, folds):
    features, rows, fit_counts = [], [], []
    for i, (_, excluded) in enumerate(folds):
        with np.load(CACHE / f"fold-{i}.npz") as f:
            assert f["split"].item() == split.fingerprint()
            np.testing.assert_array_equal(excluded, f["indices"])
            features.append(f["x"])
            rows.append(excluded)
            fit_counts.append(int(f["fit_count"]))
    idx, x = np.concatenate(rows), np.concatenate(features)
    np.testing.assert_array_equal(np.sort(idx), split.train)
    assert x.shape == (21000, 18) and np.isfinite(x).all()
    head = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(x, labels[idx])
    assert head.n_iter_.max() < head.max_iter
    np.testing.assert_array_equal(head.classes_, np.arange(9))
    validation, targets = images[split.val], labels[split.val]
    p = {}
    models = {}
    for name, run in MEMBERS.items():
        models[name] = keras.models.load_model(project / "runs" / run / "model.keras", compile=False)
        p[name] = predict_proba(models[name], validation, 128)
    combined = np.column_stack([p["cnn"], p["resnet50"]])
    p["judge"] = head.predict_proba(combined)
    p["equal_mean"] = (p["cnn"] + p["resnet50"]) / 2
    backup = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    p["backup"] = predict_proba(backup, validation, 128)
    ok = {name: prob.argmax(axis=1) == targets for name, prob in p.items()}
    with np.load(project / "cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz") as cache:
        clean = cache["val"] <= 0.5
    disagree = p["cnn"].argmax(axis=1) != p["resnet50"].argmax(axis=1)
    result = {"split": split.fingerprint(), "members": MEMBERS, "judge_training_rows": len(idx),
              "fold_clean_training_counts": fit_counts, "fold_seed": 21, "folds": 2,
              "head": "18-to-9 multinomial logistic regression, L2, C=1",
              "validation": len(targets), "nonjunk": int(clean.sum()), "disagreements": int(disagree.sum()),
              "metrics": {name: {"correct": int(a.sum()), "nonjunk_correct": int(a[clean].sum()),
                                 "disagreements_correct": int(a[disagree].sum()),
                                 "fixed_by_judge": int((~a & ok["judge"]).sum()),
                                 "lost_by_judge": int((a & ~ok["judge"]).sum())} for name, a in ok.items()}}
    assert result["metrics"]["backup"]["correct"] == 3916
    if ok["judge"].sum() > ok["backup"].sum():
        from p1.measure import time_inference
        from p1.predict import make_predict_fn
        inp = keras.Input((32, 32))
        joined = keras.layers.Concatenate()([m(inp, training=False) for m in models.values()])
        output = keras.layers.Dense(9, activation="softmax")
        stack = keras.Model(inp, output(joined))
        output.set_weights([head.coef_.T, head.intercept_])
        predicted = predict_proba(stack, validation, 128)
        np.testing.assert_array_equal(predicted.argmax(1), p["judge"].argmax(1))
        for key, m in [("backup", backup), ("judge", stack)]:
            timing = time_inference(make_predict_fn(m, 128), validation)
            timing.pop("first_call_ms")
            timing["batch_size"] = 128
            result.setdefault("timing_gpu", {})[key] = timing
        stack.save(CACHE / "candidate.keras")
    path = ROOT / "results/resnet-judge-validation.json"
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
    CACHE.mkdir(parents=True, exist_ok=True)
    images, letters = load_data(args.project / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=21)
    folds = [(split.train[a], split.train[b]) for a, b in cv.split(split.train, labels[split.train])]
    if args.mode == "fold":
        train_fold(images, labels, split, folds, args.number)
    else:
        judge(args.project, images, labels, split, folds)


if __name__ == "__main__":
    main()
