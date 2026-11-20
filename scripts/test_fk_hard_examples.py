"""Repeat the specialist seed test with 2x loss on the hardest quarter of training examples."""
import argparse
import json
import math
from pathlib import Path

import keras
import numpy as np
from keras import layers
from evaluate_fk_specialist import ROOT, BATCH, PAIR, F, K, combine, specialist_split
from p1.augment import training_dataset
from p1.data import load_data, make_split, encode_labels
from p1.models.cnn import cnn_base
from p1.predict import predict_proba
from p1.train import compile_model, set_seeds

FOLDER = ROOT / "runs/fk_hard_examples"


def train(images, labels, indices, seed):
    # Dataset row IDs from the original two-fold, out-of-fold CNN difficulty ranking.
    hard = np.loadtxt(ROOT / "results/fk-hard-training-indices.txt", dtype=int)
    selected = np.isin(indices, hard)
    assert selected.sum() == len(hard) == len(indices) // 4
    target = (labels[indices] == K).astype(int)
    weights = np.where(selected, 2, 1).astype("float32")
    weights /= weights.mean()
    set_seeds(seed)
    base = cnn_base(width=32)
    expert = keras.Model(base.input, layers.Dense(2, activation="softmax")(base.layers[-2].output),
                         name="weighted_fk_expert")
    onehot = keras.utils.to_categorical(target, 2)
    packed = np.column_stack([onehot, weights]).astype("float32")
    # Rotation changes only the image. Carry the sample weight through the same shuffling as its label.
    ds = training_dataset(images[indices], packed, {"rotate": 10}, BATCH, seed, 2)
    ds = ds.map(lambda image, data: (image, data[:, :2], data[:, 2]))
    steps = math.ceil(len(indices) / BATCH)
    compile_model(expert, keras.optimizers.schedules.CosineDecay(1e-3, 100 * steps), label_smoothing=0.05)
    expert.fit(ds, epochs=100, steps_per_epoch=steps, verbose=2)
    expert.save(FOLDER / f"expert-{seed}.keras")


def evaluate(images, labels, split, clean):
    val, truth = images[split.val], labels[split.val]
    backup = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    base = predict_proba(backup, val, BATCH)
    pred = base.argmax(1)
    routed = np.isin(pred, PAIR)
    pair = base[routed][:, PAIR]
    pair /= pair.sum(axis=1, keepdims=True)
    prior = json.loads((ROOT / "results/fk-expert-seeds-validation.json").read_text())["results"]
    results = {}
    for seed in (19, 20, 21):
        expert = keras.models.load_model(FOLDER / f"expert-{seed}.keras", compile=False)
        updated = pred.copy()
        updated[routed] = np.array(PAIR)[(pair + predict_proba(expert, val[routed], BATCH)).argmax(1)]
        correct = updated == truth
        if seed == 21:
            path = FOLDER / "combined-seed21.keras"
            combine(backup, expert).save(path)
            loaded = keras.models.load_model(path, compile=False)
            np.testing.assert_array_equal(predict_proba(loaded, val, BATCH).argmax(1), updated)
        results[str(seed)] = {"correct": int(correct.sum()), "ordinary_correct": prior[str(seed)]["correct"],
                              "nonjunk_correct": int(correct[clean].sum()),
                              "f_as_k_clean": int((clean & (truth == F) & (updated == K)).sum()),
                              "k_as_f_clean": int((clean & (truth == K) & (updated == F)).sum())}
    result = {"protocol": "Hardest quarter by out-of-fold CNN conditional f/k true-label probability receives double weight, normalized to mean one.",
              "validation": len(truth), "routed": int(routed.sum()), "backup_correct": int((truth == pred).sum()),
              "results": results}
    text = json.dumps(result, indent=2)
    (ROOT / "results/fk-hard-examples-validation.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--seed", type=int, choices=(19, 20, 21))
    args = parser.parse_args()
    images, letters = load_data(args.project / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    indices, clean = specialist_split(args.project, images, labels, split)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.seed is None:
        evaluate(images, labels, split, clean)
    else:
        train(images, labels, indices, args.seed)
