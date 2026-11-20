"""Train an f/k expert and evaluate two fixed routing rules. Run with PYTHONPATH=src."""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
from keras import layers, ops

from p1.config import CLASSES
from p1.junk import fit_junk_detector
from p1.data import load_data, make_split, encode_labels
from p1.models.cnn import cnn_base
from p1.predict import predict_proba, make_predict_fn
from p1.train import set_seeds, train_model
from p1.measure import time_inference

ROOT = Path(__file__).resolve().parents[1]
F, K = CLASSES.index("f"), CLASSES.index("k")
PAIR = [F, K]
BATCH = 128


def combine(backup, expert):
    """For routed images return probabilities conditional on f/k; otherwise retain all nine."""
    image = keras.Input((32, 32))
    base = backup(image, training=False)
    binary = expert(image, training=False)
    pair = ops.take(base, PAIR, axis=1)
    pooled = (pair / ops.sum(pair, axis=1, keepdims=True) + binary) / 2
    winner = ops.argmax(base, axis=1)
    route = ops.logical_or(ops.equal(winner, F), ops.equal(winner, K))
    nine = ops.matmul(pooled, ops.one_hot(ops.convert_to_tensor(PAIR), len(CLASSES)))
    return keras.Model(image, ops.where(ops.expand_dims(route, -1), nine, base),
                       name="hybrid_cnn_fk_specialist")


def specialist_split(project, images, labels, split):
    cache = project / "cache" / f"junk_{split.fingerprint()}_s19_50_30_0.97_5.npz"
    if cache.exists():
        with np.load(cache) as data:
            train_scores, val_scores = data["train"], data["val"]
    else:
        train_scores, detector = fit_junk_detector(images[split.train], labels[split.train], seed=19)
        val_scores = detector.score(images[split.val])
    train = split.train[(train_scores <= 0.5) & np.isin(labels[split.train], PAIR)]
    return train, val_scores <= 0.5


def fit_expert(images, target, seed):
    set_seeds(seed)
    architecture = cnn_base(width=32)
    expert = keras.Model(architecture.input, layers.Dense(2, activation="softmax")(architecture.layers[-2].output),
                         name="fk_expert")
    train_model(expert, images, target, epochs=100, batch_size=BATCH, schedule="cosine",
                augment={"rotate": 10}, label_smoothing=0.05, seed=seed, verbose=2)
    return expert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project
    images, letters = load_data(project / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    labels = encode_labels(letters)
    train, clean = specialist_split(project, images, labels, split)
    target = (labels[train] == K).astype("int32")
    expert = fit_expert(images[train], target, 21)
    backup = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    val = images[split.val]
    truth = labels[split.val]
    base = predict_proba(backup, val, BATCH)
    pred = base.argmax(1)
    routed = np.isin(pred, PAIR)
    base_ok = pred == truth
    assert int(base_ok.sum()) == 3916
    binary = predict_proba(expert, val[routed], BATCH)
    pair = base[routed][:, PAIR]
    conditional = pair / pair.sum(axis=1, keepdims=True)
    predictions = {"backup": pred}
    for name, score in [("blend", (conditional + binary) / 2), ("expert_only", binary)]:
        updated = pred.copy()
        updated[routed] = np.asarray(PAIR)[score.argmax(1)]
        predictions[name] = updated
    metrics = {}
    for name, prediction in predictions.items():
        correct = prediction == truth
        metrics[name] = {
            "correct": int(correct.sum()), "nonjunk_correct": int(correct[clean].sum()),
            "fixed": int((correct & ~base_ok).sum()), "lost": int((~correct & base_ok).sum()),
            "nonjunk_f_as_k": int((clean & (truth == F) & (prediction == K)).sum()),
            "nonjunk_k_as_f": int((clean & (truth == K) & (prediction == F)).sum())}
    result = {"split": split.fingerprint(), "seed": 21, "epochs": 100,
              "training_f": int((target == 0).sum()), "training_k": int(target.sum()),
              "validation": len(val), "nonjunk": int(clean.sum()), "routed": int(routed.sum()),
              "primary_rule": "Backup top-1 f or k: mean of normalized backup pair and expert; otherwise backup.",
              "metrics": metrics}
    model = combine(backup, expert)
    folder = ROOT / "runs/hybrid_cnn_fk_specialist"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.keras"
    model.save(path)
    loaded = keras.models.load_model(path, compile=False)
    probs = predict_proba(loaded, val, BATCH)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(probs.argmax(1), predictions["blend"])
    result.update(parameters=loaded.count_params(), bytes=path.stat().st_size, reload_disagreements=0)
    if metrics["blend"]["correct"] > metrics["backup"]["correct"]:
        for name, m in [("backup", backup), ("specialist_system", loaded)]:
            timing = time_inference(make_predict_fn(m, BATCH), val)
            timing.pop("first_call_ms")
            timing["batch_size"] = BATCH
            result.setdefault("timing_gpu", {})[name] = timing
    text = json.dumps(result, indent=2)
    (ROOT / "results/fk-specialist-validation.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
