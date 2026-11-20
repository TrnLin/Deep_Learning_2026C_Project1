"""Fit a fixed head on cached frozen CNN/ResNet50 features and verify the exported graph.

Run with PYTHONPATH=src python scripts/evaluate_frozen_feature_fusion.py PROJECT_WITH_RUNS.
"""
import argparse
import json
import math
from pathlib import Path

import keras
import numpy as np
from keras import layers

from p1.data import encode_labels, load_data, make_split
from p1.predict import make_predict_fn, predict_proba
from p1.train import compile_model, set_seeds

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {"cnn": "20261119-100421_cnn_base_1d863d35",
           "resnet50": "20261119-120030_resnet50_8a058a66"}
BATCH = 128
EPOCHS = 40


def build_extractor(project):
    image = keras.Input((32, 32), name="spectrum")
    parts = []
    for name, run in MEMBERS.items():
        base = keras.models.load_model(project / "runs" / run / "model.keras", compile=False)
        dropout = base.layers[-2]
        assert isinstance(dropout, layers.Dropout)
        branch = keras.Model(base.input, dropout.input, name=f"{name}_features")
        branch.trainable = False
        features = branch(image, training=False)
        assert features.shape[-1] == 2048
        parts.append(layers.UnitNormalization(axis=-1, name=f"{name}_unit")(features))
    return keras.Model(image, layers.Concatenate()(parts), name="frozen_features")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    project = parser.parse_args().project
    set_seeds(21)
    images, letters = load_data(project / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    with np.load(project / "cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz") as f:
        train = split.train[f["train"] <= 0.5]
        clean = f["val"] <= 0.5
    extractor = build_extractor(project)
    print("Caching training features", flush=True)
    features = predict_proba(extractor, images[train], BATCH)
    assert features.shape == (len(train), 4096) and np.isfinite(features).all()
    head = keras.Sequential([keras.Input((4096,)), layers.Dense(64, activation="relu"),
                             layers.Dropout(0.3), layers.Dense(9, activation="softmax")], name="fusion_head")
    lr = keras.optimizers.schedules.CosineDecay(1e-3, EPOCHS * math.ceil(len(train) / BATCH))
    compile_model(head, lr, weight_decay=1e-4, label_smoothing=0.05)
    head.fit(features, keras.utils.to_categorical(labels[train], 9), batch_size=BATCH,
             epochs=EPOCHS, verbose=2)

    image = keras.Input((32, 32))
    fusion = keras.Model(image, head(extractor(image, training=False)), name="frozen_cnn_resnet50")
    assert len(extractor.trainable_weights) == 0
    assert sum(int(np.prod(w.shape)) for w in fusion.trainable_weights) == head.count_params()
    path = ROOT / "runs/frozen_feature_fusion/model.keras"
    path.parent.mkdir(parents=True, exist_ok=True)
    fusion.save(path)
    validation = images[split.val]
    truth = labels[split.val]
    expected = predict_proba(head, predict_proba(extractor, validation, BATCH), BATCH)
    loaded = keras.models.load_model(path, compile=False)
    pred = predict_proba(loaded, validation, BATCH)
    np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(pred.argmax(1), expected.argmax(1))
    backup = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    base = predict_proba(backup, validation, BATCH).argmax(1) == truth
    correct = pred.argmax(1) == truth
    assert base.sum() == 3916
    result = {"split": split.fingerprint(), "seed": 21, "members": MEMBERS, "training_images": len(train),
              "features": "2048 pre-dropout features per frozen branch, unit-normalized per branch",
              "head": "Dense(64, relu), Dropout(0.3), Dense(9, softmax)", "epochs": EPOCHS,
              "head_parameters": head.count_params(), "total_parameters": loaded.count_params(),
              "size_bytes": path.stat().st_size, "validation_images": len(truth),
              "correct": int(correct.sum()), "backup_correct": int(base.sum()),
              "nonjunk_images": int(clean.sum()), "nonjunk_correct": int(correct[clean].sum()),
              "backup_nonjunk_correct": int(base[clean].sum()),
              "fixed_vs_backup": int((correct & ~base).sum()), "lost_vs_backup": int((~correct & base).sum()),
              "max_reload_error_vs_cached": float(np.max(np.abs(pred - expected))),
              "reload_label_disagreements": int((pred.argmax(1) != expected.argmax(1)).sum())}
    if correct.sum() > base.sum():
        from p1.measure import time_inference
        for name, model in [("backup", backup), ("fusion", loaded)]:
            timing = time_inference(make_predict_fn(model, BATCH), validation)
            timing.pop("first_call_ms")
            timing["batch_size"] = BATCH
            result.setdefault("gpu_timing", {})[name] = timing
    text = json.dumps(result, indent=2)
    (ROOT / "results/frozen-feature-fusion-validation.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
