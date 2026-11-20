"""Train seeds 19/20 separately, then compare them with seed 21 and their mean on validation."""
import argparse
import json
from pathlib import Path

import keras
import numpy as np

from evaluate_fk_specialist import BATCH, F, K, PAIR, ROOT, combine, fit_expert, specialist_split
from p1.data import encode_labels, load_data, make_split
from p1.predict import make_predict_fn, predict_proba
from p1.measure import time_inference

FOLDER = ROOT / "runs/fk_expert_seeds"


def evaluate(images, truth, clean):
    previous = keras.models.load_model(ROOT / "runs/hybrid_cnn_fk_specialist/model.keras", compile=False)
    backup = keras.models.load_model(ROOT / "exports/cnn_w32_rotation_ensemble.keras", compile=False)
    base = predict_proba(backup, images, BATCH)
    reference = base.argmax(1)
    routed = np.isin(reference, PAIR)
    pair = base[routed][:, PAIR]
    conditional = pair / pair.sum(axis=1, keepdims=True)
    inputs = keras.Input((32, 32))
    outputs, probabilities = [], []
    for seed in (19, 20, 21):
        if seed == 21:
            expert = previous.get_layer("fk_expert")
        else:
            expert = keras.models.load_model(FOLDER / f"expert-{seed}.keras", compile=False)
        expert.name = f"fk_expert_{seed}"
        outputs.append(expert(inputs, training=False))
        probabilities.append(predict_proba(expert, images[routed], BATCH))
    results, preds = {}, {}
    for name, p in zip(("19", "20", "21", "ensemble"), [*probabilities, np.mean(probabilities, axis=0)]):
        pred = reference.copy()
        pred[routed] = np.array(PAIR)[(conditional + p).argmax(1)]
        preds[name] = pred
        ok, base_ok = pred == truth, reference == truth
        results[name] = {"correct": int(ok.sum()), "clean_correct": int(ok[clean].sum()),
                         "fixed": int((ok & ~base_ok).sum()), "lost": int((base_ok & ~ok).sum()),
                         "clean_f_as_k": int((clean & (truth == F) & (pred == K)).sum()),
                         "clean_k_as_f": int((clean & (truth == K) & (pred == F)).sum())}
    assert (reference == truth).sum() == 3916 and results["21"]["correct"] == 3922
    specialist = keras.Model(inputs, keras.layers.Average()(outputs), name="mean_fk_expert")
    system = combine(backup, specialist)
    path = FOLDER / "combined.keras"
    system.save(path)
    loaded = keras.models.load_model(path, compile=False)
    np.testing.assert_array_equal(predict_proba(loaded, images, BATCH).argmax(1), preds["ensemble"])
    old_ok, new_ok = preds["21"] == truth, preds["ensemble"] == truth
    result = {"split": "ce1ae4ceb3b1", "validation": len(truth), "routed": int(routed.sum()),
              "nonjunk": int(clean.sum()), "results": results, "backup_correct": int((reference == truth).sum()),
              "fixed_vs_21": int((~old_ok & new_ok).sum()), "lost_vs_21": int((old_ok & ~new_ok).sum()),
              "combined_bytes": path.stat().st_size, "reload_label_disagreements": 0}
    for name, model in [("one_specialist", previous), ("three_specialists", loaded)]:
        timing = time_inference(make_predict_fn(model, BATCH), images)
        timing.pop("first_call_ms")
        timing["batch_size"] = BATCH
        result.setdefault("gpu_timing", {})[name] = timing
    text = json.dumps(result, indent=2)
    (ROOT / "results/fk-expert-seeds-validation.json").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--train-seed", type=int, choices=(19, 20))
    args = parser.parse_args()
    images, letters = load_data(args.project / "student_dataset.npz")
    labels = encode_labels(letters)
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    train, clean = specialist_split(args.project, images, labels, split)
    if args.train_seed is not None:
        expert = fit_expert(images[train], (labels[train] == K).astype("int32"), args.train_seed)
        FOLDER.mkdir(parents=True, exist_ok=True)
        expert.save(FOLDER / f"expert-{args.train_seed}.keras")
    else:
        evaluate(images[split.val], labels[split.val], clean)


if __name__ == "__main__":
    main()
