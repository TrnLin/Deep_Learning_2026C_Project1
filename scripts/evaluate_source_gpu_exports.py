"""Verify deployment parameter counts and three-view validation predictions on GPU.

Run after export_source_inference_min.py and the three-view evaluation:
    PYTHONPATH=src python scripts/evaluate_source_gpu_exports.py --gpu 0
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from p1.config import JUNK_THRESHOLD, select_gpu
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    select_gpu(args.gpu)

    import keras
    import tensorflow as tf
    from export_source_inference_min import build_min
    from p1.measure import count_params
    from p1.multiview_predict import views_proba
    from summarize_accuracy_size import paired_report

    gpus = tf.config.list_physical_devices("GPU")
    if len(gpus) != 1:
        raise RuntimeError("Expected one visible GPU")
    x, labels = load_data("student_dataset.npz")
    split = make_split(labels)
    truth = encode_labels(labels[split.val])
    clean = junk_scores_for_split(x, labels, split)["val"] <= JUNK_THRESHOLD
    assert split.fingerprint() == "ce1ae4ceb3b1"
    with np.load("runs/multiview/val-views-seeds-0-1-2.npz") as cache:
        assert list(cache["seeds"]) == [0, 1, 2]
        views = cache["sources"]
    reference = []
    for seed in (19, 20, 21):
        with np.load(f"runs/source_cnn/validation-probs-{seed}.npz") as baseline:
            reference.append(baseline["spectrum"].argmax(1))
    reference = np.stack(reference)
    results = {"split": split.fingerprint(), "n": len(truth), "n_clean": int(clean.sum()),
               "device": tf.config.experimental.get_device_details(gpus[0]).get("device_name"), "families": {}}
    for width, folder in [(16, "source_cnn_w16"), (32, "source_cnn")]:
        predictions, changes = [], []
        for seed in (19, 20, 21):
            trained = keras.models.load_model(f"runs/{folder}/seed-{seed}.keras", compile=False)
            if seed == 19:
                model = keras.models.load_model(f"exports/source_w{width}_min.keras", compile=False)
            else:
                model = build_min([trained], f"source_w{width}_seed{seed}_min")
            pred = views_proba(model, views).argmax(1)
            predictions.append(pred)
            original = views_proba(trained, views).argmax(1)
            changes.append(int((pred != original).sum()))
        results["families"][str(width)] = {**count_params(model),
            "vs_same_seed_incumbent": paired_report(np.stack(predictions), reference, truth, clean),
            "changed_vs_original": changes}
    pair = keras.models.load_model("exports/source_w16_pair_min.keras", compile=False)
    pred = views_proba(pair, views).argmax(1)
    results["fixed_pair"] = {**count_params(pair), "correct": int((pred == truth).sum()),
                             "clean_correct": int((pred[clean] == truth[clean]).sum())}
    results["export_sha256"] = {
        f: hashlib.sha256((Path("exports") / f).read_bytes()).hexdigest()
        for f in ("source_w16_min.keras", "source_w32_min.keras", "source_w16_pair_min.keras")
    }
    out = Path("results/source-deployment-validation.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
