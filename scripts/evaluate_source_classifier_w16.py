"""Width-16 source classifier on its own: validation scores per seed, seed-19 export and raw-spectrum path check.

Run from the project root with PYTHONPATH=src after the three width-16 trainings:

    python3 scripts/evaluate_source_classifier.py train <gpu> <seed> 16   # seeds 19, 20, 21 -> runs/source_cnn_w16/
    python3 scripts/evaluate_source_classifier_w16.py <gpu>

Same model, data, junk cleaning, augmentation and 100-epoch protocol as scripts/evaluate_source_classifier.py,
with the shared trunk at width 16 instead of 32. Single model only: no ensemble with the spectrum CNN, no timing.
Validation part of split ce1ae4ceb3b1 only; the test part is never read.
Writes exports/source_cnn_w16_seed19.keras (inference only) and results/source-classifier-w16-validation.json.
"""
import hashlib
import json
import sys
from pathlib import Path

from p1.config import select_gpu

select_gpu(int(sys.argv[1]))

import keras  # noqa: E402
import numpy as np  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part  # noqa: E402
from p1.predict import predict_proba  # noqa: E402
from p1.source_predict import make_spectrum_predict_fn  # noqa: E402

SEEDS = (19, 20, 21)
RUNS = Path("runs/source_cnn_w16")
EXPORT = Path("exports/source_cnn_w16_seed19.keras")
RESULT = Path("results/source-classifier-w16-validation.json")

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
truth = encode_labels(letters)[split.val]
clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD
found = sources_for_part(X, split, "val")
trusted = found["error"] <= MAX_ROUND_TRIP


def count(weights):
    return int(sum(np.prod(w.shape) for w in weights))


def score(pred):
    ok = pred == truth
    return {"correct": int(ok.sum()), "acc_all": float(ok.mean()), "acc_nonjunk": float(ok[clean].mean()),
            "acc_junk": float(ok[~clean].mean()), "acc_trusted": float(ok[trusted].mean())}


results, probs = {"per_seed": {}}, {}
for s in SEEDS:
    history = json.loads((RUNS / f"seed-{s}-history.json").read_text())
    epochs = len(history["history"]["accuracy"])
    assert epochs == 100 and history.get("width") == 16, (s, epochs, history.get("width"))
    model = keras.models.load_model(RUNS / f"seed-{s}.keras", compile=False)
    probs[s] = predict_proba(model, found["sources"])
    np.save(RUNS / f"val-pred-{s}.npy", probs[s].argmax(1))
    results["per_seed"][s] = {**score(probs[s].argmax(1)), "epochs": epochs,
                              "train_seconds": history["train_seconds"], "n_train": history["n_train"],
                              "final_train_acc": history["history"]["accuracy"][-1],
                              "final_val_acc_curve": history["history"]["val_accuracy"][-1]}
    r = results["per_seed"][s]
    print(f"seed {s}: {r['acc_all']:.2%} (non-junk {r['acc_nonjunk']:.2%}, junk {r['acc_junk']:.2%})", flush=True)

summary = {}
for key in ("acc_all", "acc_nonjunk", "acc_junk", "acc_trusted"):
    v = np.array([results["per_seed"][s][key] for s in SEEDS])
    summary[f"{key}_mean"], summary[f"{key}_sd"] = float(v.mean()), float(v.std(ddof=1))
results["summary_over_seeds"] = summary
results["context_three_seed_average"] = score(np.mean(list(probs.values()), axis=0).argmax(1))
print(f"mean over seeds {summary['acc_all_mean']:.2%} ± {summary['acc_all_sd']:.2%}; "
      f"3-seed average (context) {results['context_three_seed_average']['acc_all']:.2%}", flush=True)

# ---- seed-19 export: load without compiling and save again, which drops the optimizer state ----------------
trained = keras.models.load_model(RUNS / "seed-19.keras", compile=False)
EXPORT.parent.mkdir(exist_ok=True)
trained.save(EXPORT)
exported = keras.models.load_model(EXPORT, compile=False)
p_export = predict_proba(exported, found["sources"])
cached_letters = np.asarray(CLASSES)[probs[19].argmax(1)]
path_letters = make_spectrum_predict_fn(exported)(X[split.val])  # raw spectra -> fresh retrieval -> letters
results["export"] = {
    "file": str(EXPORT), "sha256": hashlib.sha256(EXPORT.read_bytes()).hexdigest(),
    "size_kb": round(EXPORT.stat().st_size / 1e3, 1),
    "optimizer_in_file": getattr(exported, "optimizer", None) is not None,
    "params_trainable": count(exported.trainable_weights),
    "params_non_trainable": count(exported.non_trainable_weights),
    "params_total": int(exported.count_params()),
    "params_trunk_trainable": count(exported.get_layer("shared_trunk").trainable_weights),
    "note": "non-trainable = BatchNorm moving statistics + the two frozen 32x32 180-degree permutation matrices",
    "max_abs_prob_diff_export_vs_run": float(np.abs(p_export - probs[19]).max()),
    "raw_spectrum_path": {
        "fn": "p1.source_predict.make_spectrum_predict_fn(exported)",
        "acc_all": float((path_letters == np.asarray(CLASSES)[truth]).mean()),
        "label_disagreements_vs_cached_sources": int((path_letters != cached_letters).sum()),
        "dtype": str(path_letters.dtype), "shape": list(path_letters.shape),
    },
}
print(json.dumps(results["export"], indent=1), flush=True)
results.update({
    "model": "source_cnn width 16 (p1.models.cnn._stages, shared trunk on the source and its 180-degree turn)",
    "protocol": "100-epoch cosine, AdamW 1e-3, wd 1e-4, label smoothing 0.05, batch 128, final weights, "
                "junk-cleaned train split, source redraw augmentation; no early stopping; test part never read",
    "split": split.fingerprint(), "n_val": int(len(truth)), "n_val_nonjunk": int(clean.sum()),
    "n_val_untrusted_sources": int((~trusted).sum()),
})
RESULT.write_text(json.dumps(results, indent=2, default=str) + "\n")
print(f"wrote {RESULT}")
