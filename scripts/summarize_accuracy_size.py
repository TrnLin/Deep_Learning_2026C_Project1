"""Compute paired validation-accuracy differences across fixed training seeds, for the accuracy/size report.

Run after the training and evaluation commands in results/accuracy-and-model-size.html.
The bootstrap resamples images, keeping together each image's three pairs of model decisions.
"""
import json
from pathlib import Path

import numpy as np

from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split


SEEDS = (19, 20, 21)


def paired_report(predictions, reference, truth, clean):
    ok, base_ok = predictions == truth, reference == truth
    if ok.shape != (len(SEEDS), len(truth)) or base_ok.shape != ok.shape:
        raise ValueError("expected one validation prediction per image and seed")
    differences = ok.astype(int) - base_ok.astype(int)
    # A resampled image contributes the sum of the three paired differences on it.
    totals, counts = np.unique(differences.sum(axis=0), return_counts=True)
    rng = np.random.default_rng(19)
    bootstrap_counts = rng.multinomial(len(truth), counts / len(truth), 30000)
    changes = 100 * (bootstrap_counts @ totals) / differences.size
    return {
        "correct": ok.sum(axis=1).tolist(),
        "nonjunk_correct": ok[:, clean].sum(axis=1).tolist(),
        "base_correct": base_ok.sum(axis=1).tolist(),
        "difference_pp": float(100 * differences.mean()),
        "paired_fixed_seed_ci95_pp": np.percentile(changes, [2.5, 97.5]).tolist(),
        "fixed": (differences == 1).sum(axis=1).tolist(),
        "lost": (differences == -1).sum(axis=1).tolist(),
    }


def main():
    x, labels = load_data("student_dataset.npz")
    split = make_split(labels)
    truth = encode_labels(labels[split.val])
    clean = junk_scores_for_split(x, labels, split)["val"] <= JUNK_THRESHOLD
    manifest = json.loads(Path("results/hybrid_cnn_source.json").read_text())
    assert split.fingerprint() == manifest["split"]
    incumbent_dirs = [Path("runs") / manifest["member_run_ids"][str(s)] for s in SEEDS]
    historical = np.stack([np.load(path / "val_pred.npy") for path in incumbent_dirs])
    run_log = [json.loads(line) for line in Path("results/runs.jsonl").read_text().splitlines()]
    comparisons = {}
    for name in ("cnn_dual_ac", "cnn_bottleneck"):
        settings = {"width": 32, "ac_width": 16} if name == "cnn_dual_ac" else {"width": 32, "reduce": 32}
        rows = [next(r for r in reversed(run_log) if r["model"] == name and r["model_args"] == settings
                     and r["seed"] == s and r["split"] == split.fingerprint() and r["epochs_run"] == 100
                     and r["reload_ok"] and r["schedule"] == "cosine") for s in SEEDS]
        pred = np.stack([np.load(Path("runs") / r["run_id"] / "val_pred.npy") for r in rows])
        comparisons[name] = paired_report(pred, historical, truth, clean)

    base, source, mixed = [], [], []
    for seed in SEEDS:
        with np.load(f"runs/source_cnn/validation-probs-{seed}.npz") as pred:
            base.append(pred["spectrum"].argmax(1))
            source.append(pred["source"].argmax(1))
            mixed.append((pred["source"] + pred["spectrum"]).argmax(1))
    reference = np.stack(base)
    for name, pred in [
        ("source_w16", [np.load(f"runs/source_cnn_w16/val-pred-{s}.npy") for s in SEEDS]),
        ("source_w32", source), ("mixed", mixed),
        ("multi16", [np.load(f"runs/multiview/val-pred-w16-{s}.npy") for s in SEEDS]),
        ("multi32", [np.load(f"runs/multiview/val-pred-w32-{s}.npy") for s in SEEDS]),
    ]:
        comparisons[name] = paired_report(np.stack(pred), reference, truth, clean)
    out = {"split": split.fingerprint(), "n": len(truth), "n_nonjunk": int(clean.sum()), "seeds": SEEDS,
           "method": "30,000 paired image bootstrap replicates, keeping the three seeds together. Exploratory "
                     "95% percentile intervals conditional on these seeds.", "comparisons": comparisons}
    Path("results/accuracy-size-paired.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
