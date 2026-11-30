"""Summarize paired Reader comparisons, keeping images paired across fitted seeds."""
import json
from pathlib import Path

import numpy as np

root = Path("runs/b2_finetune_options")
seeds = [19, 20, 21]
arms = ("baseline", "control", "output", "gates_output", "branch", "half", "measured",
        "measured_image_only", "measured_error_only")
data = [np.load(root / str(seed) / "evaluation.npz") for seed in seeds]
for d in data[1:]:
    for field in ("y_val", "rows", "clean", "y_stress"):
        assert np.array_equal(d[field], data[0][field])
y = data[0]["y_val"]
clean = data[0]["clean"]
summary = {"seeds": seeds, "validation_n": len(y), "nonjunk_n": int(clean.sum()),
           "stress_n": len(data[0]["rows"]), "arms": {}}
for arm in arms:
    metrics = {}
    for condition in ("val", "noise02", "noise05", "geometry"):
        labels = y if condition == "val" else data[0]["y_stress"]
        predicted = np.array([d[f"{arm}_{condition}"].argmax(1) for d in data])
        correct = predicted == labels
        base = np.array([d[f"baseline_{condition}"].argmax(1) == labels for d in data])
        delta = correct.astype(float) - base
        by_image = delta.mean(0)
        rng = np.random.default_rng(19)
        dist = np.concatenate([by_image[rng.integers(len(labels), size=(128, len(labels)))].mean(1)
                               for _ in range(40)])
        metrics[condition] = {"correct": correct.sum(1).tolist(), "accuracy_pct": 100 * correct.mean(),
                              "delta_pp": 100 * by_image.mean(),
                              "interval_pp": (100 * np.quantile(dist, [0.025, 0.975])).tolist(),
                              "gains": ((~base) & correct).sum(1).tolist(),
                              "losses": (base & ~correct).sum(1).tolist()}
        if condition == "val":
            metrics["nonjunk_correct"] = correct[:, clean].sum(1).tolist()
            metrics["nonjunk_accuracy_pct"] = 100 * correct[:, clean].mean()
            metrics["nonjunk_fk_errors"] = (clean & (((predicted == 5) & (y == 8)) |
                                                     ((predicted == 8) & (y == 5)))).sum(1).tolist()
    summary["arms"][arm] = metrics
summary["spectral_contribution_correct_when_spatial_wrong_nonjunk"] = [
    int((clean & (d["spatial_pred"] != y) & (d["spectral_pred"] == y)).sum()) for d in data]
summary["interval_method"] = "Pointwise paired image bootstrap, 5120 resamples, fixed three seeds."
for d in data:
    d.close()
Path("results/b2-finetune-options.json").write_text(json.dumps(summary, indent=2) + "\n")
for arm, m in summary["arms"].items():
    print(arm, m["val"]["correct"], *(round(m[c]["accuracy_pct"], 3) for c in ("val","noise02","noise05","geometry")),
          m["nonjunk_correct"], m["nonjunk_fk_errors"])
