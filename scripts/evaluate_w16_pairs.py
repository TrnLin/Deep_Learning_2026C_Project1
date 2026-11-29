"""Two width-16 CNNs averaged vs one width-32 CNN, and the middle widths 20 and 24. Run from the project root with
PYTHONPATH=src.

    python scripts/evaluate_w16_pairs.py <gpu> PROJECT_WITH_RUNS

PROJECT_WITH_RUNS holds the width-16 and width-32 runs; the width-20 and width-24 runs (tag "ablation:width") are
read from this checkout's results/runs.jsonl and runs/.

All members are cnn_base trained the same way (cleaned training split, source-domain affine + elastic augmentation,
label smoothing 0.05, 100-epoch cosine) and differ only in width and seed. Width 16 has 44,569 parameters, so two
of them (89,138) are still ~56% of one width-32 model (158,249). Ensembles average softmax probabilities.

Compared on the validation split (the hold-out test part is never read):
  - each width-16 pair (19+20, 19+21, 20+21) and the width-16 triple, against the width-32 singles;
  - the width-32 pairs and triple for reference (what the same trick does at width 32).
Paired difference "w16 pair − w32 single" uses all 3 × 3 combinations; the 95% interval is a bootstrap over
validation images (the images are the shared source of noise, the members are fixed). CPU time is measured on a
packaged two-member Keras model against the single width-32 model, in a fresh process with no GPU.
Writes results/w16-pairs-validation.json.
"""
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from p1.config import select_gpu

select_gpu(int(sys.argv[1]))

import keras  # noqa: E402
import numpy as np  # noqa: E402

from p1.config import JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.measure import count_macs, cpu_timing  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

RUNS = Path(sys.argv[2]) / "runs"
LOCAL = Path("runs")
W16 = {19: "20261120-174639_cnn_base_0967b06d", 20: "20261120-194523_cnn_base_6648c7b6",
       21: "20261120-194523_cnn_base_fd103cd0"}
W32 = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
       21: "20261120-172956_cnn_base_3b2c2f83"}
SEEDS = (19, 20, 21)
MIDDLE = {}  # width -> {seed: run_id}
for line in Path("results/runs.jsonl").read_text().splitlines():
    row = json.loads(line)
    if "ablation:width" in row.get("tags", []) and row["model"] == "cnn_base":
        MIDDLE.setdefault(row["model_args"]["width"], {})[row["seed"]] = row["run_id"]
assert all(set(MIDDLE[w]) == set(SEEDS) for w in (20, 24)), MIDDLE
BOOT = 10_000

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1"
truth = encode_labels(letters)[split.val]
images = X[split.val]
clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD


def load(run):
    root = LOCAL if (LOCAL / run).exists() else RUNS
    return keras.models.load_model(root / run / "model.keras", compile=False)


RUN_IDS = {"w16": W16, "w20": MIDDLE[20], "w24": MIDDLE[24], "w32": W32}
WIDTHS = tuple(RUN_IDS)
models = {(w, s): load(RUN_IDS[w][s]) for w in WIDTHS for s in SEEDS}
proba = {key: predict_proba(m, images, 128) for key, m in models.items()}
params = {key: m.count_params() for key, m in models.items()}


def score(p):
    right = p.argmax(axis=1) == truth
    return right, {"correct": int(right.sum()), "acc_all": float(right.mean()),
                   "acc_nonjunk": float(right[clean].mean())}


rows, right = {}, {}
for width in WIDTHS:
    for k in ((1, 2, 3) if width in ("w16", "w32") else (1,)):
        for combo in itertools.combinations(SEEDS, k):
            name = f"{width} " + "+".join(map(str, combo))
            p = np.mean([proba[(width, s)] for s in combo], axis=0)
            right[name], rows[name] = score(p)
            rows[name]["parameters"] = sum(params[(width, s)] for s in combo)

rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(truth), size=(BOOT, len(truth)))


def paired(a_names, b_names):
    """Mean over all (a, b) combinations of acc(a) − acc(b), with an image-bootstrap 95% interval."""
    diffs = np.mean([right[a].astype(float) - right[b].astype(float) for a in a_names for b in b_names], axis=0)
    boot = diffs[boot_idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff_points": 100 * float(diffs.mean()), "ci95_points": [100 * float(lo), 100 * float(hi)],
            "combinations": len(a_names) * len(b_names)}


group = lambda width, k: [n for n in rows if n.startswith(width) and n.count("+") == k - 1]  # noqa: E731
summary = {f"{w} x{k}": {"mean_acc_all": float(np.mean([rows[n]["acc_all"] for n in group(w, k)])),
                         "mean_acc_nonjunk": float(np.mean([rows[n]["acc_nonjunk"] for n in group(w, k)])),
                         "parameters": rows[group(w, k)[0]]["parameters"]}
           for w in WIDTHS for k in (1, 2, 3) if group(w, k)}
comparisons = {
    "w16 x2 - w32 x1": paired(group("w16", 2), group("w32", 1)),
    "w16 x2 - w16 x1": paired(group("w16", 2), group("w16", 1)),
    "w16 x3 - w32 x1": paired(group("w16", 3), group("w32", 1)),
    "w32 x2 - w32 x1": paired(group("w32", 2), group("w32", 1)),
    "w16 x2 - w32 x2": paired(group("w16", 2), group("w32", 2)),
    "w20 x1 - w32 x1": paired(group("w20", 1), group("w32", 1)),
    "w24 x1 - w32 x1": paired(group("w24", 1), group("w32", 1)),
    "w20 x1 - w16 x1": paired(group("w20", 1), group("w16", 1)),
    "w20 x1 - w16 x2": paired(group("w20", 1), group("w16", 2)),
    "w24 x1 - w16 x2": paired(group("w24", 1), group("w16", 2)),
}

# Package one width-16 pair (seeds 19 + 20, fixed in advance) and the width-32 seed-19 model; time both on the CPU.
timing = {}
with tempfile.TemporaryDirectory() as tmp:
    inputs = keras.Input((32, 32), name="spectrum")
    members = []
    for s in (19, 20):
        m = load(W16[s])
        m.name = f"cnn_w16_seed_{s}"
        members.append(m(inputs, training=False))
    pair = keras.Model(inputs, keras.layers.Average()(members), name="cnn_w16_pair")
    pair_path = Path(tmp) / "w16_pair.keras"
    pair.save(pair_path)
    reloaded = keras.models.load_model(pair_path, compile=False)
    np.testing.assert_allclose(predict_proba(reloaded, images, 128),
                               np.mean([proba[("w16", 19)], proba[("w16", 20)]], axis=0), atol=1e-5)
    timing["w16 19+20 packaged"] = dict(parameters=reloaded.count_params(), macs=count_macs(reloaded),
                                        bytes=pair_path.stat().st_size, cpu=cpu_timing(pair_path))
    w32_path = RUNS / W32[19] / "model.keras"
    timing["w32 19"] = dict(parameters=params[("w32", 19)], macs=count_macs(models[("w32", 19)]),
                            bytes=w32_path.stat().st_size, cpu=cpu_timing(w32_path))
    for w in ("w16", "w20", "w24"):
        run = RUN_IDS[w][19]
        path = (LOCAL if (LOCAL / run).exists() else RUNS) / run / "model.keras"
        timing[f"{w} 19"] = dict(parameters=params[(w, 19)], macs=count_macs(models[(w, 19)]),
                                 bytes=path.stat().st_size, cpu=cpu_timing(path))

out = {"split": "ce1ae4ceb3b1", "validation": int(len(truth)), "nonjunk": int(clean.sum()),
       "members": RUN_IDS, "bootstrap": BOOT, "variants": rows, "summary": summary,
       "comparisons": comparisons, "timing": timing}
Path("results/w16-pairs-validation.json").write_text(json.dumps(out, indent=2))

print(f"{'system':<14}{'params':>9}{'correct':>9}{'all':>8}{'non-junk':>10}")
for name, r in rows.items():
    print(f"{name:<14}{r['parameters']:>9,}{r['correct']:>9}{100 * r['acc_all']:>7.2f}%{100 * r['acc_nonjunk']:>9.2f}%")
print()
for name, s in summary.items():
    print(f"{name:<8} mean all {100 * s['mean_acc_all']:.2f}%  non-junk {100 * s['mean_acc_nonjunk']:.2f}%  "
          f"params {s['parameters']:,}")
print()
for name, c in comparisons.items():
    lo, hi = c["ci95_points"]
    print(f"{name:<18} {c['diff_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({c['combinations']} combinations)")
print()
for name, t in timing.items():
    print(f"{name:<20} params {t['parameters']:,}  MACs {t['macs']:,}  file {t['bytes'] / 1024:.0f} KiB  "
          f"CPU {t['cpu']['total_ms_median']:.0f} ms / 4,500, latency {t['cpu']['latency_ms_median']:.1f} ms")
