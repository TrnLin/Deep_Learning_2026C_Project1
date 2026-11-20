"""What if the hidden test digits differ from ours? Accuracy of trained models on shifted validation digits.

Run from the project root:
    PYTHONPATH=src python3 scripts/evaluate_shift_robustness.py [extra_runs_dir ...]
Run folders are looked up in runs/ and then in each extra_runs_dir (e.g. the main checkout's runs/).
Writes results/shift-robustness-validation.json. CPU only; the models are only read.

The validation digits are rebuilt by phase retrieval (p1.phase, no labels), changed in a controlled way, and pushed
through the forward model again. Three training regimes are scored on the same shifted images, three seeds each:
no augmentation, spectrum rotation ±10°, and source-domain affine + elastic. Shifts:
* "geometry s": the training transform of the source regime with every range multiplied by s (turn ±12s°, slant
  ±0.2s, size and aspect ±8s%, elastic up to s px). s = 1 is what the source regime was trained on;
* "stroke": thicker or thinner strokes (ink threshold moved by up to ±t), which no regime was trained on;
* "noise": Gaussian noise added to the digit image, which no regime was trained on;
* "ink": every digit brighter or fainter by a factor, which no regime was trained on.
Only non-junk validation images with a trusted reconstruction are used; "given spectra" scores the same images
as stored in the dataset, "redrawn, unchanged" the same digits redrawn without any transform.
"""
import json
import sys
from pathlib import Path

from p1.config import JUNK_THRESHOLD, SEED, select_gpu

select_gpu(None)

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from p1.augment import redraw  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

REGIMES = {
    "none": {19: "20261118-102329_cnn_base_1a1719fc", 20: "20261118-103119_cnn_base_27329ef1",
             21: "20261118-103911_cnn_base_30a29d1c"},
    "rotation": {19: "20261119-075715_cnn_base_24742d0d", 20: "20261119-100421_cnn_base_94c91c2b",
                 21: "20261119-100421_cnn_base_1d863d35"},
    "source": {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
               21: "20261120-172956_cnn_base_3b2c2f83"},
}
BASE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
SAME = {"src_rotate": 1e-6}  # redraw without a transform

roots = [Path("runs")] + [Path(p) for p in sys.argv[1:]]


def load(run):
    for root in roots:
        if (root / run / "model.keras").exists():
            return keras.models.load_model(root / run / "model.keras", compile=False)
    raise FileNotFoundError(f"{run}/model.keras not found in {[str(r) for r in roots]}")


X, letters = load_data("student_dataset.npz")
split = make_split(letters)
found = sources_for_part(X, split, "val")
use = (junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD) & (found["error"] <= MAX_ROUND_TRIP)
given, digits, y = X[split.val][use], found["sources"][use], encode_labels(letters[split.val][use])


def shifted(augment, index, change=None):
    """Spectra of the validation digits after `augment` (fixed seeds) and an optional change of the digit."""
    out = []
    for start in range(0, len(digits), 512):
        seeds = tf.random.experimental.stateless_split([SEED, 1000 * index + start // 512], num=7)
        g = redraw(tf.constant(digits[start:start + 512]), seeds, augment)
        if change is not None:
            g = change(g, seeds[0])
        out.append(spectrum(g).numpy())
    return np.concatenate(out)


def noisy(sigma):
    return lambda g, seed: tf.maximum(g + tf.random.stateless_normal(tf.shape(g), seed, stddev=sigma), 0.0)


conditions = [("given spectra", None, "reference", 0.0)]
conditions += [(f"geometry ×{s:g}" if s else "redrawn, unchanged",
                {k: v * s for k, v in BASE.items()} if s else SAME, "geometry", s) for s in (0, 0.5, 1, 1.5, 2, 3)]
conditions += [(f"stroke ±{t:g}", dict(SAME, src_stroke=t), "stroke", t) for t in (0.1, 0.2)]
conditions += [(f"noise σ {s:g}", (SAME, noisy(s)), "noise", s) for s in (0.02, 0.05)]
conditions += [(f"ink ×{c:g}", (SAME, lambda g, seed, c=c: g * c), "ink", c) for c in (0.5, 2.0)]

models = {name: {seed: load(run) for seed, run in runs.items()} for name, runs in REGIMES.items()}
result = {"n_images": int(use.sum()), "base_transform": BASE, "regimes": REGIMES, "conditions": []}
for index, (name, spec, family, level) in enumerate(conditions):
    if spec is None:
        x = given
    elif isinstance(spec, tuple):
        x = shifted(spec[0], index, spec[1])
    else:
        x = shifted(spec, index)
    row = {"name": name, "family": family, "level": level,
           "rms_change": float(np.median(np.sqrt(((x - given) ** 2).mean(axis=(1, 2))))), "accuracy": {}}
    for regime, members in models.items():
        acc = {seed: float((predict_proba(m, x).argmax(axis=1) == y).mean()) for seed, m in members.items()}
        row["accuracy"][regime] = {"per_seed": acc, "mean": float(np.mean(list(acc.values())))}
    result["conditions"].append(row)
    print(f"{name:<20} change {row['rms_change']:.3f}   " + "   ".join(
        f"{regime} {row['accuracy'][regime]['mean']:.2%}" for regime in models), flush=True)

with open("results/shift-robustness-validation.json", "w") as f:
    json.dump(result, f, indent=1)
print("wrote results/shift-robustness-validation.json")
