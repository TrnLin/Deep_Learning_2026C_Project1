"""Shift Robustness Evaluation (exact protocol of scripts/evaluate_shift_robustness.py).

Evaluates any saved research `.keras` models (Track A built-in OR Track B NeuroPhysicsHIONet)
alongside the frozen baseline `exports/s4043097_project1_model.keras` on the exact same 4,029
non-junk validation digits under 13 controlled shifts:
  - given spectra, redrawn unchanged
  - geometry x0.5, x1, x1.5, x2, x3
  - stroke +-0.1, +-0.2
  - pixel noise sigma 0.02, 0.05
  - ink brightness x0.5, x2.0

Runs on GPU for speed (identical float32 outputs) and saves results/research_shift_robustness.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _i, _a in enumerate(sys.argv):
    if _a == "--gpu" and _i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_i + 1]
        break
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neuro_physics_hio  # noqa: F401,E402 (registers StaticMultiStartHIOLayer)

from p1.augment import redraw  # noqa: E402
from p1.config import JUNK_THRESHOLD, SEED  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

BASE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
SAME = {"src_rotate": 1e-6}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--models", nargs="+", required=True, help="Pairs of label=path/to/model.keras")
    parser.add_argument("--out", type=str, default="results/research_shift_robustness.json")
    args = parser.parse_args()

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    found = sources_for_part(X, split, "val")
    use = (junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD) & (found["error"] <= MAX_ROUND_TRIP)
    given, digits, y = X[split.val][use], found["sources"][use], encode_labels(letters[split.val][use])

    def shifted(augment, index, change=None):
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
    conditions += [
        (f"geometry x{s:g}" if s else "redrawn, unchanged",
         {k: v * s for k, v in BASE.items()} if s else SAME, "geometry", s)
        for s in (0, 0.5, 1, 1.5, 2, 3)
    ]
    conditions += [(f"stroke +-{t:g}", dict(SAME, src_stroke=t), "stroke", t) for t in (0.1, 0.2)]
    conditions += [(f"noise sigma {s:g}", (SAME, noisy(s)), "noise", s) for s in (0.02, 0.05)]
    conditions += [(f"ink x{c:g}", (SAME, lambda g, seed, c=c: g * c), "ink", c) for c in (0.5, 2.0)]

    loaded = {}
    for spec in args.models:
        label, path = spec.split("=", 1)
        loaded[label] = keras.models.load_model(path, compile=False)

    result = {"n_images": int(use.sum()), "models": {k: v.split("=", 1)[1] for k, v in zip(loaded.keys(), args.models)}, "conditions": []}
    hdr = f"{'Condition':<20} {'RMS':>5} | " + " | ".join(f"{k:>14s}" for k in loaded)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for index, (name, spec, family, level) in enumerate(conditions):
        if spec is None:
            x = given
        elif isinstance(spec, tuple):
            x = shifted(spec[0], index, spec[1])
        else:
            x = shifted(spec, index)
        rms = float(np.median(np.sqrt(((x - given) ** 2).mean(axis=(1, 2)))))
        accs = {}
        for label, m in loaded.items():
            accs[label] = float((predict_proba(m, x, batch_size=512).argmax(axis=1) == y).mean())
        result["conditions"].append({"name": name, "family": family, "level": level, "rms_change": rms, "accuracy": accs})
        vals = " | ".join(f"{accs[k]*100:13.2f}%" for k in loaded)
        print(f"{name:<20} {rms:5.3f} | {vals}", flush=True)

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
