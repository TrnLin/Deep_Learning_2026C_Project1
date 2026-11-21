"""New-writer check: score trained models on spectra of digits written by hand by the author (test only).

Run from the project root:
    PYTHONPATH=src:scripts python3 scripts/evaluate_handwritten.py PICTURE DIGITS [extra_runs_dir ...]
e.g. DIGITS = 234567890 (the digits in the picture, left to right; 1 is the junk class and is not allowed).
Writes private_test/handwritten.npz (images, labels, digit, stroke, variant), private_test/handwritten.json and
private_test/handwritten_preview.png. CPU only; the models are only read, and nothing is trained or tuned here.

Each written digit is drawn as a dataset source (scripts/handwritten_digits.py) at three stroke widths, 1.5 / 2 /
2.5 px at the 20 px scale (2 px matches the ink of the real sources best). Per width there is the digit as drawn,
plus VARIANTS redraws with the source regime's own training transform (p1.augment.redraw, turn ±12°, slant ±0.2,
size and aspect ±8%, elastic up to 1 px). Every image goes through the dataset's forward model (p1.phase.spectrum).
The redraws are not new writing: they show whether a call is stable, not how a new digit would fare.
"""
import json
import sys
from pathlib import Path

from p1.config import CLASSES, select_gpu

select_gpu(None)

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from handwritten_digits import load_picture, render, split_digits  # noqa: E402
from p1.augment import redraw  # noqa: E402
from p1.phase import spectrum  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

REGIMES = {  # the same runs as scripts/evaluate_shift_robustness.py
    "none": {19: "20261118-102329_cnn_base_1a1719fc", 20: "20261118-103119_cnn_base_27329ef1",
             21: "20261118-103911_cnn_base_30a29d1c"},
    "rotation": {19: "20261119-075715_cnn_base_24742d0d", 20: "20261119-100421_cnn_base_94c91c2b",
                 21: "20261119-100421_cnn_base_1d863d35"},
    "source": {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
               21: "20261120-172956_cnn_base_3b2c2f83"},
}
BASE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
STROKES, VARIANTS, SEED = (1.5, 2.0, 2.5), 20, 7
LETTER = {0: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g", 8: "h", 9: "k"}
OUT = Path("private_test")


def load(run, roots):
    for root in roots:
        if (root / run / "model.keras").exists():
            return keras.models.load_model(root / run / "model.keras", compile=False)
    raise FileNotFoundError(f"{run}/model.keras not found in {[str(r) for r in roots]}")


def build(picture, digits):
    crops = split_digits(load_picture(picture))
    if len(crops) != len(digits):
        raise SystemExit(f"found {len(crops)} digits in the picture, but {len(digits)} were named")
    rows = []  # (source, digit, stroke, variant); variant 0 = as drawn
    for d, crop in zip(digits, crops):
        for w in STROKES:
            rows.append((render(crop, w), d, w, 0))
    sources = np.stack([r[0] for r in rows])
    images = [spectrum(sources).numpy()]
    meta = [(d, w, 0) for _, d, w, _ in rows]
    for v in range(1, VARIANTS + 1):
        seeds = tf.random.experimental.stateless_split(tf.constant([SEED, v], tf.int64), num=7)
        images.append(spectrum(redraw(tf.constant(sources), seeds, BASE)).numpy())
        meta += [(d, w, v) for _, d, w, _ in rows]
    digit, stroke, variant = (np.array(c) for c in zip(*meta))
    return np.concatenate(images).astype(np.float32), digit, stroke, variant, sources


def main():
    picture, digits = sys.argv[1], [int(c) for c in sys.argv[2]]
    if 1 in digits:
        raise SystemExit("1 is the junk class; leave it out")
    roots = [Path("runs")] + [Path(p) for p in sys.argv[3:]]
    X, digit, stroke, variant, sources = build(picture, digits)
    labels = np.array([LETTER[d] for d in digit])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "handwritten.npz", images=X, labels=labels, digit=digit, stroke=stroke,
                        variant=variant)

    drawn, main_width = variant == 0, stroke == 2.0
    report = {"picture": str(picture), "digits": "".join(map(str, digits)), "strokes": STROKES,
              "variants": VARIANTS, "transform": BASE, "n_images": int(len(X)), "regimes": {}}
    for regime, runs in REGIMES.items():
        probs = {seed: predict_proba(load(run, roots), X) for seed, run in runs.items()}
        probs["mean"] = np.mean(list(probs.values()), axis=0)  # the three seeds averaged (an ensemble)
        out = {}
        for name, p in probs.items():
            pred = np.asarray(CLASSES)[p.argmax(1)]
            hit = pred == labels
            out[str(name)] = {
                "as_drawn_2px": float(hit[drawn & main_width].mean()),
                "as_drawn_all_widths": float(hit[drawn].mean()),
                "variants": float(hit[~drawn].mean()),
                "per_digit_variants": {str(d): float(hit[~drawn & (digit == d)].mean()) for d in digits},
                "as_drawn_2px_calls": {str(d): str(pred[drawn & main_width & (digit == d)][0]) for d in digits},
            }
        report["regimes"][regime] = out
        print(f"{regime:9s}", "  ".join(f"{k}: drawn {v['as_drawn_2px']:.0%} / variants {v['variants']:.1%}"
                                         for k, v in out.items()))
    (OUT / "handwritten.json").write_text(json.dumps(report, indent=1))
    preview(sources, X, digit, stroke, variant, digits, report)


def preview(sources, X, digit, stroke, variant, digits, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    calls = report["regimes"]["source"]["mean"]
    per = report["regimes"]["source"]["mean"]["per_digit_variants"]
    fig, ax = plt.subplots(4, len(digits), figsize=(1.45 * len(digits), 6.2))
    for j, d in enumerate(digits):
        base = np.flatnonzero((digit == d) & (stroke == 2.0))
        src_row = np.flatnonzero((digit == d) & (stroke == 2.0) & (variant == 0))[0] % len(sources)
        panels = [(sources[src_row], "your digit"), (X[base[0]], "its spectrum"),
                  (X[base[1]], "variant 1"), (X[base[2]], "variant 2")]
        for r, (img, title) in enumerate(panels):
            ax[r, j].imshow(img, cmap="gray", vmin=0, vmax=max(1.0, float(img.max())))
            ax[r, j].set_xticks([]), ax[r, j].set_yticks([])
            if j == 0:
                ax[r, j].set_ylabel(title)
        ok = calls["as_drawn_2px_calls"][str(d)] == LETTER[d]
        ax[0, j].set_title(f"{d} = {LETTER[d]}\ncall {calls['as_drawn_2px_calls'][str(d)]} {'✓' if ok else '✗'}"
                           f", var {per[str(d)]:.0%}", fontsize=9, color="black" if ok else "crimson")
    fig.suptitle("Source-augmented CNN (3 seeds averaged) on the author's hand-written digits", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / "handwritten_preview.png", dpi=110)


if __name__ == "__main__":
    main()
