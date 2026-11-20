"""Check the source-domain ("src_*") augmentation of p1.augment, and draw what it does.

Run from the project root:  PYTHONPATH=src python3 scripts/source_augmentation_check.py [gpu|cpu] [out_dir]
Uses training-split images only (labels only to title the picture). Needs the cached reconstructions
(p1.phase.sources_for_training builds them on first use; that step wants a GPU, the checks run fine on the CPU).
Writes source_augmentation_grid.png to out_dir (default data_preview/).

Checks:
1. the reconstructions reproduce the given spectra (round-trip error);
2. redrawn digits give spectra that are valid (DC term the maximum at (16, 16), [0, 1], point symmetry) and as
   sharp as real ones (mean brightness by radius, against the same training images);
3. how far a variant moves from its original, against the distance between two images of one class.
"""
import sys
from pathlib import Path

from p1.config import JUNK_THRESHOLD, select_gpu

device = sys.argv[1] if len(sys.argv) > 1 else "0"
select_gpu(None if device == "cpu" else int(device))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from p1.augment import check_augment, point_reflect, redraw, rotate, settle  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_training, spectrum  # noqa: E402

out = Path(sys.argv[2] if len(sys.argv) > 2 else "data_preview")
out.mkdir(parents=True, exist_ok=True)
X, letters = load_data("student_dataset.npz")
split = make_split(letters)
found = sources_for_training(X, split, verbose=True)
clean = junk_scores_for_split(X, letters, split)["train"] <= JUNK_THRESHOLD
error = found["error"]
print(f"1. round-trip RMS error over {len(error):,} training images: median {np.median(error):.4f}, 99th percentile "
      f"{np.percentile(error, 99):.4f}, largest {error.max():.4f}; within {MAX_ROUND_TRIP}: {np.mean(error <= MAX_ROUND_TRIP):.2%}\n")

rows = np.flatnonzero(clean & (error <= MAX_ROUND_TRIP))[:2048]
x0, digits, names = X[split.train[rows]], tf.constant(found["sources"][rows]), letters[split.train[rows]]
radius = np.hypot(*np.mgrid[0:32, 0:32] - 16)
BANDS = [(0.5, 3), (3, 6), (6, 9), (9, 12), (12, 16), (16, 23)]


def brightness(x):
    return np.array([np.asarray(x)[:, (radius >= lo) & (radius < hi)].mean() for lo, hi in BANDS])


def report(name, x):
    x = np.asarray(x)
    dc = np.mean(x.reshape(len(x), -1).argmax(axis=1) == 16 * 32 + 16)
    sym = np.abs(x - point_reflect(tf.constant(x)).numpy()).max()
    change = np.median(np.sqrt(((x - x0) ** 2).mean(axis=(1, 2))))
    print(f"{name:<26} brightness by radius ×{np.array2string(brightness(x) / brightness(x0), precision=3, floatmode='fixed')}"
          f"   DC at (16,16) {dc:.1%}   range [{x.min():.3g}, {x.max():.4f}]   symmetry err {sym:.1e}   "
          f"RMS change {change:.3f}")


AFFINE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08}
settings = {
    "unchanged digit": {"src_rotate": 1e-6},
    "src rotate ±10°": {"src_rotate": 10},
    "src affine": AFFINE,
    "src affine + elastic 1": dict(AFFINE, src_elastic=1.0),
    "src affine + elastic 2": dict(AFFINE, src_elastic=2.0),
}
seeds = tf.random.experimental.stateless_split([19, 1], num=7)
print(f"2. radial bands {BANDS}, {len(rows):,} non-junk training images")
results = {}
for name, aug in settings.items():
    check_augment(aug)
    results[name] = spectrum(redraw(digits, seeds, aug)).numpy()
    report(name, results[name])
angles = tf.random.stateless_uniform([len(rows)], [19, 2], -np.radians(10), np.radians(10))
report("spectrum rotate ±10°", settle(rotate(tf.constant(x0), angles)).numpy())
other = np.random.default_rng(19).permutation(len(rows))
same = names == names[other]
print(f"\n3. for scale: two different images of one class differ by RMS "
      f"{np.median(np.sqrt(((x0 - x0[other]) ** 2).mean(axis=(1, 2)))[same]):.3f}")

# Picture: one training image per class, its recovered digit, and three redrawn variants with their spectra.
full = dict(AFFINE, src_elastic=1.0)
picks = [int(np.flatnonzero(names == c)[0]) for c in sorted(set(names))]
chosen = tf.gather(digits, picks)
variants = [redraw(chosen, tf.random.experimental.stateless_split([k, 19], num=7), full) for k in range(3)]
fig, axes = plt.subplots(len(picks), 8, figsize=(8 * 1.15, len(picks) * 1.15))
titles = ["given spectrum", "recovered digit"] + ["variant", "its spectrum"] * 3
for r, i in enumerate(picks):
    images = [(x0[i], "gray"), (chosen[r], "gray_r")]
    for v in variants:
        images += [(v[r], "gray_r"), (spectrum(v)[r], "gray")]
    for c, (img, cmap) in enumerate(images):
        ax = axes[r, c]
        ax.imshow(img, cmap=cmap, vmin=0)
        ax.set_xticks([]), ax.set_yticks([])
        if r == 0:
            ax.set_title(titles[c], fontsize=7)
    axes[r, 0].set_ylabel(names[i], rotation=0, labelpad=8, fontsize=9)
fig.suptitle("Source-domain augmentation: rebuild the digit, transform and redraw it, take its spectrum again", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(out / "source_augmentation_grid.png", dpi=110)
print(f"\nwrote {out / 'source_augmentation_grid.png'}")
