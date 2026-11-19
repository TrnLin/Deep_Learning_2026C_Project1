"""Check that the p1.augment transforms keep spectra valid, and draw what they look like.

Run from the project root:  PYTHONPATH=src python3 scripts/augmentation_check.py [out_dir]
Uses training-split images only. Writes augmentation_grid.png to out_dir (default data_preview/).
"""
import math
import sys
from pathlib import Path

from p1.config import CLASSES, select_gpu

select_gpu(None)  # CPU: the transforms run in the tf.data pipeline, which runs on the CPU anyway

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from p1.augment import augment_batch, point_reflect, rotate  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import JUNK_PARAMS  # noqa: E402,F401  (same package state as training)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_preview")
out.mkdir(parents=True, exist_ok=True)
X, letters = load_data("student_dataset.npz")
split = make_split(letters)
X, y = X[split.train], encode_labels(letters[split.train])
rng = np.random.default_rng(19)
sample = rng.choice(len(X), 2000, replace=False)
Xs, ys = tf.constant(X[sample]), tf.constant(y[sample])


def report(name, x):
    x = x.numpy()
    flat = x.reshape(len(x), -1).argmax(axis=1)
    sym = np.abs(x - point_reflect(tf.constant(x)).numpy()).max()
    print(f"{name:<22} DC at (16,16): {np.mean(flat == 16 * 32 + 16):6.1%}   min {x.min(axis=(1, 2)).max():.3g} "
          f"(largest per-image min)   max {x.max(axis=(1, 2)).min():.4f} (smallest per-image max)   "
          f"symmetry err {sym:.2g}   mean |change| {np.abs(x - Xs.numpy()).mean():.4f}")


def sharpness(x):
    """Mean absolute 4-neighbour Laplacian over the inner 5-px disc, where the fine rings are."""
    x = np.asarray(x)
    lap = 4 * x[:, 1:-1, 1:-1] - x[:, :-2, 1:-1] - x[:, 2:, 1:-1] - x[:, 1:-1, :-2] - x[:, 1:-1, 2:]
    r = np.hypot(*np.mgrid[1:31, 1:31] - 16)
    return np.abs(lap[:, r <= 5]).mean()


def radial_profile(x):
    r = np.rint(np.hypot(*np.mgrid[0:32, 0:32] - 16)).astype(int)
    return np.stack([np.asarray(x)[:, r == k].mean(axis=1) for k in range(9)], axis=1)


# 1. The rotation pivots on the DC term and wraps periodically: a 90° turn must equal the exact pixel permutation
#    out[r, c] = x[(32 - c) % 32, r] (a turn about (16, 16) on the periodic grid).
x90 = rotate(Xs, tf.fill([len(sample)], math.pi / 2)).numpy()
r, c = np.mgrid[0:32, 0:32]
print(f"90° rotation vs exact centred permutation: max error {np.abs(x90 - Xs.numpy()[:, (32 - c) % 32, r]).max():.2g}")
print(f"0° rotation: max error {np.abs(rotate(Xs, tf.zeros([len(sample)])).numpy() - Xs.numpy()).max():.2g}\n")

# 2. Every transform keeps the DC term at (16, 16), the [0, 1] min-max scaling (except mixup) and the symmetry.
report("original", Xs)
settings = {"rotate ±10°": {"rotate": 10}, "rotate ±15°": {"rotate": 15}, "gamma ±15%": {"gamma": 0.15},
            "noise σ 0.02": {"noise": 0.02}, "mixup α 0.2": {"mixup": 0.2}}
results = {}
for name, aug in settings.items():
    xa, ya = augment_batch(Xs, ys, tf.constant([19, 1], tf.int64), aug, len(CLASSES))
    results[name] = xa
    report(name, xa)
lam = ya.numpy().max(axis=1)
print(f"mixup: share of images whose label weight is > 0.9 on one class: {np.mean(lam > 0.9):.0%}, "
      f"mean top weight {lam.mean():.2f}\n")

# 3. Interpolation blur: fine detail near the centre and the class radial signatures (EDA §5.1).
base_sharp, base_prof = sharpness(Xs), radial_profile(Xs)
yy = ys.numpy()
class_gap = np.mean([np.abs(base_prof[yy == a].mean(0) - base_prof[yy == b].mean(0))[1:6].mean()
                     for a in range(9) for b in range(a + 1, 9)])
for deg in (5, 10, 15):
    xa = rotate(Xs, tf.fill([len(sample)], math.radians(deg))).numpy()
    prof = radial_profile(xa)
    shift = np.mean([np.abs(prof[yy == c].mean(0) - base_prof[yy == c].mean(0))[1:6].mean() for c in range(9)])
    print(f"rotate {deg:>2}°: centre sharpness ×{sharpness(xa) / base_sharp:.2f}; class radial profile (r 1-5) "
          f"moves {shift:.4f} vs {class_gap:.4f} mean gap between classes")

# 4. Picture: two images per class, original and each transform (one fixed seed).
cols = ["original"] + list(settings)
picks = [np.flatnonzero(yy == c)[:2] for c in range(9)]
fig, axes = plt.subplots(18, len(cols), figsize=(len(cols) * 1.1, 18 * 1.1))
for row, idx in enumerate(i for pair in picks for i in pair):
    for col, name in enumerate(cols):
        img = Xs.numpy()[idx] if name == "original" else results[name].numpy()[idx]
        ax = axes[row, col]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        if row == 0:
            ax.set_title(name, fontsize=7)
        if col == 0:
            ax.set_ylabel(CLASSES[yy[idx]], rotation=0, labelpad=8, fontsize=9)
fig.suptitle("Training augmentations (mixup blends with another image of the batch)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(out / "augmentation_grid.png", dpi=110)
print(f"\nwrote {out / 'augmentation_grid.png'}")
