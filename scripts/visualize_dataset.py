"""Render student_dataset.npz as viewable PNGs.

Outputs (in data_preview/):
  class_counts.png       - bar chart of label counts
  samples_<label>.png    - 10x10 grid of random images per class
  overview.png           - 9 classes x 16 random images, one row per class
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src = Path(sys.argv[1] if len(sys.argv) > 1 else "student_dataset.npz")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "data_preview")
out.mkdir(exist_ok=True)

d = np.load(src, allow_pickle=False)
X, y = d["images"], d["labels"]
print(f"images {X.shape} {X.dtype} range [{X.min():.3f}, {X.max():.3f}]")
print(f"labels {y.shape} {y.dtype}")
classes, counts = np.unique(y, return_counts=True)
for c, n in zip(classes, counts):
    print(f"  {c}: {n}")

rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(6, 3))
ax.bar([str(c) for c in classes], counts, color="#4C72B0")
ax.set_title("Images per class")
for i, n in enumerate(counts):
    ax.text(i, n, str(n), ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(out / "class_counts.png", dpi=120)
plt.close(fig)

ncol = 16
fig, axes = plt.subplots(len(classes), ncol, figsize=(ncol * 0.8, len(classes) * 0.85))
for r, c in enumerate(classes):
    idx = rng.choice(np.flatnonzero(y == c), ncol, replace=False)
    for k, i in enumerate(idx):
        a = axes[r, k]
        a.imshow(X[i], cmap="gray", vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([])
        if k == 0:
            a.set_ylabel(str(c), rotation=0, fontsize=14, labelpad=12, va="center")
fig.suptitle("16 random samples per class", y=0.995)
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=110)
plt.close(fig)

for c in classes:
    idx = rng.choice(np.flatnonzero(y == c), 100, replace=False)
    fig, axes = plt.subplots(10, 10, figsize=(8, 8))
    for a, i in zip(axes.flat, idx):
        a.imshow(X[i], cmap="gray", vmin=0, vmax=1)
        a.set_title(str(i), fontsize=6, pad=1)
        a.axis("off")
    fig.suptitle(f"class '{c}' — 100 random samples (title = dataset index)")
    fig.tight_layout()
    fig.savefig(out / f"samples_{c}.png", dpi=100)
    plt.close(fig)

print(f"wrote PNGs to {out.resolve()}")
