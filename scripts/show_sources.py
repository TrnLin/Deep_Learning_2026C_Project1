"""Draw the source images that phase retrieval recovers from the training spectra, class by class.

Run from the project root with PYTHONPATH=src:  python3 scripts/show_sources.py
Reads the cached reconstructions (p1.phase.sources_for_training builds them on first use, about 5 minutes on
one RTX A6000) and writes data_preview/sources_by_class.png. Labels are used only to group the picture.

A source is recovered up to a shift and a 180° turn, the two changes that leave a Fourier magnitude untouched,
so some digits appear upside down.
"""
import numpy as np

from p1.config import CLASSES, JUNK_THRESHOLD, SEED, find_root
from p1.data import load_data, make_split
from p1.junk import junk_scores_for_split
from p1.phase import MAX_ROUND_TRIP, sources_for_training

PER_ROW = 10


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = find_root()
    X, letters = load_data(root / "student_dataset.npz")
    split = make_split(letters)
    junk = junk_scores_for_split(X, letters, split)["train"]
    found = sources_for_training(X, split, verbose=True)
    error = found["error"]
    print(f"round-trip RMS error: median {np.median(error):.4f}, 99th percentile {np.percentile(error, 99):.4f}; "
          f"{np.mean(error <= MAX_ROUND_TRIP):.2%} of {len(error):,} training images within {MAX_ROUND_TRIP}")

    rng = np.random.default_rng(SEED)
    y = letters[split.train]
    groups = [(c, np.flatnonzero((y == c) & (junk < 0.05))) for c in CLASSES]
    groups.append(("junk", np.flatnonzero(junk > 0.95)))
    fig, axes = plt.subplots(len(groups), 2 * PER_ROW, figsize=(2 * PER_ROW * 0.95, len(groups) * 1.0))
    for r, (name, rows) in enumerate(groups):
        for k, i in enumerate(rng.choice(rows, PER_ROW, replace=False)):
            axes[r, 2 * k].imshow(X[split.train[i]], cmap="gray", vmin=0, vmax=1)
            axes[r, 2 * k + 1].imshow(found["sources"][i], cmap="gray_r", vmin=0)
        axes[r, 0].set_ylabel(name, rotation=0, labelpad=18, fontsize=13, va="center")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("Training spectra (dark) and the source image recovered from each by phase retrieval (light)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = root / "data_preview" / "sources_by_class.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
