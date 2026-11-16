"""Loading, label encoding and the stratified train / validation / test split."""

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from .config import CLASSES, IMAGE_SHAPE, SEED, SPLIT_FRACTIONS


def load_data(path):
    """Load `images` (N, 32, 32) float32 in [0, 1] and `labels` (N,) letters, checking the documented format."""
    with np.load(path) as data:
        X = data["images"].astype(np.float32, copy=False)
        y = data["labels"].astype(str)
    if X.ndim != 3 or X.shape[1:] != IMAGE_SHAPE or len(X) != len(y):
        raise ValueError(f"unexpected shapes: images {X.shape}, labels {y.shape}")
    if not np.isfinite(X).all() or X.min() < 0 or X.max() > 1:
        raise ValueError("images must be finite and within [0, 1]")
    unknown = set(np.unique(y)) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    return X, y


def encode_labels(y):
    """Letters -> integer class indices in CLASSES order."""
    index = {c: i for i, c in enumerate(CLASSES)}
    return np.array([index[c] for c in y], dtype=np.int32)


def decode_labels(idx):
    """Integer class indices -> letters (NumPy string array)."""
    return np.asarray(CLASSES)[np.asarray(idx)]


@dataclass(frozen=True)
class Split:
    """Sorted, disjoint index arrays into the full dataset."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    seed: int

    def fingerprint(self) -> str:
        """Short hash of the three index sets; logged with every run so results are tied to one split."""
        h = hashlib.sha256()
        for part in (self.train, self.val, self.test):
            h.update(np.ascontiguousarray(part, dtype=np.int64).tobytes())
            h.update(b"|")
        return h.hexdigest()[:12]


def make_split(y, seed=SEED, fractions=SPLIT_FRACTIONS):
    """Stratified, shuffled train / val / test split (ADR-stratified-split-and-seeds, ADR-split-70-15-15-holdout).

    The test part is taken first and is the untouched hold-out. Sizes are rounded to whole images, so
    30,000 images give exactly 21,000 / 4,500 / 4,500.
    """
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    y = np.asarray(y)
    n = len(y)
    n_test, n_val = round(fractions["test"] * n), round(fractions["val"] * n)
    dev, test = train_test_split(np.arange(n), test_size=n_test, stratify=y, random_state=seed)
    train, val = train_test_split(dev, test_size=n_val, stratify=y[dev], random_state=seed)
    return Split(np.sort(train), np.sort(val), np.sort(test), seed)
