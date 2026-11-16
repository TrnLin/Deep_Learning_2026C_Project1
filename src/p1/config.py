"""Project-wide constants and paths."""

from pathlib import Path

SEED = 19  # same seed as notebooks/01_eda.ipynb

# Fixed class order: model output index -> letter. Cell 1 and Cell 2 must use this same order.
CLASSES = ("a", "b", "c", "d", "e", "f", "g", "h", "k")
IMAGE_SHAPE = (32, 32)

# Stratified train / validation / untouched hold-out test (ADR-split-70-15-15-holdout).
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Junk score above which an image counts as junk (ADR-junk-training-cleaning).
# Validation and test flags always use this value, so every ablation reports on the same non-junk subset.
JUNK_THRESHOLD = 0.5

DATA_FILE = "student_dataset.npz"
RESULTS_FILE = "results/runs.jsonl"  # append-only experiment log, tracked in git
RUNS_DIR = "runs"  # per-run artefacts (model, history, predictions), git-ignored


def select_gpu(gpu=0):
    """Make one GPU visible (None = CPU only). Must run before TensorFlow or Keras is imported.

    One GPU keeps timings comparable and avoids multi-GPU nondeterminism; a second process can use the
    other GPU for a parallel sweep.
    """
    import os
    import sys

    wanted = "" if gpu is None else str(gpu)
    if "tensorflow" in sys.modules or "keras" in sys.modules:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == wanted:
            return  # already in effect, e.g. a notebook setup cell run twice
        raise RuntimeError("select_gpu() must run before tensorflow or keras is imported")
    os.environ["CUDA_VISIBLE_DEVICES"] = wanted
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def find_root(start=None) -> Path:
    """Return the nearest folder at or above `start` (default: the working directory) holding the dataset."""
    root = Path(start or Path.cwd()).resolve()
    while not (root / DATA_FILE).exists():
        if root.parent == root:
            raise FileNotFoundError(f"{DATA_FILE} not found in {Path(start or Path.cwd()).resolve()} or any parent")
        root = root.parent
    return root


def cache_dir(root=None) -> Path:
    """Git-ignored folder for derived data that is cheap to rebuild (e.g. junk scores per split)."""
    path = Path(root or find_root()) / "cache"
    path.mkdir(exist_ok=True)
    return path


def results_path(root=None) -> Path:
    path = Path(root or find_root()) / RESULTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def runs_dir(root=None) -> Path:
    path = Path(root or find_root()) / RUNS_DIR
    path.mkdir(exist_ok=True)
    return path
