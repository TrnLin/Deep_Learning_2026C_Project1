"""One experiment = one ExperimentConfig -> train on the cleaned training split, measure on validation,
append one row to results/runs.jsonl, keep the artefacts in runs/<run_id>/.

The hold-out test split is never touched here (ADR-split-70-15-15-holdout).
"""

import datetime as dt
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .config import JUNK_THRESHOLD, RESULTS_FILE, SEED, find_root, results_path, runs_dir
from .data import encode_labels, load_data, make_split
from .junk import junk_scores_for_split
from .locks import results_lock, timing_exclusive


@dataclass
class Data:
    """Everything an experiment needs, prepared once per session."""

    X: np.ndarray  # (N, 32, 32) float32
    y: np.ndarray  # (N,) integer class indices in CLASSES order
    split: object  # p1.data.Split
    junk: dict  # junk scores per split part: {"train": out-of-fold, "val": ..., "test": ...}

    def val_junk_flags(self):
        return self.junk["val"] > JUNK_THRESHOLD


def prepare_data(split_seed=SEED):
    X, letters = load_data(find_root() / "student_dataset.npz")
    split = make_split(letters, split_seed)
    return Data(X, encode_labels(letters), split, junk_scores_for_split(X, letters, split))


@dataclass
class ExperimentConfig:
    model: str  # name in the p1.models registry
    model_args: dict = field(default_factory=dict)
    seed: int = SEED  # weight initialisation, shuffling, dropout
    junk_threshold: float | None = JUNK_THRESHOLD  # drop training images scoring above this; None keeps junk
    epochs: int = 100  # upper limit; early stopping on validation loss decides
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 10
    deterministic: bool = True
    # Validation images that early stopping and learning-rate halving watch: "all", or "nonjunk" to leave out
    # the flagged junk, whose random labels make the validation loss noisy. Metrics always use all images.
    early_stop_on: str = "all"
    # "plateau_es": early stopping + learning-rate halving on validation loss (the first protocol);
    # "cosine": a fixed budget of `epochs` epochs with cosine decay, final weights kept (PROTOCOL below).
    schedule: str = "plateau_es"
    # Pretrained backbones: None keeps the backbone frozen throughout (feature extraction); {"after": k,
    # "learning_rate": lr} unfreezes it after k of the `epochs` epochs and fine-tunes with a cosine from lr
    # (p1.train.train_model). Cosine schedule only.
    fine_tune: dict | None = None
    tags: list = field(default_factory=list)  # free labels for grouping, e.g. ["ablation:junk"]
    notes: str = ""
    label_smoothing: float = 0.0
    supcon_epochs: int = 0  # initial contrastive stage; remaining epochs fit a frozen-encoder classifier
    # On-the-fly training augmentation, e.g. {"rotate": 10} (p1.augment); None = none, the protocol default
    # (ADR-small-centred-rotation-augmentation).
    augment: dict | None = None
    # Knowledge distillation: run ids whose saved models, averaged, are the teacher. Needs source-domain
    # augmentation; label_smoothing must be 0 (the targets are the teacher's probabilities).
    distill_from: list | None = None

    def __post_init__(self):
        if self.supcon_epochs and (self.model != "cnn_base" or self.schedule != "cosine"
                                   or self.fine_tune or not 0 < self.supcon_epochs < self.epochs):
            raise ValueError("SupCon needs cnn_base, a cosine schedule and epochs for both stages")

        from .augment import check_augment
        check_augment(self.augment)
        if self.augment and self.supcon_epochs:
            raise ValueError("augmentation is not wired into the SupCon stage")

        if self.distill_from:
            from .augment import uses_sources
            if not uses_sources(self.augment) or self.label_smoothing:
                raise ValueError("distill_from needs source-domain augmentation and label_smoothing 0")
        if not 0 <= self.label_smoothing <= 1:
            raise ValueError("label_smoothing must be between 0 and 1")
        if self.early_stop_on not in ("all", "nonjunk"):
            raise ValueError(f"early_stop_on must be 'all' or 'nonjunk', got {self.early_stop_on!r}")
        if self.schedule not in ("plateau_es", "cosine"):
            raise ValueError(f"schedule must be 'plateau_es' or 'cosine', got {self.schedule!r}")
        if self.fine_tune is not None:
            if self.schedule != "cosine" or set(self.fine_tune) != {"after", "learning_rate"} \
                    or not 0 < self.fine_tune["after"] < self.epochs:
                raise ValueError("fine_tune must be {'after': k, 'learning_rate': lr} with 0 < k < epochs, "
                                 f"schedule 'cosine'; got {self.fine_tune!r} with {self.schedule!r}")

    def config_hash(self):
        """Identifies the configuration (not the run): equal settings give equal hashes.

        Fields added after the first logged runs are left out while they hold their default, so the hashes
        of earlier runs stay valid and run_once() still finds them.
        """
        settings = {k: v for k, v in asdict(self).items()
                    if k not in ("tags", "notes") and _ADDED_LATER.get(k, object()) != v}
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


_ADDED_LATER = {"early_stop_on": "all", "schedule": "plateau_es", "fine_tune": None,
                "label_smoothing": 0.0, "supcon_epochs": 0, "augment": None, "distill_from": None}

# The comparison protocol (ADR-fixed-budget-100-epochs, which replaced the 60-epoch budget of
# ADR-fixed-budget-cosine-training): every neural model gets the same fixed budget and schedule, and the same
# seeds. Use as ExperimentConfig(model, args, seed=s, **PROTOCOL).
PROTOCOL = {"schedule": "cosine", "epochs": 100}
PROTOCOL_SEEDS = (19, 20, 21)


def training_indices(data, junk_threshold):
    """Training-split indices, without images whose out-of-fold junk score exceeds the threshold."""
    if junk_threshold is None:
        return data.split.train
    return data.split.train[data.junk["train"] <= junk_threshold]


def _git_state(root):
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        # The results log itself changes with every run, so it does not count as a code change.
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", ".", f":!{RESULTS_FILE}"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def _row(cfg, data, run_id, started, t_start, tr, metrics, measured):
    """One results-log row: identity, configuration, data used, validation metrics, cost, environment."""
    from .measure import environment_info

    return {
        "run_id": run_id,
        "started": started.isoformat(timespec="seconds"),
        **_git_state(find_root()),
        "config_hash": cfg.config_hash(),
        **asdict(cfg),
        "split": data.split.fingerprint(),
        "split_seed": data.split.seed,
        "n_train": int(len(tr)),
        "n_train_junk_removed": int(len(data.split.train) - len(tr)),
        "n_val": int(len(data.split.val)),
        "val": metrics,
        **measured,
        "wall_seconds": time.perf_counter() - t_start,
        "env": environment_info(),
    }


def _append(row, results_file):
    path = Path(results_file or results_path())
    with results_lock(), path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def run_experiment(cfg, data, save_model=True, cpu_time=True, log=True, verbose=0, results_file=None,
                   runs_root=None):
    """Train, measure and log one configuration. Returns (row, model).

    Every run appends a row, even with identical settings; use run_once() to reuse an existing run.
    """
    from .models import model_kind

    started = dt.datetime.now().astimezone()
    run_id = f"{started:%Y%m%d-%H%M%S}_{cfg.model}_{cfg.config_hash()}"
    run_dir = Path(runs_root or runs_dir()) / run_id
    if model_kind(cfg.model) == "sklearn":
        row, model = _run_sklearn(cfg, data, run_id, started, run_dir)
    else:
        row, model = _run_keras(cfg, data, run_id, started, run_dir, save_model, cpu_time, verbose)
    if log:
        _append(row, results_file)
    return row, model


def _run_keras(cfg, data, run_id, started, run_dir, save_model, cpu_time, verbose):
    import keras

    from .measure import accuracy_report, count_macs, count_params, cpu_timing, time_inference
    from .models import build_model
    from .predict import make_predict_fn
    from .train import set_seeds, train_model

    t_start = time.perf_counter()
    keras.backend.clear_session()
    set_seeds(cfg.seed, deterministic=cfg.deterministic)
    model = build_model(cfg.model, **cfg.model_args)

    tr, va = training_indices(data, cfg.junk_threshold), data.split.val
    # The images early stopping watches; with "nonjunk" the history's val_* curves cover non-junk images only.
    watch = va[~data.val_junk_flags()] if cfg.early_stop_on == "nonjunk" else va
    trainer = train_model
    options = {}
    if cfg.supcon_epochs:
        from .supcon import train_supcon
        trainer = train_supcon
        options["supcon_epochs"] = cfg.supcon_epochs
    if cfg.augment:
        from .augment import uses_sources

        options.update(augment=cfg.augment, seed=cfg.seed)
        if uses_sources(cfg.augment):  # the digits behind the training spectra, rebuilt once and cached
            from .phase import MAX_ROUND_TRIP, sources_for_training

            found = sources_for_training(data.X, data.split)
            rows = np.searchsorted(data.split.train, tr)
            options["sources"] = {"sources": found["sources"][rows],
                                  "trusted": found["error"][rows] <= MAX_ROUND_TRIP}
    if cfg.distill_from:
        members = [keras.models.load_model(Path(runs_dir()) / run / "model.keras", compile=False)
                   for run in cfg.distill_from]
        for i, member in enumerate(members):
            member.name = f"teacher_{i}"
            member.trainable = False
        image = keras.Input((32, 32))
        options["teacher"] = keras.Model(image, keras.layers.Average()([m(image, training=False) for m in members]),
                                         name="teacher")
    fit = trainer(model, data.X[tr], data.y[tr], validation=(data.X[watch], data.y[watch]), epochs=cfg.epochs,
                      batch_size=cfg.batch_size, learning_rate=cfg.learning_rate,
                      weight_decay=cfg.weight_decay, patience=cfg.patience, schedule=cfg.schedule,
                      fine_tune=cfg.fine_tune, verbose=verbose, label_smoothing=cfg.label_smoothing, **options)

    letters = make_predict_fn(model)(data.X[va])
    y_pred = encode_labels(letters)
    metrics = accuracy_report(data.y[va], y_pred, data.val_junk_flags())

    # The Cell 2 path: save, reload, and require exactly the same letters. The reloaded model has not
    # predicted yet, so its first timed call is a genuine cold start.
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.keras"
    model.save(model_path)
    loaded_fn = make_predict_fn(keras.models.load_model(model_path))
    with timing_exclusive():  # another process on the other GPU pauses at its next epoch boundary
        timing_gpu = time_inference(loaded_fn, data.X[va])
        timing_cpu = cpu_timing(model_path) if cpu_time else None
    reload_ok = bool((loaded_fn(data.X[va]) == letters).all())
    (run_dir / "history.json").write_text(json.dumps(fit["history"]))
    np.save(run_dir / "val_pred.npy", y_pred)
    if not save_model:
        model_path.unlink()

    measured = {
        **count_params(model),
        "stored_values": None,
        "macs": count_macs(model),
        "timing_gpu": timing_gpu,
        "timing_cpu": timing_cpu,
        "reload_ok": reload_ok,
        **{k: v for k, v in fit.items() if k != "history"},
        "best_val_loss": float(min(fit["history"]["val_loss"])),
    }
    return _row(cfg, data, run_id, started, t_start, tr, metrics, measured), model


def _run_sklearn(cfg, data, run_id, started, run_dir):
    """Classical baseline: fit on the same cleaned training images, measure the same way (CPU, in process)."""
    from .config import CLASSES
    from .measure import accuracy_report, stored_values, time_inference
    from .models import build_model

    if cfg.augment:
        raise ValueError("augmentation applies to Keras models only")
    t_start = time.perf_counter()
    estimator = build_model(cfg.model, **cfg.model_args)
    tr, va = training_indices(data, cfg.junk_threshold), data.split.val
    t0 = time.perf_counter()
    estimator.fit(data.X[tr].reshape(len(tr), -1), data.y[tr])
    train_seconds = time.perf_counter() - t0

    def predict_fn(X32x32):
        X = np.asarray(X32x32, dtype=np.float32)
        return np.asarray(CLASSES)[estimator.predict(X.reshape(len(X), -1))]

    letters = predict_fn(data.X[va])
    y_pred = encode_labels(letters)
    metrics = accuracy_report(data.y[va], y_pred, data.val_junk_flags())
    with timing_exclusive():
        timing_cpu = {**time_inference(predict_fn, data.X[va], warmup=1, repeats=5, latency_repeats=20),
                      "device": "cpu, in process (scikit-learn)"}
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "val_pred.npy", y_pred)

    measured = {
        "params_trainable": None, "params_non_trainable": None, "params_total": None,
        "stored_values": stored_values(estimator),
        "macs": None,
        "timing_gpu": None,
        "timing_cpu": timing_cpu,
        "reload_ok": None,
        "epochs_run": None, "best_epoch": None, "train_seconds": train_seconds,
        "first_epoch_seconds": None, "epoch_seconds_median": None, "best_val_loss": None,
    }
    return _row(cfg, data, run_id, started, t_start, tr, metrics, measured), estimator


def find_run(cfg, data, results_file=None):
    """The latest logged run with exactly these settings (tags and notes ignored) on this split, or None."""
    path = Path(results_file or results_path())
    if not path.exists():
        return None
    matches = [row for row in map(json.loads, filter(str.strip, path.read_text().splitlines()))
               if row["config_hash"] == cfg.config_hash() and row["split"] == data.split.fingerprint()]
    return matches[-1] if matches else None


def run_once(cfg, data, force=False, **kwargs):
    """Run a configuration unless an identical one is already logged; returns the row either way.

    This makes notebooks safe to re-execute: re-running reuses logged results instead of adding
    duplicate rows. Pass force=True to train again (e.g. after a code change).
    """
    if not force:
        row = find_run(cfg, data, kwargs.get("results_file"))
        if row is not None:
            print(f"reusing {row['run_id']}")
            return row
    row, _ = run_experiment(cfg, data, **kwargs)
    print(f"ran {row['run_id']}: val accuracy {row['val']['acc_all']:.2%} (non-junk {row['val']['acc_nonjunk']:.2%})")
    return row


def load_results(results_file=None):
    """The results log as a flat DataFrame (nested fields become dotted columns, e.g. 'val.acc_all')."""
    import pandas as pd

    path = Path(results_file or results_path())
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.json_normalize(rows, max_level=1)
    # Keep the model arguments as one dict column (json_normalize would split them, or drop them when empty).
    df = df.drop(columns=[c for c in df.columns if c.startswith("model_args.")])
    df["model_args"] = [row.get("model_args") or {} for row in rows]
    return df
