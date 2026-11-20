"""3-fold cross-validation of the training augmentation on the development images (training + validation parts).

Run from the project root:
    PYTHONPATH=src python3 scripts/evaluate_source_augmentation_cv.py <gpu> <fold>:<setting> [<fold>:<setting> ...]
Appends one line per job to results/source-augmentation-cv.jsonl.

Why: the augmentation setting was chosen on the one validation part, so its gain there could be partly luck.
Here the 25,500 development images are cut into three stratified folds; each fold in turn is the validation
set (8,500 images, almost twice the usual 4,500) and the other two are the training set. Everything fitted is
fitted on the fold's training images only: the junk detector, and the CNN. The reconstructed digits are made
per image without labels (p1.phase), so they carry nothing across folds. The hold-out test part is never read.
Model and protocol as in the main runs: cnn_base width 32, label smoothing 0.05, 100-epoch cosine, seed 19.
"""
import json
import sys
import time

from p1.config import JUNK_THRESHOLD, SEED, select_gpu

select_gpu(int(sys.argv[1]))

import keras  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import JUNK_PARAMS, fit_junk_detector  # noqa: E402
from p1.locks import results_lock  # noqa: E402
from p1.measure import accuracy_report  # noqa: E402
from p1.models import build_model  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part  # noqa: E402
from p1.predict import make_predict_fn  # noqa: E402
from p1.train import set_seeds, train_model  # noqa: E402

SETTINGS = {
    "none": None,
    "rotation": {"rotate": 10},
    "source": {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0},
}
FOLDS = 3

X, letters = load_data("student_dataset.npz")
y = encode_labels(letters)
split = make_split(letters)
dev = np.sort(np.concatenate([split.train, split.val]))
folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(dev, letters[dev]))

# Reconstructed digits for every development image (label-free, cached per part).
sources = np.zeros_like(X)
trusted = np.zeros(len(X), bool)
for part in ("train", "val"):
    found = sources_for_part(X, split, part)
    rows = getattr(split, part)
    sources[rows], trusted[rows] = found["sources"], found["error"] <= MAX_ROUND_TRIP

junk_cache = {}


def junk_for_fold(fold):
    """Out-of-fold junk scores for the fold's training images, detector scores for its validation images."""
    if fold not in junk_cache:
        tr, va = dev[folds[fold][0]], dev[folds[fold][1]]
        oof, detector = fit_junk_detector(X[tr], letters[tr], SEED, **JUNK_PARAMS)
        junk_cache[fold] = (oof, detector.score(X[va]))
    return junk_cache[fold]


for job in sys.argv[2:]:
    fold, setting = job.split(":")
    fold, augment = int(fold), SETTINGS[setting]
    tr, va = dev[folds[fold][0]], dev[folds[fold][1]]
    train_scores, val_scores = junk_for_fold(fold)
    tr = tr[train_scores <= JUNK_THRESHOLD]
    t0 = time.perf_counter()
    keras.backend.clear_session()
    set_seeds(SEED)
    model = build_model("cnn_base", width=32)
    options = {}
    if augment:
        options = {"augment": augment, "seed": SEED, "sources": {"sources": sources[tr], "trusted": trusted[tr]}}
    train_model(model, X[tr], y[tr], validation=(X[va], y[va]), epochs=100, schedule="cosine", label_smoothing=0.05,
                **options)
    predicted = encode_labels(make_predict_fn(model)(X[va]))
    report = accuracy_report(y[va], predicted, val_scores > JUNK_THRESHOLD)
    row = {"fold": fold, "setting": setting, "augment": augment, "seed": SEED, "n_train": int(len(tr)),
           "n_val": int(len(va)), "n_val_nonjunk": int((val_scores <= JUNK_THRESHOLD).sum()),
           "correct": int((predicted == y[va]).sum()),
           "correct_nonjunk": int((predicted == y[va])[val_scores <= JUNK_THRESHOLD].sum()),
           "acc_all": report["acc_all"], "acc_nonjunk": report["acc_nonjunk"],
           "recall_nonjunk": report["recall_nonjunk"], "seconds": time.perf_counter() - t0}
    with results_lock(), open("results/source-augmentation-cv.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"fold {fold} {setting}: {row['acc_all']:.2%} / {row['acc_nonjunk']:.2%} ({row['seconds']:.0f}s)", flush=True)
