"""Collect every number and example image for the "digit spectra findings" page -> ../cache/data.json.

Usage (CPU only, about 2 minutes):
    <project>/.venv/bin/python3 compute.py [project_root]
project_root is the checkout that has src/p1/phase.py, the cached reconstructions (cache/) and the result files
(default: the worktree where the work was done, else the main checkout). Run folders are looked up in the
project root's runs/ and in the main checkout's runs/. The hold-out test part is never read.
"""
import base64
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[3]
WORKTREE = Path("/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/t3-4eb92277-7608000d24e01a35")
candidates = [Path(sys.argv[1])] if len(sys.argv) > 1 else [WORKTREE, MAIN]
ROOT = next(p for p in candidates if (p / "src" / "p1" / "phase.py").exists())
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from scipy import stats  # noqa: E402

from p1 import augment as A  # noqa: E402
from p1.config import CLASSES, JUNK_THRESHOLD, SEED  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum  # noqa: E402

DIGIT = {"a": 0, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8, "k": 9}
E1 = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
RUNS = {
    "none": {19: "20261118-102329_cnn_base_1a1719fc", 20: "20261118-103119_cnn_base_27329ef1",
             21: "20261118-103911_cnn_base_30a29d1c"},
    "rotation": {19: "20261119-075715_cnn_base_24742d0d", 20: "20261119-100421_cnn_base_94c91c2b",
                 21: "20261119-100421_cnn_base_1d863d35"},
    "source": {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
               21: "20261120-172956_cnn_base_3b2c2f83"},
}
RUN_ROOTS = [ROOT / "runs", MAIN / "runs"]


def run_dir(run):
    for root in RUN_ROOTS:
        if (root / run).exists():
            return root / run
    raise FileNotFoundError(run)


def b64(image, top=None):
    """32 x 32 float image -> base64 of 1,024 bytes (0-255), scaled so that `top` (default: its max) is 255."""
    image = np.asarray(image, dtype=np.float64)
    top = float(image.max()) if top is None else top
    return base64.b64encode(np.clip(np.rint(image / max(top, 1e-9) * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def thin_axis(g):
    """Standard deviation of the ink along its thin axis, in pixels (a single stroke is below about 1.3)."""
    g = np.maximum(g, 0)
    rows, cols = np.indices((32, 32))
    mass = g.sum(axis=(1, 2))
    mr, mc = (g * rows).sum(axis=(1, 2)) / mass, (g * cols).sum(axis=(1, 2)) / mass
    dr, dc = rows[None] - mr[:, None, None], cols[None] - mc[:, None, None]
    a, b, c = ((g * dr * dr).sum(axis=(1, 2)) / mass, (g * dc * dc).sum(axis=(1, 2)) / mass,
               (g * dr * dc).sum(axis=(1, 2)) / mass)
    return np.sqrt(np.maximum((a + b) / 2 - np.sqrt(np.maximum((a + b) ** 2 / 4 - (a * b - c ** 2), 0)), 0))


def forward(g):
    """NumPy copy of the forward model, for single images."""
    level = np.fft.fftshift(np.log1p(np.abs(np.fft.fft2(g))))
    return (level - level.min()) / (level.max() - level.min())


X, letters = load_data(ROOT / "student_dataset.npz")
split = make_split(letters)
junk = junk_scores_for_split(X, letters, split)
train, val = sources_for_part(X, split, "train"), sources_for_part(X, split, "val")
y_train, y_val = letters[split.train], letters[split.val]
rng = np.random.default_rng(SEED)
data = {"generated": dt.datetime.now().astimezone().isoformat(timespec="minutes"), "project_root": str(ROOT),
        "split": split.fingerprint(), "classes": list(CLASSES), "digit_of_class": DIGIT,
        "counts": {"all": int(len(X)), "train": int(len(split.train)), "val": int(len(split.val)),
                   "test_untouched": int(len(split.test))}}

# ---- 1. reconstruction quality -------------------------------------------------------------------------------
edges = np.logspace(-3.5, -1.4, 43)
data["round_trip"] = {
    "tolerance": MAX_ROUND_TRIP,
    "same_class_distance": 0.130,  # median RMS between two images of one class (source_augmentation_check.py)
    "train": {"n": int(len(train["error"])), "median": float(np.median(train["error"])),
              "p99": float(np.percentile(train["error"], 99)), "max": float(train["error"].max()),
              "within_tolerance": float(np.mean(train["error"] <= MAX_ROUND_TRIP)),
              "histogram": {"edges": edges.tolist(), "counts": np.histogram(train["error"], edges)[0].tolist()}},
    "val": {"n": int(len(val["error"])), "median": float(np.median(val["error"])),
            "p99": float(np.percentile(val["error"], 99)),
            "within_tolerance": float(np.mean(val["error"] <= MAX_ROUND_TRIP))},
    "peak_pixel": {q: float(np.percentile(train["sources"].max(axis=(1, 2)), q)) for q in (5, 25, 50, 75, 95)},
    "log_range": {q: float(np.percentile(train["log_range"], q)) for q in (5, 25, 50, 75, 95)},
}

# ---- 2. gallery: spectra and recovered digits by class, and junk ---------------------------------------------
groups = [(c, np.flatnonzero((y_train == c) & (junk["train"] < 0.05) & (train["error"] <= MAX_ROUND_TRIP)))
          for c in CLASSES]
groups.append(("junk", np.flatnonzero(junk["train"] > 0.95)))
data["gallery"] = []
for name, rows in groups:
    picks = rng.choice(rows, 14, replace=False)
    data["gallery"].append({"group": name, "digit": DIGIT.get(name, 1), "items": [
        {"index": int(split.train[i]), "label": str(y_train[i]), "spectrum": b64(X[split.train[i]], 1.0),
         "source": b64(train["sources"][i]), "error": float(train["error"][i])} for i in picks]})

# ---- 3. phase retrieval step by step (NumPy copy of p1.phase.retrieve, one image at a time) -----------------
def retrieval_frames(x, log_range, steps, restarts=8, n_hio=800, n_er=100, beta=0.9, box=22, seed=0):
    magnitude = np.fft.ifftshift(np.expm1(log_range * x))[None]
    lo = (32 - box) // 2
    support = np.zeros((32, 32), bool)
    support[lo:lo + box, lo:lo + box] = True
    g = np.random.default_rng(seed).random((restarts, 32, 32)) * support
    frames = {0: g.copy()}
    for i in range(n_hio + n_er):
        G = np.fft.fft2(g)
        fitted = np.real(np.fft.ifft2(magnitude / np.maximum(np.abs(G), 1e-9) * G))
        valid = support & (fitted >= 0)
        g = np.where(valid, fitted, g - beta * fitted if i < n_hio else 0.0)
        if i + 1 in steps:
            frames[i + 1] = g.copy()
    best = int(np.argmin(np.linalg.norm(np.abs(np.fft.fft2(g)) - magnitude, axis=(1, 2))))
    return [{"iteration": int(k), "image": b64(np.maximum(v[best], 0)),
             "error": float(np.sqrt(((forward(np.maximum(v[best], 1e-12)) - x) ** 2).mean()))}
            for k, v in sorted(frames.items())]


STEPS = [1, 2, 4, 8, 15, 30, 60, 120, 250, 500, 800, 900]
data["retrieval_demo"] = []
for c in ("a", "d", "f"):
    i = int(groups[CLASSES.index(c)][1][3])
    data["retrieval_demo"].append({"label": c, "digit": DIGIT[c], "index": int(split.train[i]),
                                   "spectrum": b64(X[split.train[i]], 1.0),
                                   "frames": retrieval_frames(X[split.train[i]], float(train["log_range"][i]), STEPS)})

# ---- 4. the 180° twin: a 6 and a 9 share one spectrum -------------------------------------------------------
twins = []
for c in ("f", "k"):
    for i in groups[CLASSES.index(c)][1][:3]:
        g = np.maximum(train["sources"][i], 0)
        turned = g[::-1, ::-1]
        twins.append({"label": c, "digit": DIGIT[c], "source": b64(g), "turned": b64(turned),
                      "spectrum": b64(forward(g), 1.0), "spectrum_turned": b64(forward(turned), 1.0),
                      "max_difference": float(np.abs(forward(g) - forward(turned)).max())})
data["twins"] = twins

# ---- 5. digit 1s that pass the junk detector ----------------------------------------------------------------
thin_train, thin_val = thin_axis(train["sources"]), thin_axis(val["sources"])
flag_train, flag_val = junk["train"] > JUNK_THRESHOLD, junk["val"] > JUNK_THRESHOLD
hidden_train, hidden_val = ~flag_train & (thin_train < 1.3), ~flag_val & (thin_val < 1.3)
picks = np.flatnonzero(hidden_train)
picks = picks[np.argsort(thin_train[picks])][np.linspace(0, len(picks) - 1, 18).astype(int)]
data["hidden_ones"] = {
    "threshold_px": 1.3,
    "train": {"flagged": int(flag_train.sum()), "hidden": int(hidden_train.sum()), "n": int(len(flag_train)),
              "labels": {c: int((y_train[hidden_train] == c).sum()) for c in CLASSES}},
    "val": {"flagged": int(flag_val.sum()), "hidden": int(hidden_val.sum()), "n": int(len(flag_val)),
            "labels": {c: int((y_val[hidden_val] == c).sum()) for c in CLASSES}},
    "thin_axis_percentiles": {"flagged": {q: float(np.percentile(thin_train[flag_train], q)) for q in (5, 50, 95)},
                              "not_flagged": {q: float(np.percentile(thin_train[~flag_train], q)) for q in (1, 5, 50)}},
    "ceiling": {"detector_only": float(1 - flag_val.mean() * 8 / 9),
                "with_hidden": float(1 - (flag_val.sum() + hidden_val.sum()) / len(flag_val) * 8 / 9)},
    "examples": [{"index": int(split.train[i]), "label": str(y_train[i]), "junk_score": float(junk["train"][i]),
                  "thin_axis": float(thin_train[i]), "spectrum": b64(X[split.train[i]], 1.0),
                  "source": b64(train["sources"][i])} for i in picks],
}

# ---- 6. augmentation examples --------------------------------------------------------------------------------
def turned_source(g, radians):
    """Redraw one digit turned by a fixed angle (same steps as p1.augment.redraw)."""
    fine = (tf.range(32 * A.SUPER, dtype=tf.float32) + 0.5) / A.SUPER - 0.5 - 16
    row, col = tf.meshgrid(fine, fine, indexing="ij")
    c, s = math.cos(radians), math.sin(radians)
    src_col, src_row = c * col + s * row + 16, -s * col + c * row + 16
    peak = float(g.max())
    ink = tf.clip_by_value((A._sample(tf.constant(g[None]), src_row[None], src_col[None]) / peak - 0.5) * A.INK_GAIN + 0.5, 0, 1)
    return (tf.nn.avg_pool2d(ink[..., None], A.SUPER, A.SUPER, "VALID")[0, ..., 0] * peak).numpy()


examples = []
for c in ("a", "b", "d", "e", "g", "h"):
    i = int(groups[CLASSES.index(c)][1][5])
    g = train["sources"][i]
    variants = []
    for k in range(5):
        v = A.redraw(tf.constant(g[None]), tf.random.experimental.stateless_split([k, SEED], num=7), E1)
        variants.append({"source": b64(v[0].numpy()), "spectrum": b64(spectrum(v)[0].numpy(), 1.0)})
    angle = math.radians(10)
    old = A.settle(A.rotate(tf.constant(X[split.train[i]][None]), tf.constant([angle]))).numpy()[0]
    new = turned_source(g, angle)
    examples.append({"label": c, "digit": DIGIT[c], "index": int(split.train[i]),
                     "spectrum": b64(X[split.train[i]], 1.0), "source": b64(g), "variants": variants,
                     "rotation_10deg": {"old_spectrum": b64(old, 1.0), "new_source": b64(new),
                                        "new_spectrum": b64(forward(np.maximum(new, 0)), 1.0)}})
data["augmentation"] = {
    "setting": E1, "examples": examples,
    # scripts/source_augmentation_check.py, 2,048 non-junk training images, mean brightness against real spectra
    "brightness_bands": [[0.5, 3], [3, 6], [6, 9], [9, 12], [12, 16], [16, 23]],
    "brightness_ratio": {"source affine + elastic": [1.003, 1.004, 1.005, 1.006, 0.991, 1.008],
                         "source rotation ±10°": [1.003, 1.006, 1.009, 1.009, 1.006, 1.035],
                         "spectrum rotation ±10°": [0.992, 0.984, 0.971, 0.949, 0.923, 0.904]},
}

# ---- 7. results ----------------------------------------------------------------------------------------------
rows = [json.loads(line) for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines() if line.strip()]
by_id = {r["run_id"]: r for r in rows}


def paired(a, b, key):
    d = np.array([by_id[RUNS[a][s]]["val"][key] - by_id[RUNS[b][s]]["val"][key] for s in (19, 20, 21)]) * 100
    half = stats.t.ppf(0.975, 2) * d.std(ddof=1) / math.sqrt(3)
    return {"mean": float(d.mean()), "low": float(d.mean() - half), "high": float(d.mean() + half),
            "per_seed": d.tolist()}


y_val_idx = encode_labels(y_val)
f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")
regimes = {}
for name, members in RUNS.items():
    seeds = {}
    for seed, run in members.items():
        r = by_id[run]
        pred = np.load(run_dir(run) / "val_pred.npy")
        wrong = (pred != y_val_idx) & ~flag_val
        twin = wrong & ~hidden_val & (((y_val_idx == f_idx) & (pred == k_idx)) | ((y_val_idx == k_idx) & (pred == f_idx)))
        seeds[seed] = {"run_id": run, "acc_all": r["val"]["acc_all"], "acc_nonjunk": r["val"]["acc_nonjunk"],
                       "acc_junk": r["val"]["acc_junk"], "val_loss": r["best_val_loss"],
                       "errors": {"total": int(wrong.sum()), "hidden_ones": int((wrong & hidden_val).sum()),
                                  "six_nine": int(twin.sum()),
                                  "other": int((wrong & ~hidden_val & ~twin).sum())},
                       "recall_nonjunk": r["val"]["recall_nonjunk"], "confusion_nonjunk": r["val"]["confusion_nonjunk"]}
        history = json.loads((run_dir(run) / "history.json").read_text())
        if seed == 19:
            seeds[seed]["history"] = {k: [round(v, 4) for v in history[k]]
                                      for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    first = by_id[members[19]]
    regimes[name] = {"augment": first.get("augment"), "seeds": seeds,
                     "mean_all": float(np.mean([s["acc_all"] for s in seeds.values()])),
                     "mean_nonjunk": float(np.mean([s["acc_nonjunk"] for s in seeds.values()])),
                     "mean_junk": float(np.mean([s["acc_junk"] for s in seeds.values()])),
                     "params_trainable": first["params_trainable"],
                     "cpu_ms": float(np.mean([by_id[r]["timing_cpu"]["total_ms_median"] for r in members.values()])),
                     "train_seconds": float(np.mean([by_id[r]["train_seconds"] for r in members.values()]))}
data["regimes"] = regimes
data["paired"] = {f"{a} - {b}": {"all": paired(a, b, "acc_all"), "nonjunk": paired(a, b, "acc_nonjunk")}
                  for a, b in (("source", "none"), ("source", "rotation"), ("rotation", "none"))}

pilots = []
for r in rows:
    aug = r.get("augment") or {}
    if r["seed"] == 19 and r["model"] == "cnn_base" and r["model_args"] == {"width": 32} and r["epochs"] == 100 \
            and any(k.startswith("src_") for k in aug):
        pilots.append({"augment": aug, "acc_all": r["val"]["acc_all"], "acc_nonjunk": r["val"]["acc_nonjunk"],
                       "val_loss": r["best_val_loss"]})
data["pilots_seed19"] = {"baseline_none": regimes["none"]["seeds"][19]["acc_all"],
                         "baseline_rotation": regimes["rotation"]["seeds"][19]["acc_all"], "source": pilots}

# accuracy against size: width sweep without augmentation (3 seeds) and with source augmentation (seed 19)
def protocol_rows(width, label_smoothing, aug):
    out = {}
    for r in rows:
        args = r["model_args"]
        if r["model"] == "cnn_base" and set(args) <= {"width", "head"} and args.get("width", 16) == width \
                and args.get("head", "flatten") == "flatten" and r.get("schedule") == "cosine" and r["epochs"] == 100 \
                and (r.get("label_smoothing") or 0) == label_smoothing and (r.get("augment") or None) == aug \
                and r.get("junk_threshold") == 0.5 and not r.get("supcon_epochs"):
            out.setdefault(r["seed"], r)
    return list(out.values())


points = []
for series, ls, aug, widths in (("no augmentation", 0.0, None, (8, 16, 24, 32)),
                                ("spectrum rotation ±10°", 0.05, {"rotate": 10}, (32,)),
                                ("source affine + elastic", 0.05, E1, (8, 16, 32, 48))):
    for w in widths:
        found = protocol_rows(w, ls, aug)
        if found:
            points.append({"series": series, "width": w, "seeds": sorted(r["seed"] for r in found),
                           "acc_all": float(np.mean([r["val"]["acc_all"] for r in found])),
                           "acc_nonjunk": float(np.mean([r["val"]["acc_nonjunk"] for r in found])),
                           "params_trainable": found[0]["params_trainable"],
                           "cpu_ms": float(np.mean([r["timing_cpu"]["total_ms_median"] for r in found]))})
data["size_sweep"] = points
long_run = [r for r in rows if r.get("augment") == E1 and r["epochs"] == 200]
data["epochs_200"] = None  # the single 200-epoch pilot is left off the page on request (2026-11-20)
data["ensembles"] = {  # three-member probability averages on validation (4,500 images)
    "rotation, 3 seeds": {"correct": 3916, "acc_all": 3916 / 4500},
    "rotation, 3 seeds + f/k specialist": {"correct": 3922, "acc_all": 3922 / 4500},
    "source, 3 seeds": {"correct": 3940, "acc_all": 3940 / 4500, "acc_nonjunk": 3873 / 4031},
}
data["cost"] = {"retrieval_gpu_minutes_full": 5.2, "retrieval_gpu_minutes_light": 1.3, "retrieval_cpu_minutes_light": 85,
                "redraw_seconds_per_epoch_gpu": 0.3, "hardware": "NVIDIA RTX A6000; AMD Threadripper 3970X"}

# ---- 8. evidence checks --------------------------------------------------------------------------------------
for key, name in (("controls", "phase-retrieval-controls.json"), ("shift", "shift-robustness-validation.json")):
    path = ROOT / "results" / name
    data[key] = json.loads(path.read_text()) if path.exists() else None
cv_path = ROOT / "results" / "source-augmentation-cv.jsonl"
cv_rows = [json.loads(line) for line in cv_path.read_text().splitlines() if line.strip()] if cv_path.exists() else []
data["cv"] = {"folds": 3, "n_dev": int(len(split.train) + len(split.val)),
              "rows": [{k: r[k] for k in ("fold", "setting", "n_train", "n_val", "n_val_nonjunk", "correct",
                                           "correct_nonjunk", "acc_all", "acc_nonjunk")} for r in cv_rows]}

out = HERE.parent / "cache" / "data.json"
out.write_text(json.dumps(data))
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB); cv rows: {len(cv_rows)}; hidden ones train/val: "
      f"{int(hidden_train.sum())}/{int(hidden_val.sum())}")
