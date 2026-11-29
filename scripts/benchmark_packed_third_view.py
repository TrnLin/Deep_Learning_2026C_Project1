"""Packed (compact) vs padded third-view reconstruction for the early-exit path. GPU only, inference only.

    PYTHONPATH=src .venv/bin/python scripts/benchmark_packed_third_view.py [--gpu 0] [--pairs 2]

Model: exports/source_w32_min.keras (folded width-32 seed-19 source CNN, 157,289 params).
Data: the 4,500 original validation spectra of split ce1ae4ceb3b1. No training, no holdout.

Protocol:
1. pending = rows the early-exit rule sends to view 2, derived from the CACHED views 0 and 1
   (runs/multiview/val-views-seeds-0-1-2.npz), with the same rule as make_early_exit_predict_fn.
2. Isolated third-view stage: p1.multiview_predict._third_view_for_pending(X, pending, 512, compact=...)
   for compact=False (padded to the original FFT batch shapes) and compact=True (packed, no padding).
   One untimed warm-up call each (compiles the shapes), then `--pairs` paired timings in A B / B A order.
   Each output is compared pixel by pixel with the cached third view on the pending rows, and the final
   labels (cached views 0+1 plus the new view 2 on pending rows) with the saved labels on all 4,500 rows.
3. One warm full raw-to-label pass of make_early_exit_predict_fn(model, compact_third=True). The
   retrieval shapes it needs (512, 404 for views 0/1 and the packed pending shapes) were compiled in step 2
   and a warm-up call; the pending count of the raw pass is recorded by wrapping the helper.
Every timed call runs inside p1.locks.timing_exclusive(). Writes results/packed-third-view.json.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--pairs", type=int, default=2)
parser.add_argument("--skip-full", action="store_true")
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np  # noqa: E402
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

assert len(tf.config.list_physical_devices("GPU")) == 1

import p1.multiview_predict as mv  # noqa: E402
from p1.config import CLASSES  # noqa: E402
from p1.data import load_data, make_split  # noqa: E402
from p1.locks import timing_exclusive  # noqa: E402
from p1.measure import count_params, environment_info  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

MODEL = "exports/source_w32_min.keras"
SAVED = "runs/multiview/val-pred-w32-19.npy"
VIEWS = "runs/multiview/val-views-seeds-0-1-2.npz"
SPLIT = "ce1ae4ceb3b1"
OUT = Path("runs/packed_third_view")
RESULT = Path("results/packed-third-view.json")
PRIOR = Path("results/source-inference-benchmark.json")
OUT.mkdir(parents=True, exist_ok=True)
import hashlib  # noqa: E402
import p1.phase  # noqa: E402
SRC_SHA = {m.__file__.split("src/")[-1]: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:16]
           for m in (mv, p1.phase)}  # code as imported by this run (parent was editing these files)


def gpu_snapshot():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as e:
        return [str(e)]


def timed(fn, *a):
    snap = gpu_snapshot()
    with timing_exclusive():
        t0 = time.perf_counter()
        out = fn(*a)
        out = np.asarray(out)  # host array: device work finished
        seconds = time.perf_counter() - t0
    return out, {"seconds": seconds, "gpu_before": snap, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == SPLIT, split.fingerprint()
images = X[split.val].astype(np.float32)
assert images.shape == (4500, 32, 32)
model = keras.models.load_model(MODEL, compile=False)
saved = np.asarray(CLASSES)[np.load(SAVED)]
with np.load(VIEWS) as f:
    views = f["sources"].astype(np.float32)
assert views.shape == (3, 4500, 32, 32)

# 1. pending from cached views 0 and 1 (same rule as make_early_exit_predict_fn)
scores01 = predict_proba(model, views[0], 1024).astype(np.float64)
scores01 += predict_proba(model, views[1], 1024)
two = np.partition(scores01, -2, axis=1)[:, -2:]
pending = np.flatnonzero(two[:, 1] - two[:, 0] <= 1.0 + 4 * np.finfo(np.float32).eps)
cached_labels = np.asarray(CLASSES)[mv.views_proba(model, views).argmax(1)]
full_rows = 4500 - 4500 % 512
padded_rows = sum(int(-(-n // s) * s) for n, s in ((int((pending < full_rows).sum()), 512),
                                                    (int((pending >= full_rows).sum()), 4500 - full_rows)))
print(f"pending={len(pending)} padded_rows={padded_rows}", flush=True)


def stage(compact):
    return mv._third_view_for_pending(images, pending, 512, compact=compact)


def check(third):
    a, b = third[pending], views[2][pending]
    scores = scores01.copy()
    scores[pending] += predict_proba(model, third, 1024)[pending]
    labels = np.asarray(CLASSES)[(scores / 3).astype(np.float32).argmax(1)]
    return {"pending_rows_bitwise_equal": int(np.all(a == b, axis=(1, 2)).sum()),
            "pending_pixels_unequal": int((a != b).sum()), "pending_max_abs_diff": float(np.abs(a - b).max()),
            "label_disagree_vs_saved_4500": int((labels != saved).sum()),
            "label_disagree_vs_cached_3view_4500": int((labels != cached_labels).sum())}


# 2. isolated third-view stage
stages = {"padded": False, "compact": True}
iso = {k: {"warmup": None, "timings": [], "checks": []} for k in stages}
for k, c in stages.items():  # warm-up (compiles shapes); also checked
    third, t = timed(stage, c)
    iso[k]["warmup"] = t
    iso[k]["checks"].append(check(third))
    print(k, "warmup", round(t["seconds"], 2), iso[k]["checks"][-1], flush=True)
for p in range(args.pairs):
    for k in (("padded", "compact") if p % 2 == 0 else ("compact", "padded")):
        third, t = timed(stage, stages[k])
        iso[k]["timings"].append({**t, "pair": p})
        iso[k]["checks"].append(check(third))
        print(k, "pair", p, round(t["seconds"], 2), iso[k]["checks"][-1], flush=True)
for k in iso:
    xs = [t["seconds"] for t in iso[k]["timings"]]
    iso[k]["median_s"] = float(np.median(xs))
iso_ratio = iso["padded"]["median_s"] / iso["compact"]["median_s"]

# 3. one warm full raw-to-label pass with compact_third=True
full = None
if not args.skip_full:
    seen = []
    orig = mv._third_view_for_pending

    def spy(X_, pend, chunk, **kw):
        seen.append({"n_pending": int(len(pend)), **kw,
                     "same_as_cached_pending": bool(np.array_equal(pend, pending))})
        return orig(X_, pend, chunk, **kw)

    mv._third_view_for_pending = spy
    fn = mv.make_early_exit_predict_fn(model, chunk=512, batch_size=1024, compact_third=True)
    mv.source_views(images[:916], seeds=(0,), chunk=512)  # warm views 0/1 retrieval shapes 512 + 404
    labels, t = timed(fn, images)
    np.save(OUT / "labels-compact-full.npy", labels)
    full = {**t, "pending_seen": seen, "label_disagree_vs_saved_4500": int((labels != saved).sum()),
            "correct": int((labels == letters[split.val]).sum())}
    print("full", round(t["seconds"], 2), full["pending_seen"], full["label_disagree_vs_saved_4500"], flush=True)

prior = json.loads(PRIOR.read_text())
prior_w32 = {"padded_early_exit_warm_median_s": prior["early"]["w32"]["warm_full_median_s"],
             "padded_early_exit_warm_s": prior["early"]["w32"]["warm_full_seconds"],
             "full_three_view_warm_median_s": prior["gpu"]["w32"]["warm_full_median_s"],
             "full_three_view_warm_s": prior["gpu"]["w32"]["warm_full_seconds"],
             "source": str(PRIOR), "measured": "2026-11-28 09:30-10:40, other processes (separate sessions), GPU 0"}
res = {"protocol": __doc__, "model": MODEL, "params": count_params(model), "split": SPLIT, "n_val": 4500,
       "env": environment_info(), "source_sha256_16": SRC_SHA, "gpu_index": args.gpu, "n_pending_cached": int(len(pending)),
       "padded_rows_retrieved": padded_rows, "cached_3view_disagree_vs_saved": int((cached_labels != saved).sum()),
       "isolated_third_view": iso, "isolated_padded_over_compact": iso_ratio, "full_compact_pass": full,
       "prior_sessions_w32": prior_w32}
if full:
    res["full_compact_vs_prior_padded_s"] = full["seconds"] - prior_w32["padded_early_exit_warm_median_s"]
    res["full_compact_vs_prior_full_s"] = full["seconds"] - prior_w32["full_three_view_warm_median_s"]
RESULT.write_text(json.dumps(res, indent=1, default=str) + "\n")
print("wrote", RESULT)
