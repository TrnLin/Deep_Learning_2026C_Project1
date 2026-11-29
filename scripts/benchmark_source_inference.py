"""Timing of the folded seed-19 source classifiers, end to end from raw spectra to letters. Inference only.

Run from the project root, one stage at a time, never two stages at once (CPU work disturbs GPU timing):

    PYTHONPATH=src .venv/bin/python scripts/benchmark_source_inference.py gpu   [--gpu 0] [--warm-rounds 2]
    PYTHONPATH=src .venv/bin/python scripts/benchmark_source_inference.py early [--gpu 0]
    PYTHONPATH=src .venv/bin/python scripts/benchmark_source_inference.py cpu   [--threads 16] [--sizes 64 512]
    PYTHONPATH=src .venv/bin/python scripts/benchmark_source_inference.py summary

Models: exports/source_w16_min.keras (44,089 params) and exports/source_w32_min.keras (157,289 params).
Data: the 4,500 validation spectra of split ce1ae4ceb3b1 (the test part is never read). No training.

Protocol (fixed before any timing was seen):
* End to end = p1.multiview_predict.make_multiview_predict_fn(model) (seeds 0, 1, 2, chunk 512, classifier batch
  1024) called on raw (N, 32, 32) spectra; the clock stops when the NumPy letter array is returned, so all GPU work
  is finished (labels are materialized on the host). 4,500 = 8 chunks of 512 + one of 404 per view.
* gpu stage, one process, one GPU, memory growth on: round 0 runs w16 then w32 on all 4,500 images with nothing
  warmed (w16 pays the XLA compilation of the retrieval loop for shapes 512 and 404; w32 then reuses it). Then
  every shape used later is warmed for both models (retrieval 512 + 404, small batches, classifier 1024, 404, 64,
  1) and warm rounds alternate the order (w32 w16, w16 w32, ...). Small batches: 64 images and 1 image, 3
  alternating repeats each, warm. Classifier only: the cached three views (runs/multiview/val-views-seeds-0-1-2.npz)
  through p1.multiview_predict.views_proba, 30 interleaved repeats (A B B A), medians. The cache is shared only
  here, never in end-to-end timings.
* early stage: p1.multiview_predict.make_early_exit_predict_fn(model, chunk=512, batch_size=1024) if present,
  same 4,500 raw spectra, warmed, then alternating rounds; labels compared with the baseline labels of the gpu stage.
* cpu stage: CUDA_VISIBLE_DEVICES="", fixed intra-op threads (default 16), inter-op 2; for each size the first
  call (includes XLA CPU compilation for that shape) and warm repeats, models alternating. Every size <= 512 is one
  retrieval chunk, so a warm n=512 run is the cost of one full chunk; the 4,500-image estimate is
  t(512) * 4500 / 512 (linear in images at the same chunk size) and is labelled as an estimate.
  As run on 2026-11-28: `cpu --sizes 64 512` was stopped after the 64-image calls (one call took ~4.5 min), then
  `cpu --sizes 256 --cpu-repeats 1 --tag n256`; the 4,500 estimate is warm t(n) * 4500 / n from the largest n (256).
* pending stage (untimed): images the early-exit rule sends to view 2, counted on the cached views 0 and 1.
* cpu_parity stage (untimed): CPU vs GPU labels on the first 32 validation images.
Every timed call runs inside p1.locks.timing_exclusive(). Raw repetitions are appended to
runs/source_inference_benchmark/measurements.jsonl as they happen; labels per run go to the same folder.
summary writes results/source-inference-benchmark.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STAGES = ("gpu", "early", "pending", "cpu", "cpu_parity", "summary")
parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=STAGES)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--warm-rounds", type=int, default=2)
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--sizes", type=int, nargs="+", default=[64, 512])
parser.add_argument("--cpu-repeats", type=int, default=2)
parser.add_argument("--tag", default="")
args = parser.parse_args()

if args.stage in ("cpu", "cpu_parity"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
elif args.stage in ("gpu", "early", "pending"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np  # noqa: E402

OUT = Path("runs/source_inference_benchmark")
LOG = OUT / "measurements.jsonl"
RESULT = Path("results/source-inference-benchmark.json")
MODELS = {"w16": "exports/source_w16_min.keras", "w32": "exports/source_w32_min.keras"}
SAVED = {"w16": "runs/multiview/val-pred-w16-19.npy", "w32": "runs/multiview/val-pred-w32-19.npy"}
VIEWS = "runs/multiview/val-views-seeds-0-1-2.npz"
SPLIT = "ce1ae4ceb3b1"


def nvidia_snapshot():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
        return {"gpus": q.strip().splitlines(), "compute_apps": apps.strip().splitlines()}
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}


def loadavg():
    return [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]


def record(row):
    OUT.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": args.stage, "tag": args.tag, **row}
    with LOG.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("snapshot",)}, default=str), flush=True)


if args.stage != "summary":
    import keras  # noqa: E402
    import tensorflow as tf  # noqa: E402

    if args.stage in ("cpu", "cpu_parity"):
        tf.config.threading.set_intra_op_parallelism_threads(args.threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        assert not tf.config.list_physical_devices("GPU")
    else:
        assert len(tf.config.list_physical_devices("GPU")) == 1

    from p1.config import CLASSES  # noqa: E402
    from p1.data import load_data, make_split  # noqa: E402
    from p1.locks import timing_exclusive  # noqa: E402
    from p1.measure import count_params, environment_info  # noqa: E402
    from p1.multiview_predict import make_multiview_predict_fn, views_proba  # noqa: E402

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == SPLIT, split.fingerprint()
    images, truth = X[split.val], letters[split.val]  # truth is only used for accuracy after timing
    assert images.shape == (4500, 32, 32)
    models = {k: keras.models.load_model(p, compile=False) for k, p in MODELS.items()}
    saved = {k: np.asarray(CLASSES)[np.load(p)] for k, p in SAVED.items()}
    env = {**environment_info(), "threads_intra": args.threads if args.stage in ("cpu", "cpu_parity") else None}
    record({"kind": "env", "env": env, "params": {k: count_params(m) for k, m in models.items()},
            "snapshot": nvidia_snapshot(), "loadavg": loadavg()})

    def timed(kind, key, fn, x, **extra):
        """One synchronized call: the result is a host NumPy array, so the device work has finished."""
        snap, load = nvidia_snapshot(), loadavg()
        with timing_exclusive():
            t0 = time.perf_counter()
            out = fn(x)
            seconds = time.perf_counter() - t0
        out = np.asarray(out)
        row = {"kind": kind, "model": key, "n": int(len(x)), "seconds": seconds, "snapshot": snap,
               "loadavg_before": load, **extra}
        if out.dtype.kind == "U" and len(x) == len(images):
            row["disagree_vs_saved"] = int((out != saved[key]).sum())
            row["correct"] = int((out == truth).sum())
        record(row)
        return out, seconds


# ---- GPU baseline ------------------------------------------------------------------------------------------
if args.stage == "gpu":
    fns = {k: make_multiview_predict_fn(m) for k, m in models.items()}
    labels = {}
    # Round 0: nothing warmed. w16 pays retrieval XLA compilation; w32 reuses it (classifier still cold).
    for k in ("w16", "w32"):
        labels[k], _ = timed("e2e_full", k, fns[k], images, round=0,
                             warmth="process-first call" if k == "w16" else "retrieval warm, classifier cold")
        np.save(OUT / f"labels-baseline-{k}-round0.npy", labels[k])
    # Warm every shape used below, for both models.
    for k in ("w16", "w32"):
        fns[k](images[:916])  # retrieval chunks 512 + 404
        for n in (64, 1):
            fns[k](images[:n])
        with np.load(VIEWS) as f:
            v = f["sources"]
        views_proba(models[k], v)  # classifier batches 1024 x4 + 404
    for r in range(1, args.warm_rounds + 1):
        order = ("w32", "w16") if r % 2 else ("w16", "w32")
        for k in order:
            out, _ = timed("e2e_full", k, fns[k], images, round=r, warmth="warm", order=list(order))
            record({"kind": "repeat_check", "model": k, "round": r, "disagree_vs_round0": int((out != labels[k]).sum())})
            np.save(OUT / f"labels-baseline-{k}-round{r}.npy", out)
    for n in (64, 1):
        for r in range(3):
            for k in (("w16", "w32") if r % 2 == 0 else ("w32", "w16")):
                timed("e2e_small", k, fns[k], images[:n], repeat=r, warmth="warm")
    # Classifier only on cached views (shared cache, diagnostics only).
    with np.load(VIEWS) as f:
        views = f["sources"]
    assert views.shape == (3, 4500, 32, 32)
    for k in ("w16", "w32"):
        for _ in range(3):
            views_proba(models[k], views)
    cls = {k: (lambda v, m=models[k]: views_proba(m, v)) for k in models}
    for r in range(30):
        order = ("w16", "w32", "w32", "w16") if r % 2 == 0 else ("w32", "w16", "w16", "w32")
        for k in order:
            timed("classifier_3view_cached", k, cls[k], views, repeat=r, batch_size=1024)
    # Diagnostics from the cache (no timing claims): 3-view labels and single fixed view seed 0.
    from p1.predict import predict_proba  # noqa: E402
    for k, m in models.items():
        p3 = views_proba(m, views)
        p0 = predict_proba(m, views[0])
        top = np.sort(p3, axis=1)
        record({"kind": "diagnostic_cached", "model": k,
                "three_view_cached_disagree_vs_saved": int((np.asarray(CLASSES)[p3.argmax(1)] != saved[k]).sum()),
                "three_view_cached_correct": int((np.asarray(CLASSES)[p3.argmax(1)] == truth).sum()),
                "e2e_disagree_vs_cached_three_view": int((labels[k] != np.asarray(CLASSES)[p3.argmax(1)]).sum()),
                "single_view_seed0_correct": int((np.asarray(CLASSES)[p0.argmax(1)] == truth).sum()),
                "single_view_seed0_disagree_vs_three_view": int((p0.argmax(1) != p3.argmax(1)).sum()),
                "min_top2_margin_three_view": float((top[:, -1] - top[:, -2]).min())})
    record({"kind": "stage_done"})

# ---- early exit --------------------------------------------------------------------------------------------
if args.stage == "early":
    import p1.multiview_predict as mv  # noqa: E402

    if not hasattr(mv, "make_early_exit_predict_fn"):
        raise SystemExit("p1.multiview_predict.make_early_exit_predict_fn is not implemented yet")
    base = {k: np.load(OUT / f"labels-baseline-{k}-round0.npy") for k in models}
    fns = {k: mv.make_early_exit_predict_fn(m, chunk=512, batch_size=1024) for k, m in models.items()}
    stats_fn = getattr(mv, "early_exit_stats", None)
    for k in ("w16", "w32"):
        out, _ = timed("early_full", k, fns[k], images, round=0,
                       warmth="process-first call" if k == "w16" else "retrieval warm, classifier cold")
        np.save(OUT / f"labels-early-{k}-round0.npy", out)
        record({"kind": "early_check", "model": k, "round": 0, "disagree_vs_baseline": int((out != base[k]).sum()),
                "correct": int((out == truth).sum()), "baseline_correct": int((base[k] == truth).sum())})
    # Warm: full shapes already done by round 0 for the whole set; repeat a warm full call per model first.
    for r in range(1, args.warm_rounds + 1):
        order = ("w32", "w16") if r % 2 else ("w16", "w32")
        for k in order:
            out, _ = timed("early_full", k, fns[k], images, round=r, warmth="warm", order=list(order))
            record({"kind": "early_check", "model": k, "round": r,
                    "disagree_vs_baseline": int((out != base[k]).sum()), "correct": int((out == truth).sum())})
    record({"kind": "stage_done"})

# ---- pending count (cached views, no timing): rows the early-exit rule sends to the third view -----------------
if args.stage == "pending":
    from p1.predict import predict_proba  # noqa: E402

    with np.load(VIEWS) as f:
        views = f["sources"]
    guard = 4 * np.finfo(np.float32).eps  # same rule as make_early_exit_predict_fn
    for k, m in models.items():
        scores = predict_proba(m, views[0]).astype(np.float64) + predict_proba(m, views[1])
        two = np.partition(scores, -2, axis=1)[:, -2:]
        pending = two[:, 1] - two[:, 0] <= 1.0 + guard
        record({"kind": "pending_cached", "model": k, "n_pending": int(pending.sum()), "n": int(len(pending)),
                "note": "from the cached views 0 and 1; the raw path recomputes the same views"})
    record({"kind": "stage_done"})

# ---- CPU ---------------------------------------------------------------------------------------------------
if args.stage == "cpu":
    fns = {k: make_multiview_predict_fn(m) for k, m in models.items()}
    for n in sorted(args.sizes):
        assert n <= 512, "sizes above one chunk would mix chunk shapes"
        for k in ("w16", "w32"):
            timed("cpu_e2e", k, fns[k], images[:n], repeat=0, warmth="first call at this shape",
                  threads=args.threads)
        for r in range(1, args.cpu_repeats + 1):
            for k in (("w32", "w16") if r % 2 else ("w16", "w32")):
                timed("cpu_e2e", k, fns[k], images[:n], repeat=r, warmth="warm", threads=args.threads)
    record({"kind": "stage_done"})

# ---- CPU vs GPU label agreement on a small prefix (untimed) ---------------------------------------------------
if args.stage == "cpu_parity":
    n = 32
    for k, m in models.items():
        gpu_labels = np.load(OUT / f"labels-baseline-{k}-round0.npy")[:n]
        cpu_labels = make_multiview_predict_fn(m)(images[:n])
        np.save(OUT / f"labels-cpu-{k}-first{n}.npy", cpu_labels)
        record({"kind": "cpu_parity", "model": k, "n": n, "label_disagreements_vs_gpu": int((cpu_labels != gpu_labels).sum()),
                "note": "labels only; CPU and GPU probabilities and sources were not compared bitwise"})
    record({"kind": "stage_done"})

# ---- summary -----------------------------------------------------------------------------------------------
if args.stage == "summary":
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]

    def med(xs):
        return float(np.median(xs)) if xs else None

    def pick(kind, model, **match):
        return [r for r in rows if r.get("kind") == kind and r.get("model") == model
                and all(r.get(a) == b for a, b in match.items())]

    s = {"protocol": __doc__, "models": MODELS, "split": SPLIT, "n_val": 4500, "gpu": {}, "cpu": {}, "early": {}}
    envs = [r for r in rows if r["kind"] == "env"]
    s["environments"] = {r["stage"]: {**r["env"], "params": r["params"]} for r in envs}
    for k in MODELS:
        full = pick("e2e_full", k)
        cold = [r for r in full if r["round"] == 0]
        warm = [r for r in full if r["warmth"] == "warm"]
        g = {"round0": [{"seconds": r["seconds"], "warmth": r["warmth"]} for r in cold],
             "warm_full_seconds": [r["seconds"] for r in warm], "warm_full_median_s": med([r["seconds"] for r in warm]),
             "disagree_vs_saved": sorted({r["disagree_vs_saved"] for r in full}),
             "correct": sorted({r["correct"] for r in full})}
        for n in (64, 1):
            xs = [r["seconds"] for r in pick("e2e_small", k, n=n)]
            g[f"small_n{n}_seconds"] = xs
            g[f"small_n{n}_median_s"] = med(xs)
        xs = [r["seconds"] for r in pick("classifier_3view_cached", k)]
        g["classifier_3view_cached_ms"] = [1e3 * x for x in xs]
        g["classifier_3view_cached_median_ms"] = 1e3 * med(xs) if xs else None
        pend = pick("pending_cached", k)
        g["early_exit_pending_cached"] = pend[-1]["n_pending"] if pend else None
        diag = pick("diagnostic_cached", k)
        g["diagnostic_cached"] = diag[-1] if diag else None
        s["gpu"][k] = g
        e = pick("early_full", k)
        checks = pick("early_check", k)
        if e:
            ew = [r["seconds"] for r in e if r["warmth"] == "warm"]
            s["early"][k] = {"round0": [{"seconds": r["seconds"], "warmth": r["warmth"]} for r in e if r["round"] == 0],
                             "warm_full_seconds": ew, "warm_full_median_s": med(ew),
                             "disagree_vs_baseline": sorted({r["disagree_vs_baseline"] for r in checks}),
                             "correct": sorted({r["correct"] for r in checks}),
                             "speedup_vs_baseline_warm_median": (g["warm_full_median_s"] / med(ew)) if ew else None}
        c = {}
        for r in pick("cpu_e2e", k):
            key = f"n{r['n']}_t{r['threads']}"
            c.setdefault(key, {"n": r["n"], "threads": r["threads"], "first_call_s": None, "warm_s": []})
            if r["warmth"] == "warm":
                c[key]["warm_s"].append(r["seconds"])
            else:
                c[key]["first_call_s"] = r["seconds"]
        for key, v in c.items():
            v["warm_median_s"] = med(v["warm_s"])
            if v["warm_median_s"]:
                v["per_image_ms"] = 1e3 * v["warm_median_s"] / v["n"]
                v["estimate_4500_s"] = v["warm_median_s"] * 4500 / v["n"]
                v["estimate_note"] = (f"ESTIMATE, not measured: warm t({v['n']}) x 4500/{v['n']}, linear in images; "
                                      "a real 4,500-image call uses retrieval chunks of 512 (8 x 512 + 404)")
        par = pick("cpu_parity", k)
        s["cpu"][k] = {"sizes": c, "parity": par[-1] if par else None}
        if c:
            largest = max(c.values(), key=lambda v: v["n"])
            s["cpu"][k]["primary_estimate_4500_s"] = largest.get("estimate_4500_s")
            s["cpu"][k]["primary_estimate_from_n"] = largest["n"]
    # nvidia-smi compute processes seen just before each timed call, with the timed kinds they preceded.
    seen = {}
    for r in rows:
        if "seconds" in r and r.get("snapshot", {}).get("compute_apps"):
            seen.setdefault("; ".join(r["snapshot"]["compute_apps"]), set()).add(f"{r['kind']} {r['model']}")
    s["gpu_processes_seen_before_timed_calls"] = {k: sorted(v) for k, v in seen.items()}
    RESULT.write_text(json.dumps(s, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k != "protocol"}, indent=1, default=str))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from source_inference_benchmark_report import render  # noqa: E402
    Path("results/source-inference-benchmark.html").write_text(render(s))
    print("wrote results/source-inference-benchmark.json and .html")
