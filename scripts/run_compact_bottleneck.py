"""Compact single model (<= 100k total parameters): cnn_bottleneck, trained exactly like the incumbent final model.

Every setting except the model comes from exports/final_model.json (read only): the junk-cleaned training split
(split seed 19), source-domain augmentation, label smoothing 0.05, 100 full epochs of cosine decay
(p1.runner.PROTOCOL), seeds 19, 20, 21, from scratch. Runs go through p1.runner, so they are logged in
results/runs.jsonl with validation accuracy on all 4,500 images and on the non-junk subset. The hold-out test split
is never read.

    # CPU only, no training, nothing logged: contract, parameter count, save/reload
    PYTHONPATH=src .venv/bin/python scripts/run_compact_bottleneck.py check

    # wait until GPU 0 has no compute process (and --after-pid has exited), then the three seeds one after
    # another on GPU 0, then export seed 19 and write the summary
    PYTHONPATH=src .venv/bin/python scripts/run_compact_bottleneck.py all

    PYTHONPATH=src .venv/bin/python scripts/run_compact_bottleneck.py export      # seed-19 inference-only file
    PYTHONPATH=src .venv/bin/python scripts/run_compact_bottleneck.py summary     # results/compact-bottleneck.json
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODEL, MODEL_ARGS = "cnn_bottleneck", {"width": 32, "reduce": 32}
SEEDS = (19, 20, 21)
GPU = 0
# The incumbent's three historical runs (cnn_base w32, same protocol), by seed.
INCUMBENT_RUNS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
                  21: "20261120-172956_cnn_base_3b2c2f83"}
EXPORT_FILE = "s4043097_project1_model_compact.keras"
SUMMARY_FILE = ROOT / "results" / "compact-bottleneck.json"
PARAM_LIMIT = 100_000


def incumbent():
    final = json.loads((ROOT / "exports" / "final_model.json").read_text())
    assert final["model"] == "cnn_base" and final["epochs"] == 100 and final["schedule"] == "cosine"
    return {"augment": final["augment"], "label_smoothing": final["label_smoothing"]}


def configs(seeds=SEEDS):
    from p1.runner import PROTOCOL, ExperimentConfig

    return [ExperimentConfig(MODEL, dict(MODEL_ARGS), seed=s, **PROTOCOL, **incumbent(),
                             tags=["compact:le100k", "novel:2026-11-28"],
                             notes="cnn_base w32 stages 1-2 unchanged, stage 3 a residual 1x1/3x3 bottleneck; "
                                   "incumbent augmentation and label smoothing")
            for s in seeds]


def check():
    """CPU only: contract, parameter budget, save/reload identity. No training, nothing logged."""
    from p1.config import select_gpu

    select_gpu(None)
    import keras
    import numpy as np

    from p1.measure import count_macs, count_params
    from p1.models import build_model

    model = build_model(MODEL, **MODEL_ARGS)
    params = count_params(model)
    print(model.name, params, "MACs", count_macs(model))
    assert params["params_total"] <= PARAM_LIMIT, params
    x = np.random.default_rng(0).random((64, 32, 32), dtype=np.float32)
    p = model.predict(x, verbose=0)
    assert p.shape == (64, 9) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.keras"
        model.save(path)
        again = keras.models.load_model(path, compile=False)  # safe_mode default: built-in layers only
        assert np.array_equal(again.predict(x, verbose=0), p), "reload changed predictions"
    for cfg in configs():
        print(" ", cfg.config_hash(), cfg.seed, cfg.model_args, cfg.augment, cfg.label_smoothing, cfg.epochs,
              cfg.schedule, "junk_threshold", cfg.junk_threshold)
    print("check OK")


def gpu_busy(gpu=GPU):
    """PIDs of compute processes on GPU `gpu` (nvidia-smi index)."""
    bus = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return [line.split(",")[1].strip() for line in apps if line.split(",")[0].strip() == bus]


def wait_for_gpu(after_pids, poll=30):
    """Block until every pid in after_pids has exited and GPU 0 has had no compute process for two polls."""
    clear = 0
    while clear < 2:
        alive = [p for p in after_pids if Path(f"/proc/{p}").exists()]
        busy = gpu_busy()
        clear = clear + 1 if not alive and not busy else 0
        if clear < 2:
            print(time.strftime("%H:%M:%S"), "waiting: pids alive", alive, "GPU", GPU, "processes", busy, flush=True)
            time.sleep(poll)
    print(time.strftime("%H:%M:%S"), f"GPU {GPU} free", flush=True)


def run(after_pids):
    from p1.parallel import run_parallel

    wait_for_gpu(after_pids)
    codes = run_parallel(configs(), gpus=(GPU,))  # one worker on GPU 0: the seeds run one after another
    print("worker exit codes:", codes, flush=True)
    if max(codes.values(), default=0):
        sys.exit(1)


def logged_runs():
    from p1.runner import find_run, prepare_data

    data = prepare_data()
    rows = {cfg.seed: find_run(cfg, data) for cfg in configs()}
    missing = [s for s, r in rows.items() if r is None]
    if missing:
        sys.exit(f"seeds not logged yet: {missing}")
    return data, rows


CELL2_CHECK = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[3]; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np

model = keras.models.load_model(sys.argv[1], compile=False)

def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    images = np.asarray(X32x32, dtype=np.float32)
    classes = np.array(list("abcdefghk"))
    if len(images) == 0:
        return classes[:0]
    batches = [model.predict_on_batch(images[i:i + 1024]).argmax(axis=1) for i in range(0, len(images), 1024)]
    return classes[np.concatenate(batches)]

d = np.load(sys.argv[2])
pred = predict_fn(d["X"])
logged = np.array(list("abcdefghk"))[d["logged"]]
trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
print(json.dumps({"device": "gpu" if sys.argv[3] else "cpu",
                  "val_correct_reloaded": int((pred == d["y"]).sum()),
                  "val_acc_reloaded": float((pred == d["y"]).mean()),
                  "n_disagree_with_logged": int((pred != logged).sum()),
                  "params_trainable": trainable, "params_total": int(model.count_params()),
                  "has_optimizer": getattr(model, "optimizer", None) is not None, "keras": keras.__version__}))
'''


def export():
    """Seed 19 -> exports/<EXPORT_FILE> without optimizer state; reload in a fresh keras-only process on GPU 0."""
    from p1.config import select_gpu

    select_gpu(None)  # this process only copies weights
    import keras
    import numpy as np

    from p1.config import CLASSES
    from p1.runner import runs_dir

    data, rows = logged_runs()
    row = rows[19]
    src = runs_dir() / row["run_id"]
    dst = ROOT / "exports" / EXPORT_FILE
    trained = keras.models.load_model(src / "model.keras", compile=False)
    trained.save(dst)  # compile=False load + save: weights unchanged, no optimizer, loss or metrics
    va = data.split.val
    checks = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copyfile(dst, folder / EXPORT_FILE)
        np.savez(folder / "val.npz", X=data.X[va], y=np.asarray(CLASSES)[data.y[va]],
                 logged=np.load(src / "val_pred.npy"))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # the check must not see p1
        for device in (str(GPU), ""):
            out = subprocess.run([sys.executable, "-c", CELL2_CHECK, EXPORT_FILE, "val.npz", device], cwd=folder,
                                 env=env, capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr[-3000:])
            result = json.loads(out.stdout.strip().splitlines()[-1])
            checks[result["device"]] = result
    record = {"file": EXPORT_FILE, "run_id": row["run_id"], "seed": 19, "model": MODEL, "model_args": MODEL_ARGS,
              "size_mb": round(dst.stat().st_size / 1e6, 3), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256((src / "model.keras").read_bytes()).hexdigest(), "check": checks}
    print(json.dumps(record, indent=1))
    return record


def _paired(new_ok, old_ok):
    """Paired difference new - old on the same images: counts and a 95% Wald interval for the accuracy gap."""
    import numpy as np

    n = len(new_ok)
    b, c = int((new_ok & ~old_ok).sum()), int((~new_ok & old_ok).sum())
    diff = (b - c) / n
    se = np.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return {"n": n, "new_only_correct": b, "old_only_correct": c, "diff_pp": 100 * diff,
            "ci95_pp": [100 * (diff - 1.96 * se), 100 * (diff + 1.96 * se)]}


def summary(export_record=None):
    from p1.config import select_gpu

    select_gpu(None)
    import numpy as np

    from p1.runner import runs_dir

    data, rows = logged_runs()
    y = data.y[data.split.val]
    clean = ~data.val_junk_flags()
    hist_rows = {json.loads(l)["run_id"]: json.loads(l) for l in (ROOT / "results" / "runs.jsonl").read_text()
                 .splitlines() if l.strip() and json.loads(l)["run_id"] in INCUMBENT_RUNS.values()}
    per_seed, d_all = {}, []
    for seed in SEEDS:
        row = rows[seed]
        new = np.load(runs_dir() / row["run_id"] / "val_pred.npy")
        old = np.load(runs_dir() / INCUMBENT_RUNS[seed] / "val_pred.npy")
        new_ok, old_ok = new == y, old == y
        assert abs(old_ok.mean() - hist_rows[INCUMBENT_RUNS[seed]]["val"]["acc_all"]) < 1e-9
        assert abs(new_ok.mean() - row["val"]["acc_all"]) < 1e-9
        d_all.append(new_ok.astype(int) - old_ok.astype(int))
        per_seed[seed] = {
            "run_id": row["run_id"], "incumbent_run_id": INCUMBENT_RUNS[seed],
            "acc_all": row["val"]["acc_all"], "acc_nonjunk": row["val"]["acc_nonjunk"],
            "incumbent_acc_all": float(old_ok.mean()), "incumbent_acc_nonjunk": float(old_ok[clean].mean()),
            "correct": int(new_ok.sum()), "incumbent_correct": int(old_ok.sum()),
            "prediction_disagreements": int((new != old).sum()),
            "prediction_disagreements_nonjunk": int((new != old)[clean].sum()),
            "paired_all": _paired(new_ok, old_ok), "paired_nonjunk": _paired(new_ok[clean], old_ok[clean]),
            "epochs_run": row["epochs_run"], "train_seconds": row["train_seconds"],
            "gpu_ms_4500": row["timing_gpu"]["total_ms_median"], "reload_ok": row["reload_ok"],
        }
    # Seed-averaged paired gap, with a 95% bootstrap interval that resamples validation images (the unit of
    # uncertainty) and keeps each image's three seed pairs together.
    d = np.stack(d_all)  # (3 seeds, 4500 images): +1 new right / old wrong, -1 the reverse
    rng = np.random.default_rng(0)
    pooled = {}
    for name, mask in (("all", np.ones(len(y), bool)), ("nonjunk", clean)):
        per_image = d[:, mask].mean(axis=0)
        values, counts = np.unique(per_image, return_counts=True)
        sampled_counts = rng.multinomial(len(per_image), counts / len(per_image), size=20000)
        boot = (sampled_counts @ values) / len(per_image)
        pooled[name] = {"diff_pp": 100 * float(per_image.mean()),
                        "ci95_pp": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
                        "n_images": int(mask.sum())}
    first = rows[19]
    out = {
        "model": MODEL, "model_args": MODEL_ARGS,
        "params_trainable": first["params_trainable"], "params_non_trainable": first["params_non_trainable"],
        "params_total": first["params_total"], "macs": first["macs"],
        "incumbent_params_trainable": 157609, "incumbent_params_total": 158249,
        "protocol": {k: first[k] for k in ("epochs", "schedule", "batch_size", "learning_rate", "weight_decay",
                                            "label_smoothing", "augment", "junk_threshold", "split")},
        "mean_acc_all": float(np.mean([s["acc_all"] for s in per_seed.values()])),
        "mean_acc_nonjunk": float(np.mean([s["acc_nonjunk"] for s in per_seed.values()])),
        "incumbent_mean_acc_all": float(np.mean([s["incumbent_acc_all"] for s in per_seed.values()])),
        "incumbent_mean_acc_nonjunk": float(np.mean([s["incumbent_acc_nonjunk"] for s in per_seed.values()])),
        "paired_seed_mean": pooled, "per_seed": per_seed,
        "note": "validation split only (4,500 images); the hold-out test split was not read. Training and the "
                "logged accuracies ran on GPU 0 (RTX A6000).",
    }
    if export_record:
        out["export"] = export_record
    elif SUMMARY_FILE.exists():
        out["export"] = json.loads(SUMMARY_FILE.read_text()).get("export")
    SUMMARY_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))
    for seed, s in per_seed.items():
        print(seed, f"{s['acc_all']:.2%} / {s['acc_nonjunk']:.2%} vs {s['incumbent_acc_all']:.2%} / "
                    f"{s['incumbent_acc_nonjunk']:.2%}; disagreements {s['prediction_disagreements']}; "
                    f"paired {s['paired_all']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "run", "export", "summary", "all"])
    parser.add_argument("--after-pid", type=int, nargs="*", default=[], help="wait for these processes to exit")
    args = parser.parse_args()
    if args.step == "check":
        check()
    elif args.step == "run":
        run(args.after_pid)
    elif args.step in ("export", "summary"):
        # separate processes so each can choose its own devices before TensorFlow loads
        if args.step == "export":
            record = export()
            SUMMARY_FILE.parent.mkdir(exist_ok=True)
            existing = json.loads(SUMMARY_FILE.read_text()) if SUMMARY_FILE.exists() else {}
            SUMMARY_FILE.write_text(json.dumps({**existing, "export": record}, indent=1) + "\n")
        else:
            summary()
    else:
        run(args.after_pid)
        me = [sys.executable, str(Path(__file__).resolve())]
        subprocess.run(me + ["export"], check=True)
        subprocess.run(me + ["summary"], check=True)


if __name__ == "__main__":
    main()
