"""Asymmetric convolution blocks (structural reparameterisation) in cnn_base w32, trained like the incumbent.

The candidate (p1.models.cnn_acb) trains 1x3 and 3x1 Conv+BN branches next to the 3x3 Conv+BN in blocks 4 and 5
(the last two of five convolution blocks), summed before the single ReLU. At inference every BN folds into its
branch and the branch kernels pad into one 3x3 kernel, so the deployed file has exactly the graph of the folded
incumbent (exports/s4043097_project1_model_fused.keras, 157,289 parameters) and takes the raw spectrum.

Every training setting comes from exports/final_model.json (read only): junk-cleaned training part of the
70/15/15 split (fingerprint ce1ae4ceb3b1), source-domain augmentation from the cached sources, label smoothing
0.05, AdamW, batch 128, exactly 100 epochs of cosine decay (p1.runner.PROTOCOL), final weights, seeds 19, 20, 21.
Runs go through p1.runner and are logged in results/runs.jsonl. Only the 4,500 validation images are scored;
holdout images are excluded from training, selection and model evaluation.

    PY=/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python
    PYTHONPATH=src $PY scripts/run_acb_reparam.py check     # CPU, no training: counts, fold exactness, graph
    PYTHONPATH=src $PY scripts/run_acb_reparam.py run       # three seeds on GPUs 0 and 1
    PYTHONPATH=src $PY scripts/run_acb_reparam.py export    # fold seed 19 -> exports/, reload parity GPU + CPU
    PYTHONPATH=src $PY scripts/run_acb_reparam.py timing    # warm Cell 2 timing on GPU 0, interleaved
    PYTHONPATH=src $PY scripts/run_acb_reparam.py summary   # results/acb-reparam-validation.json
    PYTHONPATH=src $PY scripts/run_acb_reparam.py report    # results/acb-reparam-validation.html
"""

import argparse
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MODEL, MODEL_ARGS = "cnn_acb", {"width": 32}
SEEDS = (19, 20, 21)
GPUS = (0, 1)
INCUMBENT_RUNS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
                  21: "20261120-172956_cnn_base_3b2c2f83"}
SUBMISSION_FILE = ROOT / "exports" / "s4043097_project1_model.keras"
FUSED_FILE = ROOT / "exports" / "s4043097_project1_model_fused.keras"  # the folded incumbent, the graph template
EXPORT_FILE = "cnn_acb_w32_folded_seed19.keras"
SPLIT_FINGERPRINT = "ce1ae4ceb3b1"
JSON_FILE = ROOT / "results" / "acb-reparam-validation.json"
HTML_FILE = ROOT / "results" / "acb-reparam-validation.html"
FOLDED_PARAMS = 157_289


def incumbent():
    final = json.loads((ROOT / "exports" / "final_model.json").read_text())
    assert final["model"] == "cnn_base" and final["model_args"] == {"width": 32}
    assert final["epochs"] == 100 and final["schedule"] == "cosine" and final["split"] == SPLIT_FINGERPRINT
    return {"augment": final["augment"], "label_smoothing": final["label_smoothing"]}


def configs(seeds=SEEDS):
    from p1.runner import PROTOCOL, ExperimentConfig

    return [ExperimentConfig(MODEL, dict(MODEL_ARGS), seed=s, **PROTOCOL, **incumbent(),
                             tags=["reparam:acb", "novel:2026-11-28"],
                             notes="cnn_base w32 with 1x3 + 3x1 Conv+BN branches beside the 3x3 in blocks 4-5 "
                                   "(ACNet), folded to plain 3x3 at inference; incumbent augmentation and smoothing")
            for s in seeds]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(update):
    existing = json.loads(JSON_FILE.read_text()) if JSON_FILE.exists() else {}
    JSON_FILE.write_text(json.dumps({**existing, **update}, indent=1) + "\n")


def check():
    """CPU, no training: parameter counts, exact fold on randomised BN statistics, graph equal to the template."""
    from p1.config import select_gpu

    select_gpu(None)
    import keras
    import numpy as np

    from p1.measure import count_params
    from p1.models import build_model
    from p1.models.cnn_acb import fold_cnn_acb

    model = build_model(MODEL, **MODEL_ARGS)
    params = count_params(model)
    print(model.name, params)
    assert params == {"params_trainable": 232_105, "params_non_trainable": 1_408, "params_total": 233_513}, params
    rng = np.random.default_rng(0)
    for layer in model.layers:  # non-trivial BN statistics so the fold is actually exercised
        if isinstance(layer, keras.layers.BatchNormalization):
            n = layer.gamma.shape[0]
            layer.set_weights([rng.uniform(0.5, 1.5, n), rng.normal(0, 0.2, n), rng.normal(0, 0.2, n),
                               rng.uniform(0.5, 2.0, n)])
    template = keras.models.load_model(FUSED_FILE, compile=False)
    folded = fold_cnn_acb(model, template)
    assert folded.count_params() == FOLDED_PARAMS == template.count_params()
    x = rng.random((256, 32, 32), dtype=np.float32)
    p_train, p_fold = model.predict_on_batch(x), folded.predict_on_batch(x)
    print("fold max |dp|", float(np.abs(p_train - p_fold).max()), "argmax equal", (p_train.argmax(1) == p_fold.argmax(1)).all())
    assert np.abs(p_train - p_fold).max() < 1e-4
    assert graph_equal(folded, template)
    for cfg in configs():
        print(" ", cfg.config_hash(), cfg.seed, cfg.model_args, cfg.augment, cfg.label_smoothing, cfg.epochs,
              cfg.schedule, cfg.batch_size, cfg.learning_rate, cfg.weight_decay, "junk", cfg.junk_threshold)
    print("check OK")


def graph_equal(a, b):
    """Same layers, order, types, configs (names aside) and weight shapes."""
    def strip(model):
        cfg = model.get_config()
        layers_ = []
        for layer in cfg["layers"]:
            layer = json.loads(json.dumps(layer))
            layer.pop("name", None)
            layer["config"].pop("name", None)
            layer.pop("inbound_nodes", None)
            layers_.append(layer)
        return layers_, [type(l).__name__ for l in model.layers], [tuple(w.shape) for w in model.weights]
    return strip(a) == strip(b)


def run():
    from p1.parallel import run_parallel

    codes = run_parallel(configs(), gpus=GPUS)
    print("worker exit codes:", codes, flush=True)
    if max(codes.values(), default=0):
        sys.exit(1)


def logged_runs():
    from p1.runner import find_run, prepare_data

    data = prepare_data()
    assert data.split.fingerprint() == SPLIT_FINGERPRINT
    rows = {cfg.seed: find_run(cfg, data) for cfg in configs()}
    missing = [s for s, r in rows.items() if r is None]
    if missing:
        sys.exit(f"seeds not logged yet: {missing}")
    return data, rows


# Cell 2 exactly (batch 128), in a fresh process with keras only (no p1 on the path).
CELL2_CHECK = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[3]; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import numpy as np

CLASSES = np.array(list("abcdefghk"))
model = keras.models.load_model(sys.argv[1], compile=False)

def predict_fn(X32x32):
    images = np.asarray(X32x32, dtype=np.float32)
    if len(images) == 0:
        return CLASSES[:0]
    batches = [model.predict_on_batch(images[i:i + 128]).argmax(axis=1) for i in range(0, len(images), 128)]
    return CLASSES[np.concatenate(batches)]

d = np.load(sys.argv[2])
pred = predict_fn(d["X"])
prob = np.concatenate([model.predict_on_batch(d["X"][i:i + 128]) for i in range(0, len(d["X"]), 128)])
logged = CLASSES[d["logged"]]
# The unfolded training model, reloaded on the same device: separates folding error from device rounding.
train = keras.models.load_model(sys.argv[4], compile=False)
p_unf = np.concatenate([train.predict_on_batch(d["X"][i:i + 128]) for i in range(0, len(d["X"]), 128)])
top2 = np.sort(p_unf, axis=1)[:, -2:]
moved = np.where(pred != logged)[0]
print(json.dumps({"device": "gpu" if sys.argv[3] else "cpu",
                  "val_correct_reloaded": int((pred == d["y"]).sum()),
                  "val_acc_reloaded": float((pred == d["y"]).mean()),
                  "n_disagree_folded_vs_unfolded_same_device": int((prob.argmax(1) != p_unf.argmax(1)).sum()),
                  "max_abs_prob_diff_folded_vs_unfolded_same_device": float(np.abs(prob - p_unf).max()),
                  "n_disagree_folded_vs_logged": int((pred != logged).sum()),
                  "n_disagree_unfolded_reloaded_vs_logged": int((CLASSES[p_unf.argmax(1)] != logged).sum()),
                  "unfolded_top2_margin_where_folded_differs_from_logged": [float(top2[i, 1] - top2[i, 0]) for i in moved],
                  "val_correct_unfolded_reloaded": int((CLASSES[p_unf.argmax(1)] == d["y"]).sum()),
                  "empty_input_shape": list(predict_fn(np.zeros((0, 32, 32), np.float32)).shape),
                  "params_total": int(model.count_params()),
                  "layer_types": sorted({type(l).__name__ for l in model.layers}),
                  "has_optimizer": getattr(model, "optimizer", None) is not None, "keras": keras.__version__}))
'''


def export():
    """Fold seed 19 onto the folded-incumbent graph, save to exports/, reload in fresh keras-only processes."""
    from p1.config import select_gpu

    select_gpu(None)  # folding is exact arithmetic on CPU; the reload checks below use GPU 0 and CPU
    import keras
    import numpy as np

    from p1.config import CLASSES
    from p1.measure import count_params
    from p1.models.cnn_acb import fold_cnn_acb
    from p1.runner import runs_dir

    protected = {p: _sha(p) for p in (SUBMISSION_FILE, FUSED_FILE)}
    data, rows = logged_runs()
    row = rows[19]
    src = runs_dir() / row["run_id"] / "model.keras"
    trained = keras.models.load_model(src, compile=False)
    template = keras.models.load_model(FUSED_FILE, compile=False)
    folded = fold_cnn_acb(trained, template)
    dst = ROOT / "exports" / EXPORT_FILE
    folded.save(dst)
    reloaded = keras.models.load_model(dst, compile=False)
    assert graph_equal(reloaded, template), "folded graph differs from the folded incumbent"
    va = data.split.val
    X = data.X[va]
    checks = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copyfile(dst, folder / EXPORT_FILE)
        np.savez(folder / "val.npz", X=X, y=np.asarray(CLASSES)[data.y[va]],
                 logged=np.load(runs_dir() / row["run_id"] / "val_pred.npy"))
        shutil.copyfile(src, folder / "training_model.keras")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES")}
        for device in ("0", ""):
            out = subprocess.run([sys.executable, "-c", CELL2_CHECK, EXPORT_FILE, "val.npz", device,
                                  "training_model.keras"], cwd=folder,
                                 env=env, capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr[-3000:])
            result = json.loads(out.stdout.strip().splitlines()[-1])
            checks[result["device"]] = result
    assert {p: _sha(p) for p in protected} == protected, "submission or folded incumbent changed"
    record = {"file": f"exports/{EXPORT_FILE}", "run_id": row["run_id"], "seed": 19,
              "size_mb": round(dst.stat().st_size / 1e6, 3), "sha256": _sha(dst),
              "training_model_sha256": _sha(src),
              "params_training_model": count_params(trained), "params_deployed": int(reloaded.count_params()),
              "folded_incumbent_params": int(template.count_params()),
              "graph_identical_to_folded_incumbent": True,
              "layer_types_deployed": sorted({type(l).__name__ for l in reloaded.layers}),
              "n_layers_deployed": len(reloaded.layers), "n_layers_folded_incumbent": len(template.layers),
              "logged_val_correct_training_process": int(row["val"]["acc_all"] * len(va) + 0.5),
              "logged_predictions_note": "logged predictions come from the training process (GPU, 1,024-image "
                                         "batches) before saving; reloads recompute them",
              "reload_check_cell2_batch128": checks,
              "submission_files_unchanged": {str(p.relative_to(ROOT)): h for p, h in protected.items()}}
    print(json.dumps(record, indent=1))
    _write_json({"export": record})


TIMING = r'''
import json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import numpy as np
import tensorflow as tf

CLASSES = np.array(list("abcdefghk"))
files = json.loads(sys.argv[1]); rounds = int(sys.argv[3])
X = np.load(sys.argv[2])["X"]
models = {k: keras.models.load_model(v, compile=False) for k, v in files.items()}

def cell2(model):
    def predict_fn(X32x32):
        images = np.asarray(X32x32, dtype=np.float32)
        if len(images) == 0:
            return CLASSES[:0]
        batches = [model.predict_on_batch(images[i:i + 128]).argmax(axis=1) for i in range(0, len(images), 128)]
        return CLASSES[np.concatenate(batches)]
    return predict_fn

fns = {k: cell2(m) for k, m in models.items()}
batch = X[:128]
workloads = {"cell2_predict_fn_4500": lambda k: fns[k](X),
             "one_batch_128": lambda k: models[k].predict_on_batch(batch).argmax(axis=1)}
for w in workloads.values():
    for k in models:
        for _ in range(10):
            w(k)
names = list(models)
times = {w: {k: [] for k in names} for w in workloads}
for r in range(rounds):
    order = names[r % len(names):] + names[:r % len(names)]  # rotate which model leads each round
    for w, run in workloads.items():
        for k in order + order[::-1]:
            t0 = time.perf_counter(); run(k); times[w][k].append((time.perf_counter() - t0) * 1e3)
out = {}
for w in workloads:
    out[w] = {}
    for k in names:
        a = np.asarray(times[w][k])
        out[w][k] = {"median_ms": float(np.median(a)), "p25_ms": float(np.percentile(a, 25)),
                     "p75_ms": float(np.percentile(a, 75)), "min_ms": float(a.min()), "n": int(len(a))}
print(json.dumps({"timing": out, "gpu": tf.config.experimental.get_device_details(
    tf.config.list_physical_devices("GPU")[0]).get("device_name"), "tensorflow": tf.__version__,
    "keras": keras.__version__}))
'''


def timing(rounds=60):
    """Warm end-to-end Cell 2 predict_fn (batch 128) on GPU 0, one process, interleaved rounds."""
    from p1.config import select_gpu

    select_gpu(None)
    import numpy as np

    from p1.runner import prepare_data

    data = prepare_data()
    assert data.split.fingerprint() == SPLIT_FINGERPRINT
    files = {"candidate_folded": str(ROOT / "exports" / EXPORT_FILE), "incumbent_folded": str(FUSED_FILE),
             "incumbent_submitted": str(SUBMISSION_FILE)}
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "val.npz", X=data.X[data.split.val])
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        out = subprocess.run([sys.executable, "-c", TIMING, json.dumps(files), str(Path(folder) / "val.npz"),
                              str(rounds)], env=env, capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr[-3000:])
    result = json.loads(out.stdout.strip().splitlines()[-1])
    result["protocol"] = {"device": "GPU 0 (one process, CUDA_VISIBLE_DEVICES=0)", "images": "4,500 validation",
                          "warmup_calls_per_model_and_workload": 10, "rounds": rounds,
                          "order": "each round A B C C B A, leading model rotated every round",
                          "cell2_predict_fn_4500": "Cell 2's predict_fn as submitted: predict_on_batch over 128-image "
                                                   "batches, argmax, letters",
                          "one_batch_128": "one predict_on_batch of 128 images plus argmax"}
    print(json.dumps(result, indent=1))
    _write_json({"timing_gpu": result})


def _paired(new_ok, old_ok):
    import numpy as np

    n = len(new_ok)
    b, c = int((new_ok & ~old_ok).sum()), int((~new_ok & old_ok).sum())
    diff = (b - c) / n
    se = np.sqrt(max(b + c - (b - c) ** 2 / n, 0)) / n
    return {"n": n, "new_only_correct": b, "old_only_correct": c, "diff_pp": 100 * diff,
            "ci95_pp": [100 * (diff - 1.96 * se), 100 * (diff + 1.96 * se)]}


def summary():
    from p1.config import select_gpu

    select_gpu(None)
    import numpy as np

    from p1.runner import runs_dir

    data, rows = logged_runs()
    y = data.y[data.split.val]
    clean = ~data.val_junk_flags()
    all_rows = [json.loads(l) for l in (ROOT / "results" / "runs.jsonl").read_text().splitlines() if l.strip()]
    hist = {r["run_id"]: r for r in all_rows if r["run_id"] in INCUMBENT_RUNS.values()}
    per_seed, d_all = {}, []
    for seed in SEEDS:
        row, inc = rows[seed], hist[INCUMBENT_RUNS[seed]]
        for key in ("epochs", "schedule", "batch_size", "learning_rate", "weight_decay", "label_smoothing",
                    "augment", "junk_threshold", "split", "split_seed", "n_train", "seed", "deterministic"):
            assert row[key] == inc[key], (key, row[key], inc[key])  # identical protocol, model aside
        assert row["epochs_run"] == 100
        new = np.load(runs_dir() / row["run_id"] / "val_pred.npy")
        old = np.load(runs_dir() / INCUMBENT_RUNS[seed] / "val_pred.npy")
        new_ok, old_ok = new == y, old == y
        assert abs(old_ok.mean() - inc["val"]["acc_all"]) < 1e-9 and abs(new_ok.mean() - row["val"]["acc_all"]) < 1e-9
        d_all.append(new_ok.astype(int) - old_ok.astype(int))
        per_seed[seed] = {
            "run_id": row["run_id"], "incumbent_run_id": INCUMBENT_RUNS[seed],
            "acc_all": row["val"]["acc_all"], "acc_nonjunk": row["val"]["acc_nonjunk"],
            "incumbent_acc_all": inc["val"]["acc_all"], "incumbent_acc_nonjunk": inc["val"]["acc_nonjunk"],
            "correct": int(new_ok.sum()), "incumbent_correct": int(old_ok.sum()),
            "correct_nonjunk": int(new_ok[clean].sum()), "incumbent_correct_nonjunk": int(old_ok[clean].sum()),
            "prediction_disagreements": int((new != old).sum()),
            "paired_all": _paired(new_ok, old_ok), "paired_nonjunk": _paired(new_ok[clean], old_ok[clean]),
            "epochs_run": row["epochs_run"], "train_seconds": row["train_seconds"],
            "incumbent_train_seconds": inc["train_seconds"], "reload_ok": row["reload_ok"],
        }
    d = np.stack(d_all)
    rng = np.random.default_rng(0)
    pooled = {}
    for name, mask in (("all", np.ones(len(y), bool)), ("nonjunk", clean)):
        per_image = d[:, mask].mean(axis=0)
        values, counts = np.unique(per_image, return_counts=True)
        boot = (rng.multinomial(len(per_image), counts / len(per_image), size=20000) @ values) / len(per_image)
        pooled[name] = {"diff_pp": 100 * float(per_image.mean()),
                        "ci95_pp": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
                        "n_images": int(mask.sum()),
                        "seeds_better": int(sum(s[f"paired_{name}"]["diff_pp"] > 0 for s in per_seed.values()))}
    first = rows[19]
    # Static check: no code on this path indexes the hold-out test part.
    sources = [ROOT / "scripts" / "run_acb_reparam.py", ROOT / "src" / "p1" / "models" / "cnn_acb.py"]
    test_refs = {str(p.relative_to(ROOT)): p.read_text().count("split" + ".test") for p in sources}
    out = {
        "experiment": "ACNet-style structural reparameterisation of cnn_base w32: 1x3 and 3x1 Conv+BN branches "
                      "beside the 3x3 Conv+BN in blocks 4 and 5 (of 5), summed before the ReLU; folded to plain "
                      "3x3 convolutions at inference",
        "model": MODEL, "model_args": MODEL_ARGS, "seeds": list(SEEDS),
        "params": {"training_trainable": first["params_trainable"],
                   "training_non_trainable": first["params_non_trainable"],
                   "training_total": first["params_total"], "deployed_folded": FOLDED_PARAMS,
                   "incumbent_training_trainable": 157_609, "incumbent_training_total": 158_249,
                   "incumbent_deployed_folded": FOLDED_PARAMS},
        "macs_training_graph": first["macs"],
        "protocol": {k: first[k] for k in ("epochs", "schedule", "batch_size", "learning_rate", "weight_decay",
                                            "label_smoothing", "augment", "junk_threshold", "split", "split_seed",
                                            "n_train", "n_val")} | {"weights": "final (no early stopping)"},
        "mean_acc_all": float(np.mean([s["acc_all"] for s in per_seed.values()])),
        "mean_acc_nonjunk": float(np.mean([s["acc_nonjunk"] for s in per_seed.values()])),
        "incumbent_mean_acc_all": float(np.mean([s["incumbent_acc_all"] for s in per_seed.values()])),
        "incumbent_mean_acc_nonjunk": float(np.mean([s["incumbent_acc_nonjunk"] for s in per_seed.values()])),
        "paired_seed_mean": pooled, "per_seed": per_seed,
        "held_out_test": {"scored": False, "split_test_references_in_experiment_code": test_refs,
                          "note": "training used the junk-cleaned training part via p1.runner; every accuracy here "
                                  "is on the 4,500 validation images. The shared loader builds split indices and reads cached junk scores for all parts. Holdout examples were excluded from training, selection and model evaluation."},
        "note": "validation split only. Incumbent numbers are its three logged runs with the same protocol.",
    }
    _write_json(out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_seed"}, indent=1))


def report():
    r = json.loads(JSON_FILE.read_text())
    e, t = r["export"], r["timing_gpu"]["timing"]
    pc = lambda v: f"{100 * v:.2f}%"
    pp = lambda v: f"{v:+.2f}"
    rows = "".join(
        f"<tr><td>{s}</td><td>{pc(v['acc_all'])}</td><td>{pc(v['incumbent_acc_all'])}</td>"
        f"<td>{pp(v['paired_all']['diff_pp'])}</td><td>{pc(v['acc_nonjunk'])}</td><td>{pc(v['incumbent_acc_nonjunk'])}</td>"
        f"<td>{pp(v['paired_nonjunk']['diff_pp'])}</td><td>{v['paired_all']['new_only_correct']} / "
        f"{v['paired_all']['old_only_correct']}</td></tr>"
        for s, v in r["per_seed"].items())
    pa, pn = r["paired_seed_mean"]["all"], r["paired_seed_mean"]["nonjunk"]
    labels = {"candidate_folded": "New model (folded)", "incumbent_folded": "Current model (folded)",
              "incumbent_submitted": "Current model (submission file, unfolded)"}
    trows = "".join(
        f"<tr><td>{labels[k]}</td><td>{t['cell2_predict_fn_4500'][k]['median_ms']:.1f}</td>"
        f"<td>{t['cell2_predict_fn_4500'][k]['p25_ms']:.1f}–{t['cell2_predict_fn_4500'][k]['p75_ms']:.1f}</td>"
        f"<td>{t['one_batch_128'][k]['median_ms']:.2f}</td></tr>" for k in labels)
    g, c = e["reload_check_cell2_batch128"]["gpu"], e["reload_check_cell2_batch128"]["cpu"]
    p = r["params"]
    verdict = ("better than" if pa["ci95_pp"][0] > 0 else "worse than" if pa["ci95_pp"][1] < 0
               else "not clearly different from")
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Asymmetric Branch Training</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#5f6368; --line:#dadce0; --head:#f4f5f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181c; --fg:#e8eaed; --muted:#9aa0a6; --line:#3c4043; --head:#202328; }} }}
body {{ background:var(--bg); color:var(--fg); font:16px/1.55 system-ui, sans-serif; margin:0 auto; max-width:860px; padding:24px 16px; }}
h1 {{ font-size:1.6rem; margin:0 0 4px; }} h2 {{ font-size:1.15rem; margin-top:2rem; }}
.muted {{ color:var(--muted); }} .wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:.93rem; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:right; }}
th:first-child, td:first-child {{ text-align:left; }} th {{ background:var(--head); }}
code {{ font-size:.9em; }}
</style></head><body>
<h1>Asymmetric branch training for the width-32 CNN</h1>
<p class="muted">Accuracy was evaluated on 4,500 validation images (split ce1ae4ceb3b1). The shared loader read cached junk scores for every split. Holdout images were excluded from training, selection and model evaluation in this experiment.</p>

<h2>What was tried</h2>
<p>The two last convolution layers of the current model got two extra helper filters while training: a 1×3
(horizontal) and a 3×1 (vertical) filter, each with its own batch normalisation, added to the usual 3×3 filter
before the ReLU. After training, each batch normalisation is merged into its filter and the helpers are folded into
the 3×3 filter. The model that would be shipped is therefore an ordinary 3×3 CNN with exactly the same layers and
{p['deployed_folded']:,} parameters as the folded current model, and it reads the raw spectrum directly.</p>
<p>Training was identical to the current model: same split, same cleaned training images, same source-domain
augmentation, label smoothing 0.05, AdamW, batch 128, exactly 100 epochs of cosine decay, final weights, seeds 19,
20 and 21. Each seed is compared with the current model's run of the same seed, image by image.</p>

<h2>Result</h2>
<p>Averaged over the three seeds the change is <b>{pp(pa['diff_pp'])} percentage points</b> on all validation images
(95% interval {pp(pa['ci95_pp'][0])} to {pp(pa['ci95_pp'][1])}) and <b>{pp(pn['diff_pp'])} points</b> on the
{pn['n_images']:,} images not flagged as junk ({pp(pn['ci95_pp'][0])} to {pp(pn['ci95_pp'][1])}). In plain terms:
<b>{verdict}</b> the current model. It was ahead on {pa['seeds_better']} of 3 seeds on all images and on
{pn['seeds_better']} of 3 on non-junk images. Seed 20 gained one correct prediction. The intervals resample validation images while holding the three training seeds fixed.</p>
<p><strong>Keep the current model.</strong> The extra filters increased the training parameter count by 48% and training time by roughly a third. Both folded models gave the same median GPU prediction time.</p>
<div class="wrap"><table>
<tr><th>Seed</th><th>New, all</th><th>Current, all</th><th>Δ pp</th><th>New, non-junk</th><th>Current, non-junk</th><th>Δ pp</th><th>Only new right / only current right (all)</th></tr>
{rows}
<tr><td><b>Mean</b></td><td><b>{pc(r['mean_acc_all'])}</b></td><td><b>{pc(r['incumbent_mean_acc_all'])}</b></td><td><b>{pp(pa['diff_pp'])}</b></td>
<td><b>{pc(r['mean_acc_nonjunk'])}</b></td><td><b>{pc(r['incumbent_mean_acc_nonjunk'])}</b></td><td><b>{pp(pn['diff_pp'])}</b></td><td></td></tr>
</table></div>

<h2>Size</h2>
<div class="wrap"><table>
<tr><th></th><th>While training</th><th>Folded inference export</th></tr>
<tr><td>New model</td><td>{p['training_total']:,} ({p['training_trainable']:,} trainable)</td><td>{p['deployed_folded']:,}</td></tr>
<tr><td>Current model</td><td>{p['incumbent_training_total']:,} ({p['incumbent_training_trainable']:,} trainable)</td><td>{p['incumbent_deployed_folded']:,}</td></tr>
</table></div>

<p>The current submission file stores 158,249 parameters, including 640 batch-normalisation statistics. Both folded exports store 157,289 parameters. All three exports omit optimizer state.</p>
<h2>Saved file check</h2>
<p>The folded seed-19 file (<code>{html.escape(e['file'])}</code>, {e['size_mb']} MB) was reloaded in a fresh process
with Keras only and run through Cell 2's prediction function (batches of 128), next to the saved unfolded training
model on the same device.</p>
<ul>
<li>On CPU the folded and unfolded files agreed on every label. On GPU they disagreed on one. Maximum probability differences were {c['max_abs_prob_diff_folded_vs_unfolded_same_device']:.1e} and {g['max_abs_prob_diff_folded_vs_unfolded_same_device']:.1e}, respectively.</li>
<li>The training runner recorded 3,920 correct (87.11%) on GPU with batches of 1,024 and deterministic operations. Reloading in that same process reproduced all predictions. In fresh Cell 2 processes with batches of 128 and default operation settings, both files scored 3,919/4,500 (87.09%) on each device.</li>
<li>The folded file disagreed with the logged labels on two images on each device. On those rows the unfolded model’s top two scores differed by {', '.join(f'{m:.4f}' for m in c['unfolded_top2_margin_where_folded_differs_from_logged'])} on CPU and {', '.join(f'{m:.4f}' for m in g['unfolded_top2_margin_where_folded_differs_from_logged'])} on GPU. Comparing the unfolded file directly with logged labels gave two disagreements on CPU and three on GPU. The checks did not isolate the numerical cause.</li>
</ul>
<p>The folded file's layer list and settings match the folded current model exactly.</p>

<h2>Speed on the GPU</h2>
<p>Warm timings in one process on GPU 0 ({html.escape(str(r['timing_gpu'].get('gpu')))}), models interleaved,
{r['timing_gpu']['protocol']['rounds']} rounds and two calls per model per round after ten warm-ups per workload (TensorFlow 2.21.0, Keras 3.15.1). Values summarize each model separately. Folding the current model already delivered the measured speed gain. Cold-start and CPU latency were outside this benchmark.</p>
<div class="wrap"><table>
<tr><th>Model</th><th>Cell 2, 4,500 images (ms, median)</th><th>Middle half (ms)</th><th>One batch of 128 (ms, median)</th></tr>
{trows}
</table></div>

<h2>Reproduce</h2>
<p><code>PYTHONPATH=src python3 scripts/run_acb_reparam.py check | run | export | timing | summary | report</code>
(the venv's Python). Model code: <code>src/p1/models/cnn_acb.py</code>. Numbers: <code>results/acb-reparam-validation.json</code>.</p>
</body></html>
"""
    HTML_FILE.write_text(doc)
    print("wrote", HTML_FILE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "run", "export", "timing", "summary", "report"])
    parser.add_argument("--rounds", type=int, default=60)
    args = parser.parse_args()
    if args.step == "timing":
        timing(args.rounds)
    else:
        globals()[args.step]()


if __name__ == "__main__":
    main()
