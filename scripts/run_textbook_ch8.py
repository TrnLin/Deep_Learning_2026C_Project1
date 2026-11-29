"""Chapter 8 textbook convnets (Deep Learning with Python, 3rd ed.) trained on the raw spectrum like the incumbent.

Two pre-specified models from p1.models.textbook, no reconstruction, no batch normalisation:
* textbook_mnist      - the book's intro MNIST convnet: 3x3 valid convs 64, 128, 256 (ReLU), two 2x2 max pools,
                        global average pooling, softmax (371,977 parameters);
* textbook_dogs_cats  - listing 8.7's from-scratch dogs/cats structure: five 3x3 'same' convs with ReLU, 4 max pools
                        between them, global average pooling, softmax; filters 10/20/40/80/160 (154,849 parameters,
                        about the submitted model's 157,609 trainable).

Training is the incumbent's, read from exports/final_model.json (read only): junk-cleaned training part of the
70/15/15 split (fingerprint ce1ae4ceb3b1, 18,785 images), the same source-domain augmentation, label smoothing 0.05,
AdamW (lr 1e-3, weight decay 1e-4), batch 128, exactly 100 epochs of cosine decay, final weights, no early stopping.
Seed 19 is the pre-specified seed; seeds 20 and 21 were added because time allowed and are reported as extra seeds.
Runs go through p1.runner and are logged in results/runs.jsonl. Only the 4,500 validation images are scored.

    PY=/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/.venv/bin/python
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py check     # CPU: parameter counts and settings
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py run       # trains on GPUs 0 and 1 (--seeds 19 20 21)
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py reload    # Cell 2 reload of every run, fresh keras-only process
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py timing    # warm interleaved Cell 2 timing on GPU 0
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py summary   # results/textbook-ch8-validation.json
    PYTHONPATH=src $PY scripts/run_textbook_ch8.py report    # results/textbook-ch8-validation.html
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

MODELS = {
    "textbook_mnist": {"label": "Book MNIST convnet", "params": 371_977,
                       "what": "3x3 valid convs 64, 128, 256 (ReLU), max pool after the first two, global average, softmax"},
    "textbook_dogs_cats": {"label": "Book dogs/cats convnet (10-160)", "params": 154_849,
                           "what": "five 3x3 same convs 10, 20, 40, 80, 160 (ReLU), max pool between them, global average, softmax"},
}
PRIMARY_SEED = 19
SEEDS = (19, 20, 21)
GPUS = (0, 1)
INCUMBENT_RUNS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
                  21: "20261120-172956_cnn_base_3b2c2f83"}
SUBMISSION_FILE = ROOT / "exports" / "s4043097_project1_model.keras"
SPLIT_FINGERPRINT = "ce1ae4ceb3b1"
N_TRAIN = 18_785
JSON_FILE = ROOT / "results" / "textbook-ch8-validation.json"
HTML_FILE = ROOT / "results" / "textbook-ch8-validation.html"
F, K = 5, 8  # class indices of f and k in CLASSES "abcdefghk"


def incumbent():
    final = json.loads((ROOT / "exports" / "final_model.json").read_text())
    assert final["model"] == "cnn_base" and final["model_args"] == {"width": 32}
    assert final["epochs"] == 100 and final["schedule"] == "cosine" and final["split"] == SPLIT_FINGERPRINT
    return {"augment": final["augment"], "label_smoothing": final["label_smoothing"]}


def configs(seeds=SEEDS):
    """Seed-major order, so both GPUs finish the pre-specified seed 19 first."""
    from p1.runner import PROTOCOL, ExperimentConfig

    return [ExperimentConfig(model, {}, seed=s, **PROTOCOL, **incumbent(),
                             tags=["textbook:ch8", "direct-spectrum"] + ([] if s == PRIMARY_SEED else ["extra-seed"]),
                             notes=f"Deep Learning with Python 3rd ed. ch. 8: {info['what']}; no BN, no reconstruction; "
                                   "incumbent augmentation, smoothing and 100-epoch cosine")
            for s in seeds for model, info in MODELS.items()]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(update):
    existing = json.loads(JSON_FILE.read_text()) if JSON_FILE.exists() else {}
    JSON_FILE.write_text(json.dumps({**existing, **update}, indent=1) + "\n")


def check():
    from p1.config import select_gpu

    select_gpu(None)
    import keras

    from p1.measure import count_params
    from p1.models import build_model

    for name, info in MODELS.items():
        model = build_model(name)
        params = count_params(model)
        types = sorted({type(l).__name__ for l in model.layers})
        print(name, params, types)
        assert params["params_total"] == params["params_trainable"] == info["params"], params
        assert not any(isinstance(l, (keras.layers.BatchNormalization, keras.layers.Dropout)) for l in model.layers)
    for cfg in configs():
        print(" ", cfg.config_hash(), cfg.model, cfg.seed, cfg.augment, cfg.label_smoothing, cfg.epochs, cfg.schedule,
              cfg.batch_size, cfg.learning_rate, cfg.weight_decay, "junk", cfg.junk_threshold, cfg.tags)
    print("check OK")


def run(seeds):
    from p1.parallel import run_parallel

    codes = run_parallel(configs(seeds), gpus=GPUS)
    print("worker exit codes:", codes, flush=True)
    if max(codes.values(), default=0):
        sys.exit(1)


def logged_runs(require_all=False):
    """{(model, seed): row} for the logged runs; seed 19 is required, extra seeds only with require_all."""
    from p1.runner import find_run, prepare_data

    data = prepare_data()
    assert data.split.fingerprint() == SPLIT_FINGERPRINT
    rows = {(c.model, c.seed): find_run(c, data) for c in configs()}
    missing = [k for k, r in rows.items() if r is None and (require_all or k[1] == PRIMARY_SEED)]
    if missing:
        sys.exit(f"runs not logged yet: {missing}")
    return data, {k: r for k, r in rows.items() if r is not None}


# Cell 2 exactly (predict_on_batch over 128-image batches), in a fresh process with keras only (no p1 on the path).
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
logged = CLASSES[d["logged"]]
print(json.dumps({"device": "gpu" if sys.argv[3] else "cpu",
                  "val_correct_reloaded": int((pred == d["y"]).sum()),
                  "n_disagree_reloaded_vs_logged": int((pred != logged).sum()),
                  "empty_input_shape": list(predict_fn(np.zeros((0, 32, 32), np.float32)).shape),
                  "params_total": int(model.count_params()),
                  "layer_types": sorted({type(l).__name__ for l in model.layers})}))
'''


def reload():
    """Every logged run's saved model through Cell 2 in fresh keras-only processes, on GPU 0 and on CPU."""
    from p1.config import select_gpu

    select_gpu(None)
    import numpy as np

    from p1.config import CLASSES
    from p1.runner import runs_dir

    protected = _sha(SUBMISSION_FILE)
    data, rows = logged_runs()
    va = data.split.val
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES")}
        for (model, seed), row in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            src = runs_dir() / row["run_id"] / "model.keras"
            shutil.copyfile(src, folder / "model.keras")
            np.savez(folder / "val.npz", X=data.X[va], y=np.asarray(CLASSES)[data.y[va]],
                     logged=np.load(runs_dir() / row["run_id"] / "val_pred.npy"))
            checks = {}
            for device in ("0", ""):
                res = subprocess.run([sys.executable, "-c", CELL2_CHECK, "model.keras", "val.npz", device],
                                     cwd=folder, env=env, capture_output=True, text=True)
                if res.returncode:
                    sys.exit(res.stderr[-3000:])
                r = json.loads(res.stdout.strip().splitlines()[-1])
                checks[r["device"]] = r
            logged = int(round(row["val"]["acc_all"] * len(va)))
            out[row["run_id"]] = {"model": model, "seed": seed, "file": f"runs/{row['run_id']}/model.keras",
                                  "sha256": _sha(src), "size_mb": round(src.stat().st_size / 1e6, 3),
                                  "logged_val_correct": logged, "runner_reload_ok": row["reload_ok"], **checks}
            print(row["run_id"], logged, {d: (c["val_correct_reloaded"], c["n_disagree_reloaded_vs_logged"])
                                          for d, c in checks.items()}, flush=True)
    assert _sha(SUBMISSION_FILE) == protected, "submission file changed"
    _write_json({"reload_cell2_batch128": out,
                 "reload_note": "logged predictions come from the training process (GPU, deterministic ops, the "
                                "runner's batches); the reload is Cell 2's predict_fn (batches of 128) in a fresh "
                                "process with Keras only, default op settings"})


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
    """Warm end-to-end Cell 2 predict_fn (batch 128) on GPU 0, one process, seed-19 models vs the submitted file."""
    from p1.config import select_gpu

    select_gpu(None)
    import numpy as np

    from p1.runner import runs_dir

    data, rows = logged_runs()
    files = {name: str(runs_dir() / rows[(name, PRIMARY_SEED)]["run_id"] / "model.keras") for name in MODELS}
    files["incumbent_submitted"] = str(SUBMISSION_FILE)
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "val.npz", X=data.X[data.split.val])
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        out = subprocess.run([sys.executable, "-c", TIMING, json.dumps(files), str(Path(folder) / "val.npz"),
                              str(rounds)], env=env, capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr[-3000:])
    result = json.loads(out.stdout.strip().splitlines()[-1])
    result["files"] = {k: str(Path(v).relative_to(ROOT)) for k, v in files.items()}
    result["protocol"] = {"device": "GPU 0 (one process, CUDA_VISIBLE_DEVICES=0)", "images": "4,500 raw validation spectra",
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


def _fk(pred, y, clean):
    """f/k on the non-junk validation images: correct counts and the two cross-confusions."""
    p, t = pred[clean], y[clean]
    return {"f_correct": int(((t == F) & (p == F)).sum()), "f_total": int((t == F).sum()),
            "k_correct": int(((t == K) & (p == K)).sum()), "k_total": int((t == K).sum()),
            "f_as_k": int(((t == F) & (p == K)).sum()), "k_as_f": int(((t == K) & (p == F)).sum())}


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
    inc = {}
    for seed, run_id in INCUMBENT_RUNS.items():
        old = np.load(runs_dir() / run_id / "val_pred.npy")
        ok = old == y
        assert abs(ok.mean() - hist[run_id]["val"]["acc_all"]) < 1e-9
        inc[seed] = {"run_id": run_id, "acc_all": hist[run_id]["val"]["acc_all"],
                     "acc_nonjunk": hist[run_id]["val"]["acc_nonjunk"], "correct": int(ok.sum()),
                     "correct_nonjunk": int(ok[clean].sum()), "fk_nonjunk": _fk(old, y, clean),
                     "params_trainable": hist[run_id]["params_trainable"], "params_total": hist[run_id]["params_total"],
                     "train_seconds": hist[run_id]["train_seconds"]}
    out_models = {}
    for name, info in MODELS.items():
        per_seed = {}
        for seed in SEEDS:
            row = rows.get((name, seed))
            if row is None:
                continue
            ref = hist[INCUMBENT_RUNS[seed]]
            for key in ("epochs", "schedule", "batch_size", "learning_rate", "weight_decay", "label_smoothing",
                        "augment", "junk_threshold", "split", "split_seed", "n_train", "seed", "deterministic"):
                assert row[key] == ref[key], (key, row[key], ref[key])  # identical protocol, model aside
            assert row["epochs_run"] == 100 and row["n_train"] == N_TRAIN
            new = np.load(runs_dir() / row["run_id"] / "val_pred.npy")
            new_ok, old_ok = new == y, np.load(runs_dir() / INCUMBENT_RUNS[seed] / "val_pred.npy") == y
            assert abs(new_ok.mean() - row["val"]["acc_all"]) < 1e-9
            per_seed[seed] = {
                "run_id": row["run_id"], "extra_seed": seed != PRIMARY_SEED,
                "acc_all": row["val"]["acc_all"], "acc_nonjunk": row["val"]["acc_nonjunk"],
                "correct": int(new_ok.sum()), "correct_nonjunk": int(new_ok[clean].sum()),
                "fk_nonjunk": _fk(new, y, clean),
                "paired_all_vs_incumbent": _paired(new_ok, old_ok),
                "paired_nonjunk_vs_incumbent": _paired(new_ok[clean], old_ok[clean]),
                "epochs_run": row["epochs_run"], "train_seconds": row["train_seconds"],
                "macs": row["macs"], "reload_ok_in_runner": row["reload_ok"],
            }
            hist_file = runs_dir() / row["run_id"] / "history.json"
            if hist_file.exists():
                h = json.loads(hist_file.read_text())
                per_seed[seed]["final_train_loss"] = h["loss"][-1]
                per_seed[seed]["final_train_accuracy"] = h.get("accuracy", [None])[-1]
                per_seed[seed]["final_val_loss"] = h.get("val_loss", [None])[-1]
        first = rows[(name, PRIMARY_SEED)]
        seeds_done = sorted(per_seed)
        out_models[name] = {
            **info, "params_trainable": first["params_trainable"], "params_total": first["params_total"],
            "macs": first["macs"], "seeds_run": seeds_done, "per_seed": per_seed,
            "mean_acc_all": float(np.mean([per_seed[s]["acc_all"] for s in seeds_done])),
            "mean_acc_nonjunk": float(np.mean([per_seed[s]["acc_nonjunk"] for s in seeds_done])),
            "incumbent_mean_acc_all_same_seeds": float(np.mean([inc[s]["acc_all"] for s in seeds_done])),
        }
    sources = [ROOT / "scripts" / "run_textbook_ch8.py", ROOT / "src" / "p1" / "models" / "textbook.py"]
    test_refs = {str(p.relative_to(ROOT)): p.read_text().count("split" + ".test") for p in sources}
    first = rows[(next(iter(MODELS)), PRIMARY_SEED)]
    out = {
        "experiment": "Chapter 8 textbook convnets (Deep Learning with Python, 3rd ed.) on the raw spectrum: the intro "
                      "MNIST convnet and the from-scratch dogs/cats structure (listing 8.7) at 10/20/40/80/160 filters",
        "source": ["https://github.com/fchollet/deep-learning-with-python-notebooks/blob/master/chapter08_image-classification.ipynb",
                   "https://deeplearningwithpython.io/chapters/chapter08_image-classification/"],
        "adaptations": ["input (32, 32) reshaped to one channel", "9 softmax outputs", "no Rescaling (inputs already in [0, 1])",
                        "dogs/cats: 'same' padding and filters 10/20/40/80/160 so the 32x32 map survives four pools "
                        "and the size is close to the submitted model"],
        "primary_seed": PRIMARY_SEED, "extra_seeds": [s for s in SEEDS if s != PRIMARY_SEED],
        "protocol": {k: first[k] for k in ("epochs", "schedule", "batch_size", "learning_rate", "weight_decay",
                                            "label_smoothing", "augment", "junk_threshold", "split", "split_seed",
                                            "n_train", "n_val")} | {"optimizer": "AdamW", "weights": "final (no early stopping)"},
        "models": out_models, "incumbent": {"model": "cnn_base w32 (submitted, BN + flatten head)",
                                            "file": str(SUBMISSION_FILE.relative_to(ROOT)), "per_seed": inc},
        "held_out_test": {"scored": False, "split_test_references_in_experiment_code": test_refs,
                          "note": "training used the junk-cleaned training part via p1.runner; every accuracy here is on "
                                  "the 4,500 validation images. Holdout images were excluded from training, selection "
                                  "and evaluation."},
    }
    _write_json(out)
    print(json.dumps({n: {k: m[k] for k in ("params_total", "mean_acc_all", "mean_acc_nonjunk", "seeds_run")}
                      | {"seed19": m["per_seed"][PRIMARY_SEED]["acc_all"],
                         "fk19": m["per_seed"][PRIMARY_SEED]["fk_nonjunk"]}
                      for n, m in out_models.items()}, indent=1))


def report():
    r = json.loads(JSON_FILE.read_text())
    inc, t, rl = r["incumbent"]["per_seed"], r["timing_gpu"], r["reload_cell2_batch128"]
    pc = lambda v: f"{100 * v:.2f}%"
    pp = lambda v: f"{v:+.2f}"
    n = r["protocol"]["n_val"]
    i19 = inc[str(PRIMARY_SEED)]

    def fk(d):
        return f"{d['f_correct']}/{d['f_total']}", f"{d['k_correct']}/{d['k_total']}", f"{d['f_as_k']} / {d['k_as_f']}"

    main_rows = []
    for name, m in r["models"].items():
        s = m["per_seed"][str(PRIMARY_SEED)]
        f_, k_, x_ = fk(s["fk_nonjunk"])
        main_rows.append(
            f"<tr><td>{html.escape(m['label'])}</td><td>{s['correct']:,} ({pc(s['acc_all'])})</td>"
            f"<td>{pc(s['acc_nonjunk'])}</td><td>{pp(s['paired_all_vs_incumbent']['diff_pp'])} "
            f"<span class=muted>[{pp(s['paired_all_vs_incumbent']['ci95_pp'][0])}, {pp(s['paired_all_vs_incumbent']['ci95_pp'][1])}]</span></td>"
            f"<td>{f_}</td><td>{k_}</td><td>{x_}</td><td>{m['params_total']:,}</td></tr>")
    f_, k_, x_ = fk(i19["fk_nonjunk"])
    main_rows.append(f"<tr class=inc><td>Current submitted model (cnn_base w32)</td><td>{i19['correct']:,} ({pc(i19['acc_all'])})</td>"
                     f"<td>{pc(i19['acc_nonjunk'])}</td><td>—</td><td>{f_}</td><td>{k_}</td><td>{x_}</td>"
                     f"<td>{i19['params_total']:,} <span class=muted>({i19['params_trainable']:,} trainable)</span></td></tr>")

    seed_rows = []
    for name, m in r["models"].items():
        for seed, s in m["per_seed"].items():
            tag = "" if seed == str(PRIMARY_SEED) else " <span class=muted>(extra)</span>"
            seed_rows.append(f"<tr><td>{html.escape(m['label'])}</td><td>{seed}{tag}</td><td>{pc(s['acc_all'])}</td>"
                             f"<td>{pc(inc[seed]['acc_all'])}</td><td>{pp(s['paired_all_vs_incumbent']['diff_pp'])}</td>"
                             f"<td>{s['fk_nonjunk']['f_correct']} / {s['fk_nonjunk']['k_correct']}</td>"
                             f"<td>{inc[seed]['fk_nonjunk']['f_correct']} / {inc[seed]['fk_nonjunk']['k_correct']}</td>"
                             f"<td>{s['train_seconds'] / 60:.1f}</td></tr>")
        seed_rows.append(f"<tr><td><b>{html.escape(m['label'])} mean</b></td><td>{', '.join(map(str, m['seeds_run']))}</td>"
                         f"<td><b>{pc(m['mean_acc_all'])}</b></td><td><b>{pc(m['incumbent_mean_acc_all_same_seeds'])}</b></td>"
                         f"<td><b>{pp(100 * (m['mean_acc_all'] - m['incumbent_mean_acc_all_same_seeds']))}</b></td><td></td><td></td><td></td></tr>")

    labels = {**{k: v["label"] for k, v in r["models"].items()}, "incumbent_submitted": "Current submitted model"}
    tt = t["timing"]
    trows = "".join(
        f"<tr><td>{html.escape(labels[k])}</td><td>{tt['cell2_predict_fn_4500'][k]['median_ms']:.1f}</td>"
        f"<td>{tt['cell2_predict_fn_4500'][k]['p25_ms']:.1f}–{tt['cell2_predict_fn_4500'][k]['p75_ms']:.1f}</td>"
        f"<td>{tt['one_batch_128'][k]['median_ms']:.2f}</td></tr>" for k in labels)

    rrows, diffs = [], []
    for run_id, c in rl.items():
        g, cpu = c["gpu"], c["cpu"]
        if g["n_disagree_reloaded_vs_logged"] or cpu["n_disagree_reloaded_vs_logged"] or \
                g["val_correct_reloaded"] != c["logged_val_correct"] or cpu["val_correct_reloaded"] != c["logged_val_correct"]:
            diffs.append(run_id)
        rrows.append(f"<tr><td>{html.escape(r['models'][c['model']]['label'])}</td><td>{c['seed']}</td>"
                     f"<td>{c['logged_val_correct']:,}</td><td>{g['val_correct_reloaded']:,} ({g['n_disagree_reloaded_vs_logged']})</td>"
                     f"<td>{cpu['val_correct_reloaded']:,} ({cpu['n_disagree_reloaded_vs_logged']})</td></tr>")
    reload_text = ("Every reloaded file gave exactly the logged labels on both devices." if not diffs else
                   f"{len(diffs)} of {len(rl)} reloaded files changed some labels against the logged ones on at least one device "
                   "(numbers in brackets); the number correct "
                   + ("stayed the same in every case." if all(c[d]["val_correct_reloaded"] == c["logged_val_correct"]
                                                         for c in rl.values() for d in ("gpu", "cpu"))
                      else "changed in some cases, as the table shows.") + " The logged numbers come from the training process (deterministic GPU "
                   "ops, the runner's batches); the reload is Cell 2's predict_fn with batches of 128 and default ops.")

    mn, dc = r["models"]["textbook_mnist"], r["models"]["textbook_dogs_cats"]
    best19 = max(r["models"].values(), key=lambda m: m["per_seed"][str(PRIMARY_SEED)]["acc_all"])
    gap = best19["per_seed"][str(PRIMARY_SEED)]["paired_all_vs_incumbent"]
    verdict = ("better than" if gap["ci95_pp"][0] > 0 else "worse than" if gap["ci95_pp"][1] < 0
               else "not clearly different from")
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Textbook Chapter 8 Convnets</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#5f6368; --line:#dadce0; --head:#f4f5f7; --hi:#eef4ff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181c; --fg:#e8eaed; --muted:#9aa0a6; --line:#3c4043; --head:#202328; --hi:#1d2533; }} }}
body {{ background:var(--bg); color:var(--fg); font:16px/1.55 system-ui, sans-serif; margin:0 auto; max-width:920px; padding:24px 16px; }}
h1 {{ font-size:1.6rem; margin:0 0 4px; }} h2 {{ font-size:1.15rem; margin-top:2rem; }}
.muted {{ color:var(--muted); }} .wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:.92rem; }}
th, td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:right; }}
th:first-child, td:first-child {{ text-align:left; }} th {{ background:var(--head); }} tr.inc td {{ background:var(--hi); }}
code {{ font-size:.9em; }}
</style></head><body>
<h1>Chapter 8 textbook convnets on the raw spectrum</h1>
<p class="muted">Validation only: {n:,} images of split {r['protocol']['split']}. Holdout images were not used for training, selection or scoring.</p>

<h2>What was tried</h2>
<p>Two image classifiers taken as they are from Chapter 8 of <i>Deep Learning with Python</i> (3rd edition), fed the
raw 32×32 spectrum. Both classifiers predict directly from the spectrum. Reconstructed digits are used only for training augmentation. The original MNIST input was 28×28, and the original cats-and-dogs model had a single binary output.</p>
<ul>
<li><b>{html.escape(mn['label'])}</b> ({mn['params_total']:,} parameters): {html.escape(mn['what'])}.</li>
<li><b>{html.escape(dc['label'])}</b> ({dc['params_total']:,} parameters): {html.escape(dc['what'])}. The book uses
32–512 filters with "valid" padding on 180×180 photos; here the padding is "same" so four pools still leave a 2×2 map,
and the filters start at 10 so the size is close to the submitted model ({i19['params_trainable']:,} trainable).</li>
</ul>
<p>Other changes: one input channel, 9 outputs, and no 1/255 rescaling because the spectra are already between 0 and 1.
Training matched the current model: the same {r['protocol']['n_train']:,} cleaned training images, the same
source-domain augmentation, label smoothing {r['protocol']['label_smoothing']}, AdamW, batch {r['protocol']['batch_size']},
exactly {r['protocol']['epochs']} epochs of cosine decay, final weights and no early stopping. Seed 19 was the planned
run. Seeds 20 and 21 were added because time allowed and are shown separately as extra seeds.</p>

<h2>Result (seed 19)</h2>
<p>The better textbook model, {html.escape(best19['label'])}, is <b>{pp(gap['diff_pp'])} percentage points</b> against
the current model on all validation images (95% interval {pp(gap['ci95_pp'][0])} to {pp(gap['ci95_pp'][1])}): <b>{verdict}</b>
the current model. Over the seeds that were run, the MNIST convnet averaged {pc(mn['mean_acc_all'])} and the dogs/cats
convnet {pc(dc['mean_acc_all'])}, against {pc(mn['incumbent_mean_acc_all_same_seeds'])} for the current model on the same seeds.</p>
<div class="wrap"><table>
<tr><th>Model</th><th>Correct, all</th><th>Non-junk</th><th>Δ pp vs current [95%]</th><th>f right (non-junk)</th><th>k right (non-junk)</th><th>f→k / k→f</th><th>Parameters</th></tr>
{''.join(main_rows)}
</table></div>
<p class="muted">Δ is a paired image-by-image comparison with the current model's seed-19 run. f and k are the two
letters the models confuse most; counts are on the validation images not flagged as junk.</p>

<h2>Every seed</h2>
<div class="wrap"><table>
<tr><th>Model</th><th>Seed</th><th>Accuracy</th><th>Current, same seed</th><th>Δ pp</th><th>f / k right</th><th>Current f / k right</th><th>Training (min)</th></tr>
{''.join(seed_rows)}
</table></div>

<h2>Speed on the GPU</h2>
<p>Warm timings in one process on GPU 0 ({html.escape(str(t.get('gpu')))}): Cell 2's prediction function over the same
4,500 raw validation spectra in batches of 128, the three models interleaved, {t['protocol']['rounds']} rounds of two
calls per model after ten warm-ups (TensorFlow {t['tensorflow']}, Keras {t['keras']}). The current model is the actual
submitted file. Cold start and CPU time were not measured here.</p>
<div class="wrap"><table>
<tr><th>Model</th><th>Cell 2, 4,500 images (ms, median)</th><th>Middle half (ms)</th><th>One batch of 128 (ms, median)</th></tr>
{trows}
</table></div>

<h2>Saved file check</h2>
<p>Each run's saved model was reloaded in a fresh process with Keras only and run through Cell 2's prediction function.
{reload_text}</p>
<div class="wrap"><table>
<tr><th>Model</th><th>Seed</th><th>Logged correct</th><th>Reloaded on GPU (labels changed)</th><th>Reloaded on CPU (labels changed)</th></tr>
{''.join(rrows)}
</table></div>

<h2>Reproduce</h2>
<p><code>PYTHONPATH=src python3 scripts/run_textbook_ch8.py check | run | reload | timing | summary | report</code>
(the venv's Python). Models: <code>src/p1/models/textbook.py</code>. Numbers: <code>results/textbook-ch8-validation.json</code>;
runs are logged in <code>results/runs.jsonl</code> with tag <code>textbook:ch8</code>. The submission file was not changed.</p>
</body></html>
"""
    HTML_FILE.write_text(doc)
    print("wrote", HTML_FILE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "run", "reload", "timing", "summary", "report"])
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if args.step == "timing":
        timing(args.rounds)
    elif args.step == "run":
        run(args.seeds)
    else:
        globals()[args.step]()


if __name__ == "__main__":
    main()
