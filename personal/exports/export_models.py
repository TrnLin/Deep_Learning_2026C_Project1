"""Export trained runs as inference-only .keras files and verify them the way Cell 2 would load them.

Usage (from a checkout with src/p1): PYTHONPATH=src python3 export_models.py <out_dir>
Step 1 (this process, CPU): find the runs, strip the optimizer (load compile=False, save), write the validation
images/labels to a temporary .npz. Step 2 (a fresh CPU process importing only keras + numpy, like Cell 2): load each
export, run predict_fn on the validation images, compare with the logged accuracy and logged predictions.
The hold-out test split is not used.
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

OUT = Path(sys.argv[1])
FT = {"after": 20, "learning_rate": 1e-4}
WANTED = [  # (export name, model, model_args, fine_tune)
    ("resnet50_finetuned", "resnet50", {}, FT),
    ("cnn_base_w32", "cnn_base", {"width": 32}, None),
    ("efficientnetb0_finetuned", "efficientnetb0", {}, FT),
]
SEED = 19  # the project's fixed seed, chosen before any result; no selection on validation

import keras
from p1.config import CLASSES
from p1.runner import prepare_data

roots = [Path(l.split(" ", 1)[1]) for l in subprocess.run(["git", "worktree", "list", "--porcelain"], capture_output=True,
                                                           text=True, check=True).stdout.splitlines() if l.startswith("worktree ")]
rows = {}
for root in roots:
    f = root / "results/runs.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["run_id"] not in rows or (root / "runs" / r["run_id"]).exists():  # prefer the checkout holding the artefacts
                rows[r["run_id"]] = (r, root)

data = prepare_data()
va = data.split.val
tmp = OUT / "_val_check.npz"
np.savez(tmp, X=data.X[va], y=np.asarray(CLASSES)[data.y[va]])

manifest = []
for name, model, args, ft in WANTED:
    (r, root), = [(r, root) for r, root in rows.values()
                  if r["model"] == model and r["model_args"] == args and r.get("fine_tune") == ft and r["seed"] == SEED
                  and r.get("schedule") == "cosine" and r["epochs"] == 100]
    src = root / "runs" / r["run_id"] / "model.keras"
    m = keras.models.load_model(src, compile=False)
    dst = OUT / f"{name}_seed{SEED}.keras"
    m.save(dst)
    np.save(OUT / f"_{name}_logged_pred.npy", np.load(root / "runs" / r["run_id"] / "val_pred.npy"))
    manifest.append({"file": dst.name, "run_id": r["run_id"], "checkout": root.name, "seed": r["seed"], "git_commit": r["git_commit"],
                     "git_dirty": r["git_dirty"], "fine_tune": r.get("fine_tune"), "val_acc_logged": r["val"]["acc_all"],
                     "val_acc_nonjunk_logged": r["val"]["acc_nonjunk"], "params_trainable_at_end": r["params_trainable"],
                     "params_total": r["params_total"], "macs": r["macs"], "cpu_ms_4500": r["timing_cpu"]["total_ms_median"],
                     "gpu_ms_4500": r["timing_gpu"]["total_ms_median"], "size_mb_original": round(src.stat().st_size / 1e6, 1),
                     "size_mb": round(dst.stat().st_size / 1e6, 1), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    print(f"exported {dst.name}: {src.stat().st_size / 1e6:.1f} MB -> {dst.stat().st_size / 1e6:.1f} MB")

CELL2 = r'''
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras
CLASSES = np.array(list("abcdefghk"))
out = sys.argv[1]; d = np.load(os.path.join(out, "_val_check.npz"))
res = {}
for m in json.load(open(os.path.join(out, "manifest.json"))):
    model = keras.models.load_model(os.path.join(out, m["file"]))
    def predict_fn(X32x32):
        X = np.asarray(X32x32, dtype=np.float32)
        p = np.concatenate([np.asarray(model.predict_on_batch(X[i:i + 1024])) for i in range(0, len(X), 1024)])
        return CLASSES[p.argmax(axis=1)]
    pred = predict_fn(d["X"])
    name = m["file"].rsplit("_seed", 1)[0]
    logged = CLASSES[np.load(os.path.join(out, f"_{name}_logged_pred.npy"))]
    res[m["file"]] = {"val_acc_reloaded": float((pred == d["y"]).mean()), "agree_with_logged_pred": float((pred == logged).mean()),
                      "n_disagree": int((pred != logged).sum()), "dtype": str(pred.dtype), "shape": list(pred.shape)}
print(json.dumps(res))
'''
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
check = subprocess.run([sys.executable, "-c", CELL2, str(OUT)], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
if check.returncode:
    sys.exit(check.stderr[-3000:])
res = json.loads(check.stdout.strip().splitlines()[-1])
for m in manifest:
    m.update(res[m["file"]])
    print(f"{m['file']:40s} logged {m['val_acc_logged']:.4%}  reloaded on CPU {m['val_acc_reloaded']:.4%}  "
          f"agree {m['agree_with_logged_pred']:.4%} ({m['n_disagree']} differ)  {m['shape']} {m['dtype']}")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
for f in OUT.glob("_*"):
    f.unlink()
