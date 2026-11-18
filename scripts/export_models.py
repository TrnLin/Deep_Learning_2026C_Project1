"""Export trained runs as inference-only .keras files and check them the way Cell 2 loads a model.

    PYTHONPATH=src python3 scripts/export_models.py [out_dir]     # default: exports/

Step 1 (this process, CPU only): find each wanted run in results/runs.jsonl of this checkout or any git worktree
(preferring the checkout that holds its runs/<run_id>/ folder), load its model.keras without compiling and save it
again, which drops the optimizer state (about 2/3 of the file) and leaves the weights unchanged.
Step 2 (a fresh CPU-only process that imports only keras and numpy, like Cell 2): load each export, run predict_fn
on the validation images and compare with the accuracy and predictions logged for the run.
Writes manifest.json (provenance, cost, sha256, check results) and README.md next to the models.
The hold-out test split is not used.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402

FT = {"after": 20, "learning_rate": 1e-4}  # ADR-pretrained-fine-tuning
WANTED = [  # (export name, model, model_args, fine_tune)
    ("resnet50_finetuned", "resnet50", {}, FT),
    ("cnn_base_w32", "cnn_base", {"width": 32}, None),
    ("efficientnetb0_finetuned", "efficientnetb0", {}, FT),
]
SEED = 19  # the project's fixed seed, chosen before any result: no seed is picked on validation

CELL2_CHECK = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
CLASSES = np.array(list("abcdefghk"))
out = sys.argv[1]
d = np.load(os.path.join(out, "_val_check.npz"))
res = {}
for m in json.load(open(os.path.join(out, "manifest.json"))):
    model = keras.models.load_model(os.path.join(out, m["file"]))
    def predict_fn(X32x32):
        X = np.asarray(X32x32, dtype=np.float32)
        p = np.concatenate([np.asarray(model.predict_on_batch(X[i:i + 1024])) for i in range(0, len(X), 1024)])
        return CLASSES[p.argmax(axis=1)]
    pred = predict_fn(d["X"])
    logged = CLASSES[np.load(os.path.join(out, "_" + m["file"] + ".logged_pred.npy"))]
    res[m["file"]] = {"val_acc_reloaded_cpu": float((pred == d["y"]).mean()),
                      "agree_with_logged_pred": float((pred == logged).mean()), "n_disagree": int((pred != logged).sum()),
                      "pred_shape": list(pred.shape), "pred_dtype": str(pred.dtype)}
print(json.dumps(res))
'''


def find_runs(repo):
    roots = [Path(line.split(" ", 1)[1]) for line in subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout.splitlines() if line.startswith("worktree ")]
    rows = {}
    for root in [repo] + roots:
        log = root / "results" / "runs.jsonl"
        if log.exists():
            for line in filter(str.strip, log.read_text().splitlines()):
                r = json.loads(line)
                if r["run_id"] not in rows or (root / "runs" / r["run_id"]).exists():
                    rows[r["run_id"]] = (r, root)
    return rows


def readme(manifest):
    rows = "\n".join(
        f"| `{m['file']}` | {m['size_mb']} MB | {m['val_acc_logged']:.2%} | {m['val_acc_reloaded_cpu']:.2%} | "
        f"{m['params_trainable_at_end']:,} / {m['params_total']:,} | {m['cpu_ms_4500']:,.0f} | `{m['run_id']}` @ `{m['git_commit']}` |"
        for m in manifest)
    return f"""# Exported models

Inference-only `.keras` files (optimizer state removed, weights unchanged) of three trained runs, each with seed 19,
the project's fixed seed (no seed was picked on validation). Built by `scripts/export_models.py`; provenance, cost
and sha256 checksums in `manifest.json`. All runs: 100-epoch cosine protocol, validation split of `ce1ae4ceb3b1`.

| File | Size | Val acc (logged, GPU) | Val acc (reloaded, CPU) | Trainable / total params | CPU ms, 4,500 images | Run @ commit |
|---|---|---|---|---|---|---|
{rows}

**Check.** A fresh CPU-only process importing only `keras` and `numpy` (as Cell 2 would) loads each file, runs
`predict_fn` (argmax → letters `abcdefghk`) on the 4,500 validation images, and compares with the predictions logged
for the run. Images where CPU and GPU disagree come from float rounding on near ties. The hold-out test split was not used.

**Load.** `model = keras.models.load_model("<file>")`: built-in layers only, no custom objects, no downloads (the
ImageNet weights are inside the fine-tuned files). For submission, copy the chosen file to
`<student_id>_project1_model.keras`.
"""


def main():
    import keras

    from p1.config import CLASSES, find_root
    from p1.runner import prepare_data

    repo = find_root()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "exports"
    out.mkdir(parents=True, exist_ok=True)
    rows = find_runs(repo)
    data = prepare_data()
    va = data.split.val
    np.savez(out / "_val_check.npz", X=data.X[va], y=np.asarray(CLASSES)[data.y[va]])

    manifest = []
    for name, model, args, ft in WANTED:
        (r, root), = [(r, root) for r, root in rows.values()
                      if r["model"] == model and r["model_args"] == args and r.get("fine_tune") == ft and r["seed"] == SEED
                      and r.get("schedule") == "cosine" and r["epochs"] == 100]
        src = root / "runs" / r["run_id"]
        dst = out / f"{name}_seed{SEED}.keras"
        keras.models.load_model(src / "model.keras", compile=False).save(dst)
        np.save(out / f"_{dst.name}.logged_pred.npy", np.load(src / "val_pred.npy"))
        manifest.append({
            "file": dst.name, "run_id": r["run_id"], "seed": r["seed"], "git_commit": r["git_commit"],
            "git_dirty": r["git_dirty"], "model": model, "model_args": args, "fine_tune": r.get("fine_tune"),
            "val_acc_logged": r["val"]["acc_all"], "val_acc_nonjunk_logged": r["val"]["acc_nonjunk"],
            "params_trainable_at_end": r["params_trainable"], "params_total": r["params_total"], "macs": r["macs"],
            "cpu_ms_4500": r["timing_cpu"]["total_ms_median"], "gpu_ms_4500": r["timing_gpu"]["total_ms_median"],
            "size_mb_with_optimizer": round((src / "model.keras").stat().st_size / 1e6, 1),
            "size_mb": round(dst.stat().st_size / 1e6, 1), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
        print(f"exported {dst.name}: {manifest[-1]['size_mb_with_optimizer']} MB -> {manifest[-1]['size_mb']} MB")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # the check must not see the p1 package
    check = subprocess.run([sys.executable, "-c", CELL2_CHECK, str(out)], capture_output=True, text=True, env=env)
    for f in out.glob("_*"):
        f.unlink()
    if check.returncode:
        sys.exit(check.stderr[-3000:])
    results = json.loads(check.stdout.strip().splitlines()[-1])
    for m in manifest:
        m.update(results[m["file"]])
        print(f"{m['file']:40s} logged {m['val_acc_logged']:.4%}, reloaded on CPU {m['val_acc_reloaded_cpu']:.4%}, "
              f"{m['n_disagree']} of 4,500 predictions differ")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "README.md").write_text(readme(manifest))


if __name__ == "__main__":
    main()
