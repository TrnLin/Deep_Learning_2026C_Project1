"""Export the frozen final model (ADR-final-model-source-aug-cnn-w32) as the submission .keras file and check it.

    PYTHONPATH=src python3 scripts/export_final_model.py

Step 1 (this process, CPU only): find the run's runs/<run_id>/ folder in this checkout or any git worktree, load its
model.keras without compiling and save it again as exports/<student_id>_project1_model.keras. This drops the
optimizer state and leaves the weights unchanged. Also copy the trained file byte for byte, AdamW state included, to
exports/<student_id>_project1_model_with_adamw.keras (kept in the repository to resume training; not submitted).
Step 2 (a fresh CPU-only process that imports only keras and numpy, from a folder that holds only the exported file,
as Cell 2 runs): load it, run Cell 2's predict_fn on the 4,500 validation images, and compare with the logged
accuracy and predictions. Then load the AdamW copy compiled and confirm its optimizer state and that its weights and
predictions equal the submission file's. Writes exports/final_model.json. The hold-out test split is not used.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_models import find_runs  # noqa: E402

STUDENT_ID = "s4043097"
RUN_ID = "20261120-172448_cnn_base_7abc102c"
FILE = f"{STUDENT_ID}_project1_model.keras"
FILE_WITH_OPTIMIZER = f"{STUDENT_ID}_project1_model_with_adamw.keras"  # repository copy only, not submitted

OPTIMIZER_CHECK = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np

full = keras.models.load_model(sys.argv[1])  # compiled: optimizer state, loss and metrics restored
slim = keras.models.load_model(sys.argv[2], compile=False)
X = np.load(sys.argv[3])["X"]
same = all(np.array_equal(a, b) for a, b in zip(full.get_weights(), slim.get_weights()))
p_full = np.concatenate([full.predict_on_batch(X[i:i + 128]) for i in range(0, len(X), 128)])
p_slim = np.concatenate([slim.predict_on_batch(X[i:i + 128]) for i in range(0, len(X), 128)])
opt = full.optimizer
print(json.dumps({"optimizer": type(opt).__name__, "iterations": int(opt.iterations.numpy()),
                  "optimizer_variables": int(sum(np.prod(v.shape) for v in opt.variables)),
                  "loss": type(full.loss).__name__ if not isinstance(full.loss, str) else full.loss,
                  "weights_identical_to_submission": bool(same),
                  "predictions_identical_to_submission": bool(np.array_equal(p_full, p_slim))}))
'''

CELL2_CHECK = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np

model = keras.models.load_model(sys.argv[1], compile=False)

def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    images = np.asarray(X32x32, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError(f"expected (N, 32, 32) images, got {images.shape}")
    classes = np.array(list("abcdefghk"))
    if len(images) == 0:
        return classes[:0]
    batches = [model.predict_on_batch(images[i:i + 128]).argmax(axis=1) for i in range(0, len(images), 128)]
    return classes[np.concatenate(batches)]

d = np.load(sys.argv[2])
pred = predict_fn(d["X"])
logged = np.array(list("abcdefghk"))[d["logged"]]
print(json.dumps({"val_correct_reloaded_cpu": int((pred == d["y"]).sum()),
                  "val_acc_reloaded_cpu": float((pred == d["y"]).mean()),
                  "n_disagree_with_logged": int((pred != logged).sum()),
                  "pred_shape": list(pred.shape), "pred_dtype": str(pred.dtype),
                  "empty_input_shape": list(predict_fn(d["X"][:0]).shape),
                  "params_total": int(model.count_params()),
                  "keras": keras.__version__}))
'''


def main():
    import keras

    from p1.config import CLASSES, find_root
    from p1.data import load_data, make_split

    repo = find_root()
    r, root = find_runs(repo)[RUN_ID]
    src = root / "runs" / RUN_ID
    dst = repo / "exports" / FILE
    trained = keras.models.load_model(src / "model.keras", compile=False)
    # A .keras save stamps the date, so re-saving changes the sha256. Keep an existing export with the same weights.
    if not (dst.exists() and all(np.array_equal(a, b) for a, b in zip(
            keras.models.load_model(dst, compile=False).get_weights(), trained.get_weights()))):
        trained.save(dst)
    dst_full = repo / "exports" / FILE_WITH_OPTIMIZER
    shutil.copyfile(src / "model.keras", dst_full)  # byte copy of the trained file, AdamW state included

    images, letters = load_data(repo / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == r["split"], (split.fingerprint(), r["split"])
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        shutil.copyfile(dst, folder / FILE)
        np.savez(folder / "val.npz", X=images[split.val], y=letters[split.val], logged=np.load(src / "val_pred.npy"))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # the check must not see the p1 package
        check = subprocess.run([sys.executable, "-c", CELL2_CHECK, FILE, "val.npz"], cwd=folder, env=env,
                               capture_output=True, text=True)
        if check.returncode:
            sys.exit(check.stderr[-3000:])
        result = json.loads(check.stdout.strip().splitlines()[-1])
        shutil.copyfile(dst_full, folder / FILE_WITH_OPTIMIZER)
        check = subprocess.run([sys.executable, "-c", OPTIMIZER_CHECK, FILE_WITH_OPTIMIZER, FILE, "val.npz"],
                               cwd=folder, env=env, capture_output=True, text=True)
        if check.returncode:
            sys.exit(check.stderr[-3000:])
        result_full = json.loads(check.stdout.strip().splitlines()[-1])

    record = {
        "file": FILE, "run_id": RUN_ID, "seed": r["seed"], "model": r["model"], "model_args": r["model_args"],
        "augment": r["augment"], "label_smoothing": r["label_smoothing"], "epochs": r["epochs"],
        "schedule": r["schedule"], "git_commit": r["git_commit"], "git_dirty": r["git_dirty"], "split": r["split"],
        "classes": "".join(CLASSES),
        "val_correct_logged": int(round(r["val"]["acc_all"] * r["n_val"])), "val_acc_logged": r["val"]["acc_all"],
        "val_acc_nonjunk_logged": r["val"]["acc_nonjunk"],
        "params_trainable": r["params_trainable"], "params_total": r["params_total"], "macs": r["macs"],
        "cpu_ms_4500": r["timing_cpu"]["total_ms_median"], "gpu_ms_4500": r["timing_gpu"]["total_ms_median"],
        "source_sha256": hashlib.sha256((src / "model.keras").read_bytes()).hexdigest(),
        "size_mb_with_optimizer": round((src / "model.keras").stat().st_size / 1e6, 2),
        "size_mb": round(dst.stat().st_size / 1e6, 2),
        "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
        "check": result,
        "with_optimizer": {
            "file": FILE_WITH_OPTIMIZER, "note": "byte copy of the trained file with AdamW state; not submitted",
            "size_mb": round(dst_full.stat().st_size / 1e6, 2),
            "sha256": hashlib.sha256(dst_full.read_bytes()).hexdigest(), "check": result_full},
    }
    (repo / "exports" / "final_model.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
