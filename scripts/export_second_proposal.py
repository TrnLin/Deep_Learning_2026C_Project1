"""Export NeuroHIO B2 (preset v3_153k_pro, the "second proposal model") to exports/second_proposal_model/.

Since 2026-11-30 the exported files are the adopted Reader fine-tune: the Guesser and the HIO layer are the original
trained ones, and the Reader was fine-tuned for 12 epochs on real HIO reconstructions with their measured error
(scripts/research/train_b2_measured_reader.py, starting from the earlier export; see
personal/pages/b2-finetune-decision/). The fine-tuned runs/b2_measured_reader/<seed>/measured.keras still carry
optimizer state, so each is loaded and re-saved inference-only. The script writes a standalone module with the one
custom layer the files need and checks every file in a fresh process that sees only the export folder: no project
code, only keras, numpy, tensorflow and second_proposal_hio.py.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/export_second_proposal.py <research worktree>

Run from the repository root (the checkout holding runs/b2_measured_reader/) with the main checkout's venv.
The hold-out test split is not used.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from p1.config import CLASSES
from p1.data import encode_labels, load_data, make_split

ROOT = Path.cwd()
RESEARCH = Path(sys.argv[1])
OUT = ROOT / "exports/second_proposal_model"
SEEDS = {19: "second_proposal_model.keras", 20: "second_proposal_model_seed20.keras", 21: "second_proposal_model_seed21.keras"}
RUN = "runs/research/fair100_b2_nhio_153k_100ep_s{}"
FINETUNE = "runs/b2_measured_reader/{}/measured.keras"
BS = 1024

STRIP = r'''
import sys
import keras
import second_proposal_hio  # registers StaticMultiStartHIOLayer
import numpy as np


def drop_compile(cfg):
    """The fine-tune compiled the nested Reader, so its config carries an optimizer; remove it at every level."""
    if isinstance(cfg, dict):
        return {k: drop_compile(v) for k, v in cfg.items() if k != "compile_config"}
    if isinstance(cfg, list):
        return [drop_compile(v) for v in cfg]
    return cfg


src, dst = sys.argv[1], sys.argv[2]
tuned = keras.models.load_model(src, compile=False)
clean = keras.saving.deserialize_keras_object(drop_compile(keras.saving.serialize_keras_object(tuned)))
clean.set_weights(tuned.get_weights())
assert all(np.array_equal(a, b) for a, b in zip(clean.get_weights(), tuned.get_weights()))
clean.save(dst)
'''

MODULE_HEAD = '''"""Custom layer needed to load the second proposal model (NeuroHIO B2), plus a Cell-2 style predict_fn.

    import keras, second_proposal_hio
    model = keras.models.load_model("second_proposal_model.keras", compile=False)
    letters = second_proposal_hio.predict_fn(model, X)   # X: (N, 32, 32) spectra -> letters "abcdefghk"

Importing this module registers StaticMultiStartHIOLayer (the 0-weight HIO + ER phase-retrieval "Fixer") under the
name the saved files use, "p1_hio>StaticMultiStartHIOLayer". Every other layer in the files is built-in Keras.
The class body is copied unchanged from scripts/research/neuro_physics_hio.py in the research worktree.
"""
import keras
import numpy as np
import tensorflow as tf
from keras import layers


'''

MODULE_TAIL = '''

def predict_fn(model, X32x32, batch_size=1024):
    """Letters for (N, 32, 32) spectra. HIO amplifies float rounding, so a different batch size or device can
    change a handful of labels (about 1-20 of 4,500); 1,024 is the batch size the reported numbers use."""
    images = np.asarray(X32x32, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError(f"expected (N, 32, 32) images, got {images.shape}")
    classes = np.array(list("abcdefghk"))
    if len(images) == 0:
        return classes[:0]
    batches = [np.asarray(model.predict_on_batch(images[i:i + batch_size])).argmax(axis=1)
               for i in range(0, len(images), batch_size)]
    return classes[np.concatenate(batches)]
'''

CHECK = r'''
import json, sys
import numpy as np
import keras
import second_proposal_hio as sp
d = np.load(sys.argv[1]); x, y = d["x"], d["y"]
out = {}
for f in sys.argv[2:]:
    m = keras.models.load_model(f, compile=False)
    sp.predict_fn(m, x[:8])
    p = sp.predict_fn(m, x)
    out[f] = {"correct": int((p == y).sum()), "pred": "".join(p),
              "trainable": int(sum(int(np.prod(w.shape)) for w in m.trainable_weights)),
              "empty_input_shape": list(sp.predict_fn(m, x[:0]).shape)}
print(json.dumps(out))
'''


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module_source():
    src = (RESEARCH / "scripts/research/neuro_physics_hio.py").read_text()
    a = src.index('@keras.saving.register_keras_serializable(package="p1_hio")\nclass StaticMultiStartHIOLayer')
    b = src.index("\n\ndef build_compact_init")
    return MODULE_HEAD + src[a:b].rstrip() + "\n" + MODULE_TAIL


def run_check(folder, data, files, gpu):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0") if gpu else ""
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    (folder / "check.py").write_text(CHECK)
    r = subprocess.run([sys.executable, "check.py", str(data), *files], cwd=folder, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    x = X[split.val].astype(np.float32)
    y = np.array(CLASSES)[encode_labels(letters)[split.val]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "second_proposal_hio.py").write_text(module_source())
    previous = {}
    if (OUT / "second_proposal_model.json").exists():
        old = json.loads((OUT / "second_proposal_model.json").read_text())
        previous = {r["file"]: r for r in old["models"]}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="3")
    (OUT / "strip.py").write_text(STRIP)
    try:
        for seed, name in SEEDS.items():
            r = subprocess.run([sys.executable, "strip.py", str(ROOT / FINETUNE.format(seed)), name], cwd=OUT, env=env,
                               capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(r.stderr[-3000:])
    finally:
        (OUT / "strip.py").unlink()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data = tmp / "val.npz"
        np.savez(data, x=x, y=y)
        box = tmp / "export"
        shutil.copytree(OUT, box, ignore=shutil.ignore_patterns("*.json", "*.md", "__pycache__"))
        files = list(SEEDS.values())
        gpu = run_check(box, data, files, gpu=True)
        cpu = run_check(box, data, files, gpu=False)

    rows = []
    for seed, name in SEEDS.items():
        g, c = gpu[name], cpu[name]
        rows.append({
            "file": name, "seed": seed, "preset": "v3_153k_pro",
            "source": f"{FINETUNE.format(seed)} (re-saved without optimizer state)",
            "trained_from": (f"Guesser and HIO: {RUN.format(seed)}/model.keras, scripts/research/eval_100ep_fair.py "
                             "(100 + 100 epochs; script in scripts/research/). Reader: those weights fine-tuned 12 epochs on real "
                             "HIO reconstructions + measured error, scripts/research/train_b2_measured_reader.py"),
            "replaces_sha256": previous.get(name, {}).get("sha256"),
            "params_trainable": g["trainable"], "size_mb": round((OUT / name).stat().st_size / 1e6, 2),
            "sha256": sha256(OUT / name), "classes": "abcdefghk", "batch_size": BS,
            "check_gpu": {"correct": g["correct"], "acc": round(g["correct"] / len(y), 5)},
            "check_cpu": {"correct": c["correct"], "acc": round(c["correct"] / len(y), 5),
                          "labels_differing_from_gpu": int(sum(a != b for a, b in zip(g["pred"], c["pred"])))},
            "empty_input_shape": g["empty_input_shape"],
        })
        print(f"{name}: GPU {g['correct']}/{len(y)}  CPU {c['correct']}/{len(y)}  trainable {g['trainable']:,}")
    meta = {
        "model": "NeuroHIO B2: Guesser (51,582) -> 0-weight HIO+ER Fixer -> Reader (107,727, fine-tuned on measured HIO output)",
        "split": "validation, 4,500 images; hold-out test not used",
        "loader": "import second_proposal_hio before keras.models.load_model(..., compile=False)",
        "module_sha256": sha256(OUT / "second_proposal_hio.py"),
        "models": rows,
    }
    (OUT / "second_proposal_model.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
