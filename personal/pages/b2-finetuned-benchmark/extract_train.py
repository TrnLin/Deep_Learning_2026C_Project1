"""Train vs validation for the exported fine-tuned B2 files, the pre-fine-tune file and the submitted CNN.

Same prediction path as extract.py (predict_on_batch, batch 1,024, GPU) on all 21,000 training spectra and the 4,500
validation spectra. Writes src_data/trainval.json. Run from the repo root:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:exports/second_proposal_model <main checkout>/.venv/bin/python3 \
        personal/pages/b2-finetuned-benchmark/extract_train.py --old <seed-19 export before the fine-tune>

The hold-out test part is never touched.
"""
import argparse
import json
from pathlib import Path

import keras
import numpy as np

import second_proposal_hio  # noqa: F401
from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split

HERE = Path(__file__).resolve().parent
EXP = Path("exports/second_proposal_model")


def probs(model, x, bs=1024):
    return np.concatenate([np.asarray(model.predict_on_batch(x[i:i + bs])) for i in range(0, len(x), bs)])


def stats(P, y, clean):
    pred = P.argmax(1)
    ok = pred == y
    ce = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
    conf = P.max(1)
    part = lambda m: {"n": int(m.sum()), "correct": int(ok[m].sum()), "acc": float(ok[m].mean()), "ce": float(ce[m].mean()),
                      "conf": float(conf[m].mean())}
    return {"all": part(np.ones_like(clean)), "nj": part(clean), "junk": part(~clean),
            "recall_nj": [float(ok[clean & (y == c)].mean()) for c in range(9)],
            "conf_hist_nj": np.histogram(conf[clean], bins=20, range=(0, 1))[0].tolist(),
            "conf_hist_nj_wrong": np.histogram(conf[clean & ~ok], bins=20, range=(0, 1))[0].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    a = ap.parse_args()
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    parts = {"train": (X[split.train].astype(np.float32), y[split.train], junk["train"] <= JUNK_THRESHOLD),
             "val": (X[split.val].astype(np.float32), y[split.val], junk["val"] <= JUNK_THRESHOLD)}
    models = {"ft19": EXP / "second_proposal_model.keras", "ft20": EXP / "second_proposal_model_seed20.keras",
              "ft21": EXP / "second_proposal_model_seed21.keras", "old19": Path(a.old), "cnn": Path("exports/s4043097_project1_model.keras")}
    out = {"n_train": int(len(split.train)), "n_val": int(len(split.val))}
    for key, path in models.items():
        m = keras.models.load_model(path, compile=False)
        out[key] = {p: stats(probs(m, x), yy, c) for p, (x, yy, c) in parts.items()}
        print(key, {p: round(100 * v["nj"]["acc"], 2) for p, v in out[key].items()}, flush=True)
    (HERE / "src_data/trainval.json").write_text(json.dumps(out, indent=1))
    print("wrote src_data/trainval.json")


if __name__ == "__main__":
    main()
