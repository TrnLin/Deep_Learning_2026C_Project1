"""Score the three exported (fine-tuned) B2 files on the validation split and write src_data/finetune_seeds.json.

Same prediction path as the export check: predict_on_batch at batch 1,024 on GPU. Run like extract.py:

    cd <research worktree>
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts/research <main checkout>/.venv/bin/python3 \
        <this folder>/extract_seeds.py <repo>/exports/second_proposal_model

Validation part only. The hold-out test part is never touched.
"""
import json
import sys
from pathlib import Path

import keras
import numpy as np

import neuro_physics_hio  # noqa: F401  (registers StaticMultiStartHIOLayer)
from p1.config import JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split

HERE = Path(__file__).resolve().parent
FILES = {19: "second_proposal_model.keras", 20: "second_proposal_model_seed20.keras", 21: "second_proposal_model_seed21.keras"}


def main():
    folder = Path(sys.argv[1])
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)[split.val]
    x = X[split.val].astype(np.float32)
    clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD
    rows = []
    for seed, name in FILES.items():
        model = keras.models.load_model(folder / name, compile=False)
        pred = np.concatenate([np.asarray(model.predict_on_batch(x[i:i + 1024])).argmax(1) for i in range(0, len(x), 1024)])
        fk = clean & (((pred == 5) & (y == 8)) | ((pred == 8) & (y == 5)))
        rows.append({"seed": seed, "file": name, "correct_all": int((pred == y).sum()),
                     "acc_all": float((pred == y).mean()), "acc_nonjunk": float((pred[clean] == y[clean]).mean()),
                     "correct_nonjunk": int((pred[clean] == y[clean]).sum()), "errs_fk": int(fk.sum())})
        print(rows[-1])
    (HERE / "src_data/finetune_seeds.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
