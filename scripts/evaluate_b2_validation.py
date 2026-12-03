"""Score the B2 export files on the validation part and keep what Section 7 of the report needs.

    python3 scripts/evaluate_b2_validation.py --device gpu   # seeds 19, 20, 21 on one RTX A6000
    python3 scripts/evaluate_b2_validation.py --device cpu   # seed 19 with no GPU visible

Labels come from second_proposal_hio.predict_fn at batch size 1,024 after a warm-up call on the first 8 images,
exactly as in the hold-out protocol (results/b2-holdout-plan.json). For the submitted file (seed 19) a second
model with the same weights also returns the Fixer's rebuilt digit and its fit error e for every image; the
rebuilt digits are kept only for the misclassified non-junk images, which Figure F7.2 draws from.
Only the training and validation parts are read; the hold-out test part is never touched.
Results are merged into results/b2-validation-eval.json under the device name.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPORT = REPO / "exports" / "second_proposal_model"
FILES = {19: "second_proposal_model.keras", 20: "second_proposal_model_seed20.keras",
         21: "second_proposal_model_seed21.keras"}
OUT = REPO / "results" / "b2-validation-eval.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=["gpu", "cpu"], required=True)
    parser.add_argument("--data", default=str(REPO / "student_dataset.npz"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.device == "gpu" else ""
    sys.path[:0] = [str(REPO / "src"), str(EXPORT)]

    import keras
    import numpy as np
    import tensorflow as tf
    import second_proposal_hio
    from p1.config import CLASSES
    from p1.data import encode_labels, load_data, make_split
    from p1.junk import junk_scores_for_split
    from p1.config import JUNK_THRESHOLD

    X, y = load_data(args.data)
    split = make_split(y)
    assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
    junk = junk_scores_for_split(X, y, split, use_cache=False)["val"] > JUNK_THRESHOLD
    Xv, yv = X[split.val].astype(np.float32), encode_labels(np.asarray(y)[split.val])

    gpus = tf.config.list_physical_devices("GPU")
    out = {"device": tf.config.experimental.get_device_details(gpus[0]).get("device_name") if gpus else "CPU only",
           "batch_size": 1024, "n": int(len(yv)), "n_nonjunk": int((~junk).sum()),
           "keras": keras.__version__, "tensorflow": tf.__version__, "seeds": {}}
    seeds = [19, 20, 21] if args.device == "gpu" else [19]
    for seed in seeds:
        model = keras.models.load_model(EXPORT / FILES[seed], compile=False)
        second_proposal_hio.predict_fn(model, Xv[:8])  # warm-up, as in the hold-out protocol
        t0 = time.perf_counter()
        letters = second_proposal_hio.predict_fn(model, Xv, batch_size=1024)
        seconds = time.perf_counter() - t0
        pred = np.array([CLASSES.index(c) for c in letters])
        ok = pred == yv
        row = {"file": FILES[seed], "correct": int(ok.sum()), "nonjunk_correct": int(ok[~junk].sum()),
               "junk_correct": int(ok[junk].sum()), "seconds_one_pass": round(seconds, 2),
               "predictions": "".join(letters)}
        if seed == 19:
            # Same weights, extra outputs: the Fixer's digit and fit error, and the class probabilities.
            hio = model.get_layer("static_hio")
            probe = keras.Model(model.inputs, [model.outputs[0], *hio.output])
            probs, digits, errs = [], [], []
            for i in range(0, len(Xv), 1024):
                p, d, e = probe.predict_on_batch(Xv[i:i + 1024])
                probs.append(np.asarray(p)), digits.append(np.asarray(d)), errs.append(np.asarray(e)[:, 0])
            probs, digits, errs = np.concatenate(probs), np.concatenate(digits), np.concatenate(errs)
            wrong_nj = np.flatnonzero(~ok & ~junk)
            row.update({
                "probe_label_agreement": int((probs.argmax(1) == pred).sum()),
                "fit_error": [round(float(v), 6) for v in errs],
                "prob_top": [round(float(v), 4) for v in probs.max(1)],
                "prob_true": [round(float(v), 4) for v in probs[np.arange(len(yv)), yv]],
                "rebuilt_digits_wrong_nonjunk": {int(i): np.round(digits[i], 4).tolist() for i in wrong_nj},
            })
        out["seeds"][str(seed)] = row
        print(f"seed {seed}: {row['correct']} / {len(yv)}, non-junk {row['nonjunk_correct']} / {(~junk).sum()}, "
              f"{seconds:.2f} s")
    out["labels"] = "".join(np.asarray(CLASSES)[yv])
    out["junk_flags"] = "".join("1" if j else "0" for j in junk)
    if args.device == "cpu":
        out = {k: out[k] for k in ("device", "batch_size", "n", "n_nonjunk", "keras", "tensorflow", "seeds")}

    merged = json.loads(OUT.read_text()) if OUT.exists() else {
        "what": __doc__.strip().splitlines()[0], "split": "ce1ae4ceb3b1", "partition": "validation"}
    merged[args.device] = out
    OUT.write_text(json.dumps(merged, separators=(",", ":")) + "\n")  # compact: it holds per-image arrays


if __name__ == "__main__":
    main()
