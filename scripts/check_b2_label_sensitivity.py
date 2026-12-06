"""Batch-size and XLA sensitivity of the submitted file, on the 4,500 validation images only (never the test part).

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python3 scripts/check_b2_label_sensitivity.py results/b2-label-sensitivity.json

Scores the file at batch sizes 1,024 and 128, then again at 1,024 with XLA switched off, and counts the labels that
change (report Section 3.2). Run on a GPU: Keras uses XLA only when a GPU is present.
"""
import datetime
import hashlib
import json
import sys

sys.path[:0] = ["src", "exports/second_proposal_model"]
import keras  # noqa: E402
import second_proposal_hio  # noqa: E402  (registers the Fixer layer)
from p1.data import load_data, make_split  # noqa: E402

MODEL = "submission/s4043097_project1_model.keras"

X, y = load_data("student_dataset.npz")
sp = make_split(y, seed=19)
assert sp.fingerprint() == "ce1ae4ceb3b1"
Xv, yv = X[sp.val], y[sp.val]

m = keras.models.load_model(MODEL, compile=False)
m.predict_on_batch(Xv[:8])
p1024 = second_proposal_hio.predict_fn(m, Xv, 1024)
p128 = second_proposal_hio.predict_fn(m, Xv, 128)
m2 = keras.models.load_model(MODEL, compile=False)
m2.compile(jit_compile=False)
pn = second_proposal_hio.predict_fn(m2, Xv, 1024)

out = {
    "what": "Batch-size and XLA sensitivity of the submitted file (report Section 3.2). Validation part only; "
            "the hold-out test part was not used.",
    "date": datetime.date.today().isoformat(),
    "device": "one NVIDIA RTX A6000",
    "script": "scripts/check_b2_label_sensitivity.py",
    "model_sha256": hashlib.sha256(open(MODEL, "rb").read()).hexdigest(),
    "split": sp.fingerprint(),
    "n": len(yv),
    "correct_batch_1024": int((p1024 == yv).sum()),
    "correct_batch_128": int((p128 == yv).sum()),
    "labels_differing_128_vs_1024": int((p1024 != p128).sum()),
    "correct_batch_1024_xla_off": int((pn == yv).sum()),
    "labels_differing_xla_off_vs_on": int((pn != p1024).sum()),
    "note": "GPU runs of this file differ by a few labels (3,963 and 3,964 at batch 1,024), so the XLA count varies "
            "slightly between runs.",
}
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    with open(sys.argv[1], "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
