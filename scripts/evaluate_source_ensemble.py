"""Three-seed probability average of the width-32 CNNs trained with source-domain augmentation, on validation.

Run from the project root:  PYTHONPATH=src python3 scripts/evaluate_source_ensemble.py
Writes results/hybrid_cnn_source.json (one row in the format of results/hybrid_cnn.json, which the experiment
page reads) and runs/<run_id>/val_pred.npy. CPU only. The ensemble is not packaged or timed here: its cost is
that of the rotation ensemble (three models of the same architecture), so parameters and MACs are filled in
and the timings are left empty.
"""
import datetime as dt
import json
from pathlib import Path

from p1.config import JUNK_THRESHOLD, select_gpu

select_gpu(None)

import keras  # noqa: E402
import numpy as np  # noqa: E402

from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.measure import accuracy_report, count_macs, count_params, environment_info  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

MEMBERS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
           21: "20261120-172956_cnn_base_3b2c2f83"}

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
junk = junk_scores_for_split(X, letters, split)["val"] > JUNK_THRESHOLD
images, y = X[split.val], encode_labels(letters[split.val])

probabilities, sizes, macs = [], [], 0
for seed, run in MEMBERS.items():
    model = keras.models.load_model(Path("runs") / run / "model.keras", compile=False)
    probabilities.append(predict_proba(model, images))
    sizes.append(count_params(model))
    macs += count_macs(model)
    print(f"seed {seed}: {(probabilities[-1].argmax(axis=1) == y).mean():.2%}")
predicted = np.mean(probabilities, axis=0).argmax(axis=1)
report = accuracy_report(y, predicted, junk)
print(f"average of {len(MEMBERS)}: {report['acc_all']:.2%} all, {report['acc_nonjunk']:.2%} non-junk "
      f"({int((predicted == y).sum())} of {len(y)})")

started = dt.datetime.now().astimezone()
run_id = f"{started:%Y%m%d-%H%M%S}_hybrid_cnn_source"
row = {
    "model": "hybrid_cnn", "run_id": run_id, "started": started.isoformat(timespec="seconds"),
    "model_args": {"members": "source-domain augmentation"}, "seed": " + ".join(map(str, MEMBERS)),
    "tags": ["ensemble", "probability average", "source-domain"],
    "notes": "Equal-weight average of three width-32 CNNs trained with source-domain affine + elastic "
             "augmentation (p1.augment src_* settings). Evaluated on validation only; not packaged or timed.",
    "split": split.fingerprint(), "split_seed": split.seed, "n_val": int(len(y)), "val": report,
    "junk_threshold": JUNK_THRESHOLD,
    "params_total": sum(s["params_total"] for s in sizes),
    "params_trainable": sum(s["params_trainable"] for s in sizes),
    "params_non_trainable": sum(s["params_non_trainable"] for s in sizes),
    "macs": macs, "timing_cpu": None, "timing_gpu": None, "env": environment_info(),
    "member_run_ids": {str(seed): run for seed, run in MEMBERS.items()}, "schedule": "ensemble",
}
out = Path("runs") / run_id
out.mkdir(parents=True, exist_ok=True)
np.save(out / "val_pred.npy", predicted)
Path("results/hybrid_cnn_source.json").write_text(json.dumps(row, indent=2) + "\n")
print("wrote results/hybrid_cnn_source.json and", out / "val_pred.npy")
