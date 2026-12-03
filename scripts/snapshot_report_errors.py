"""Build results/report/final_val_nonjunk_errors.npz (report figure F7.2). Validation part only.

Usage, from the main checkout (it holds student_dataset.npz, runs/ and cache/):
    PYTHONPATH=src .venv/bin/python3 scripts/snapshot_report_errors.py <main checkout> <output dir>
"""
import sys, glob
import numpy as np
from p1.data import load_data, make_split, encode_labels, CLASSES
M, OUT = sys.argv[1], sys.argv[2]
X, y = load_data(f"{M}/student_dataset.npz")
split = make_split(y)                       # seed 19, fingerprint ce1ae4ceb3b1; only split.val is used below
val = split.val
yv = encode_labels(y[val])
pred = np.load(f"{M}/runs/20261120-172448_cnn_base_7abc102c/val_pred.npy")
junk = np.load(f"{M}/cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz")["val"]
src_f = glob.glob(f"{M}/cache/sources_val_ce1ae4ceb3b1_22_8_800_100_0.9_*.npz")[0]
src = np.load(src_f)
nonjunk = junk <= 0.5
assert len(pred) == len(val) == len(junk) == src["sources"].shape[0] == 4500
print("val correct", int((pred == yv).sum()), "non-junk", int(nonjunk.sum()), "non-junk correct", int((pred == yv)[nonjunk].sum()))
err = np.where((pred != yv) & nonjunk)[0]
print("non-junk errors", len(err))
np.savez_compressed(f"{OUT}/final_val_nonjunk_errors.npz",
    val_position=err.astype(np.int32), dataset_index=val[err].astype(np.int32),
    true=yv[err].astype(np.int8), pred=pred[err].astype(np.int8),
    junk_score=junk[err].astype(np.float32),
    source=src["sources"][err].astype(np.float16), roundtrip_rms=src["error"][err].astype(np.float32),
    classes=np.array(CLASSES))
