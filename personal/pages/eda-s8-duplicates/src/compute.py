"""Compute every number and image the EDA Section 8 page needs; cache to ../cache/results.json.

Same method as Section 8 of notebooks/01_eda.ipynb (SEED = 19):
  8.1 exact copies (bytes, rounded to 3 decimals, and after centred mirror / transpose / 90° rotation)
  8.2 nearest-neighbour RMS distance over all 1,024 pixels (brute force, all 30,000 images)
  8.3 label agreement with the nearest non-junk neighbour, by distance decile
Inputs (read-only): student_dataset.npz from the repo root, and the junk flags dumped from the notebook
(state.npz, key JUNK). Set S8_NB_DIR to point at a different copy of state.npz.

Run:  ../../../../.venv/bin/python3 compute.py      (CPU, under a minute)
"""
import base64
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NB_DIR = Path(os.environ.get(
    "S8_NB_DIR",
    "/tmp/claude-2524/-localhome-local-lintran-Coding-Deep-Learning-2026C-Project1/"
    "264da0bd-f2db-4cc0-84c1-ce4b0e98338c/scratchpad/nb"))
CACHE = HERE.parent / "cache"
CACHE.mkdir(exist_ok=True)
SEED = 19
CLASSES = list("abcdefghk")

with np.load(ROOT / "student_dataset.npz", allow_pickle=False) as d:
    X, y = d["images"], d["labels"]
N = len(y)
JUNK = np.load(NB_DIR / "state.npz")["JUNK"].astype(bool)
assert len(JUNK) == N
CLEAN = ~JUNK
flat = X.reshape(N, -1)


def png(img, scale=1):
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a, "L")
    if scale > 1:
        im = im.resize((32 * scale, 32 * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


R = {"n_all": int(N), "n_clean": int(CLEAN.sum()), "n_junk": int(JUNK.sum()), "seed": SEED}

# ---------------- 8.1 exact copies ----------------
NEG = (-np.arange(32)) % 32
mirror_lr = lambda a: a[..., :, NEG]
transpose_c = lambda a: np.swapaxes(a, -1, -2)
rot90_c = lambda a: transpose_c(mirror_lr(a))


def hashes(images, decimals=None):
    rows = images.reshape(len(images), -1)
    if decimals is not None:
        rows = np.round(rows, decimals)
    return pd.Series([hashlib.sha1(r.tobytes()).hexdigest() for r in rows])


h3 = hashes(X, 3)
exact = [{"check": "Identical bytes", "n": int((hashes(X).value_counts() > 1).sum())},
         {"check": "Identical after rounding to 3 decimals", "n": int((h3.value_counts() > 1).sum())}]
h3set = set(h3)
for name, f in [("Mirror of one image equals another", mirror_lr),
                ("Transpose of one image equals another", transpose_c),
                ("90° rotation of one image equals another", rot90_c)]:
    ht = hashes(f(X), 3)
    exact.append({"check": name, "n": int(ht.isin(h3set).sum() - (ht == h3).sum())})
R["exact"] = exact
print("8.1", exact)

# ---------------- 8.2 nearest neighbour, all images ----------------
dist, idx = NearestNeighbors(n_neighbors=2, algorithm="brute").fit(flat).kneighbors(flat)
nn_rms = dist[:, 1] / np.sqrt(flat.shape[1])
nn_other = idx[:, 1]
edges = np.round(np.arange(0, 0.1451, 0.0025), 4)
R["hist"] = {"edges": edges.tolist(),
             "clean": np.histogram(nn_rms[CLEAN], edges)[0].tolist(),
             "junk": np.histogram(nn_rms[JUNK], edges)[0].tolist()}
R["quant"] = {grp: [float(v) for v in np.quantile(nn_rms[m], [0, 0.001, 0.01, 0.5])]
              for grp, m in [("all", np.ones(N, bool)), ("non-junk", CLEAN), ("junk", JUNK)]}
grid = np.round(np.arange(0, 0.1451, 0.0025), 4)
R["cum"] = {"x": grid.tolist(), "all": [int((nn_rms < t).sum()) for t in grid],
            "clean": [int((nn_rms[CLEAN] < t).sum()) for t in grid]}
R["min_rms"] = float(nn_rms.min())
R["median_clean"] = float(np.median(nn_rms[CLEAN]))
print("min", R["min_rms"], "median clean", R["median_clean"])

seen, pairs = set(), []
for i in np.argsort(nn_rms):
    key = tuple(sorted((int(i), int(nn_other[i]))))
    if key not in seen:
        seen.add(key)
        pairs.append(key)
    if len(pairs) == 12:
        break
R["closest"] = [{"i": i, "j": j, "yi": str(y[i]), "yj": str(y[j]), "ji": bool(JUNK[i]), "jj": bool(JUNK[j]),
                 "rms": rms(flat[i], flat[j]), "img_i": png(X[i]), "img_j": png(X[j])} for i, j in pairs]
print("closest pairs same label:", sum(p["yi"] == p["yj"] for p in R["closest"][:8]), "of 8")

# what an RMS difference looks like: one typical non-junk image + gaussian noise at several RMS levels
rng = np.random.default_rng(SEED)
cand = np.flatnonzero(CLEAN & (np.abs(nn_rms - np.median(nn_rms[CLEAN])) < 0.001))
ref = int(rng.choice(cand))
noise = rng.standard_normal(X[ref].shape)
noise /= np.sqrt((noise ** 2).mean())
levels = [0.01, 0.03, R["min_rms"], float(nn_rms[ref])]
ruler = []
for lv in levels[:3]:
    ruler.append({"rms": lv, "img": png(np.clip(X[ref] + lv * noise, 0, 1), 3)})
ruler.append({"rms": float(nn_rms[ref]), "img": png(X[nn_other[ref]], 3), "neighbour": True,
              "label": str(y[nn_other[ref]])})
R["ruler"] = {"ref": ref, "label": str(y[ref]), "img": png(X[ref], 3), "items": ruler}

# a browser of random images and their nearest neighbour (half junk, half non-junk would mislead: keep true mix)
pick = rng.choice(N, 48, replace=False)
R["browse"] = [{"i": int(i), "j": int(nn_other[i]), "yi": str(y[i]), "yj": str(y[nn_other[i]]),
                "ji": bool(JUNK[i]), "jj": bool(JUNK[nn_other[i]]), "rms": float(nn_rms[i]),
                "img_i": png(X[i]), "img_j": png(X[nn_other[i]])} for i in pick]

# ---------------- 8.3 label agreement by distance decile, non-junk ----------------
fc, yc = flat[CLEAN], y[CLEAN]
dc, ic = NearestNeighbors(n_neighbors=2, algorithm="brute").fit(fc).kneighbors(fc)
rms_c = dc[:, 1] / np.sqrt(fc.shape[1])
same = yc[ic[:, 1]] == yc
dec = pd.qcut(rms_c, 10, labels=False)
R["deciles"] = [{"d": f"D{k + 1}", "lo": float(rms_c[dec == k].min()), "hi": float(rms_c[dec == k].max()),
                 "same": float(same[dec == k].mean()),
                 "mix": {c: float((yc[dec == k] == c).mean()) for c in CLASSES}} for k in range(10)]
R["mix_all"] = {c: float((yc == c).mean()) for c in CLASSES}
o = np.argsort(rms_c)[:100]
R["closest100"] = {"same": float(same[o].mean()), "lo": float(rms_c[o].min()), "hi": float(rms_c[o].max())}
R["per_class_same"] = {c: float(same[yc == c].mean()) for c in CLASSES}
R["per_class_median_rms"] = {c: float(np.median(rms_c[yc == c])) for c in CLASSES}
print("deciles", [round(r["same"], 2) for r in R["deciles"]], "closest100", R["closest100"])

json.dump(R, open(CACHE / "results.json", "w"))
print("wrote", CACHE / "results.json", os.path.getsize(CACHE / "results.json") // 1024, "KB")
