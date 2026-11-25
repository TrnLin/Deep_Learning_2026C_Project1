"""Compute every number and image the EDA Section 7 page needs; cache to ../cache/results.json.

Inputs (read-only): the arrays dumped from notebooks/01_eda.ipynb with SEED = 19
  state.npz   Z50, JUNK, junk_score, y, X, ...
  s7probe.npz own, maj_lab, maj_share, svc   (over the non-junk images, order of flatnonzero(~JUNK))
  tsne.npz    E (6000x2), sub (indices into all 30,000 images)
The 15-NN neighbours and 15-NN out-of-fold predictions are recomputed here with the notebook's code
(same SEED, same folds) and cross-checked against s7probe.

Run:  ../../../../.venv/bin/python3 compute.py      (CPU, about a minute)
Optional: S7_NB_DIR=/path/to/arrays to point at a different copy of the arrays.
"""
import base64
import io
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.environ.get(
    "S7_NB_DIR",
    "/tmp/claude-2524/-localhome-local-lintran-Coding-Deep-Learning-2026C-Project1/"
    "264da0bd-f2db-4cc0-84c1-ce4b0e98338c/scratchpad/nb",
)
CACHE = os.path.join(HERE, "..", "cache")
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


SEED = 19
CLASSES = list("abcdefghk")
GROUPS = {"near vertical": ["b", "c", "e"], "diagonal": ["a", "d", "f", "g", "h", "k"]}
GROUP_OF = {c: g for g, members in GROUPS.items() for c in members}
K_NB = 15

S = np.load(os.path.join(NB_DIR, "state.npz"))
P = np.load(os.path.join(NB_DIR, "s7probe.npz"))
T = np.load(os.path.join(NB_DIR, "tsne.npz"))
Z50, JUNK, JS, y, X = S["Z50"], S["JUNK"].astype(bool), S["junk_score"], S["y"], S["X"]
N = len(y)
CLEAN = ~JUNK
clean_idx = np.flatnonzero(CLEAN)
Zc, yc = Z50[CLEAN], y[CLEAN]
log(f"loaded: {N} images, {CLEAN.sum()} non-junk")

R = {"classes": CLASSES, "groups": GROUPS, "n_all": int(N), "n_clean": int(CLEAN.sum()),
     "n_junk": int(JUNK.sum()), "k_nb": K_NB, "seed": SEED}
CHECK = {}

# ---------------- 7.1 neighbour-label matrix ----------------
_, nb_idx = NearestNeighbors(n_neighbors=K_NB + 1).fit(Zc).kneighbors(Zc)
nb_lab = yc[nb_idx[:, 1:]]
nb_matrix = np.array([[(nb_lab[yc == a] == b).mean() for b in CLASSES] for a in CLASSES])
R["nb_matrix"] = nb_matrix.round(4).tolist()
own = (nb_lab == yc[:, None]).mean(1)
CHECK["own_matches_probe"] = bool(np.allclose(own, P["own"]))
log("neighbour matrix")

# majority neighbour label, as in the notebook (pandas value_counts().idxmax())
nb_major = np.array([pd.Series(r).value_counts().idxmax() for r in nb_lab])
nb_major_share = (nb_lab == nb_major[:, None]).mean(axis=1)
CHECK["maj_share_matches_probe"] = bool(np.allclose(nb_major_share, P["maj_share"]))
CHECK["maj_lab_matches_probe_frac"] = float((nb_major == P["maj_lab"]).mean())

# ---------------- 7.2 classifiers ----------------
cv7 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
pred_knn = cross_val_predict(KNeighborsClassifier(n_neighbors=15), Zc, yc, cv=cv7, n_jobs=5)
pred = {"15-NN": pred_knn, "RBF-SVM": P["svc"]}
log("15-NN out-of-fold predictions")

share = pd.Series(yc).value_counts(normalize=True)
expected_within = float(np.mean([
    sum(share[b] for b in CLASSES if b != a and GROUP_OF[b] == GROUP_OF[a]) / (1 - share[a]) for a in yc]))
models = {}
for name, p in pred.items():
    wrong = p != yc
    pairs = pd.Series(["–".join(sorted(t)) for t in zip(yc[wrong], p[wrong])]).value_counts()
    conf = np.array([[np.sum((yc == a) & (p == b)) for b in CLASSES] for a in CLASSES])
    models[name] = {
        "acc": float((p == yc).mean()),
        "n_err": int(wrong.sum()),
        "within": float(np.mean([GROUP_OF[a] == GROUP_OF[b] for a, b in zip(yc[wrong], p[wrong])])),
        "pairs": {k: int(v) for k, v in pairs.items()},
        "conf": conf.tolist(),
        "recall": {c: float(conf[i, i] / conf[i].sum()) for i, c in enumerate(CLASSES)},
    }
R["models"] = models
R["expected_within"] = expected_within
all_pairs = ["–".join(sorted((a, b))) for i, a in enumerate(CLASSES) for b in CLASSES[i + 1:]]
R["pair_within"] = {p: GROUP_OF[p[0]] == GROUP_OF[p[-1]] for p in all_pairs}
log("classifier summaries")

# ---------------- 7.3 t-SNE ----------------
E, sub = T["E"], T["sub"]
CHECK["tsne_sub_is_notebook_draw"] = bool((sub == np.random.default_rng(SEED).choice(N, 6000, replace=False)).all())
lo, hi = E.min(0), E.max(0)
En = (E - lo) / (hi - lo)
R["tsne"] = {
    "x": np.round(En[:, 0], 4).tolist(), "y": np.round(En[:, 1], 4).tolist(),
    "lab": [CLASSES.index(c) for c in y[sub]], "junk": JUNK[sub].astype(int).tolist(), "idx": sub.tolist(),
    "n_junk": int(JUNK[sub].sum()),
}

# ---------------- 7.4 purity ladder ----------------
ladder = []
for thr in (0.8, 0.9, 1.0):
    pure = nb_major_share >= thr
    dis = pure & (yc != nb_major)
    cases = pd.Series([f"{b}-region labelled {a}" for a, b in zip(yc[dis], nb_major[dis])]).value_counts()
    ladder.append({"thr": thr, "n": int(pure.sum()), "dis": int(dis.sum()), "rate": float(dis.sum() / pure.sum()),
                   "cases": [[k, int(v)] for k, v in cases.head(3).items()]})
R["ladder"] = ladder
fine = []   # every agreement level k/15 for k = 8..15 (exactly k agree, not "at least")
for k in range(8, 16):
    m = np.isclose(nb_major_share, k / 15)
    fine.append({"k": k, "n": int(m.sum()), "dis": int((m & (yc != nb_major)).sum())})
R["ladder_fine"] = fine

# ---------------- 7.4/7.5 suspects ----------------
suspect = (nb_major != yc) & (nb_major_share >= 0.8)
sus_pos = np.flatnonzero(suspect)
sus_order = sus_pos[np.argsort(-nb_major_share[sus_pos], kind="stable")]
R["n_suspect"] = int(suspect.sum())
R["suspect_within"] = float(np.mean([GROUP_OF[a] == GROUP_OF[b] for a, b in zip(yc[suspect], nb_major[suspect])]))
sus_js = JS[clean_idx[sus_pos]]
R["suspect_junk_score"] = {"max": float(sus_js.max()), "median": float(np.median(sus_js)),
                           "n_above_0.01": int((sus_js > 0.01).sum())}
R["suspect_pairs"] = [[k, int(v)] for k, v in pd.Series(
    [f"{a}|{b}" for a, b in zip(yc[suspect], nb_major[suspect])]).value_counts().items()]


def png_uri(img):
    a = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


R["suspects"] = [{
    "i": int(clean_idx[j]), "lab": str(yc[j]), "maj": str(nb_major[j]), "share": float(nb_major_share[j]),
    "js": float(JS[clean_idx[j]]), "svc": str(P["svc"][j]), "png": png_uri(X[clean_idx[j]]),
} for j in sus_order]

typical_rng = np.random.default_rng(SEED)


def typical(c, n):   # random non-junk members whose neighbours mostly agree with their label (notebook rule)
    pool = clean_idx[(yc == c) & (nb_major == c) & (nb_major_share >= 0.6)]
    return typical_rng.choice(pool, n, replace=False)


R["typical"] = {}
for c in "dgfk":     # same rule and draw order as the notebook (d, g, f, k), 12 per class instead of 5
    idx = typical(c, 12)
    R["typical"][c] = [{"i": int(i), "png": png_uri(X[i])} for i in idx]
log("suspects and thumbnails")

R["check"] = CHECK
out = os.path.join(CACHE, "results.json")
with open(out, "w") as f:
    json.dump(R, f, separators=(",", ":"))
log(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")

# short console summary to compare with the notebook
print(json.dumps({
    "check": CHECK,
    "diag": {c: round(nb_matrix[i, i], 2) for i, c in enumerate(CLASSES)},
    "acc": {k: round(v["acc"], 4) for k, v in models.items()},
    "within": {k: round(v["within"], 4) for k, v in models.items()},
    "expected_within": round(expected_within, 4),
    "top_svm_pairs": sorted(((v / models["RBF-SVM"]["n_err"], k) for k, v in models["RBF-SVM"]["pairs"].items()),
                            reverse=True)[:6],
    "ladder": [(d["thr"], d["n"], d["dis"], round(d["rate"], 4)) for d in ladder],
    "n_suspect": R["n_suspect"], "suspect_within": R["suspect_within"],
    "suspect_pairs": R["suspect_pairs"][:6], "suspect_junk_score": R["suspect_junk_score"],
}, indent=1))
