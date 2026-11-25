"""Recompute EDA Section 6 (junk single-line images) exactly as in notebooks/01_eda.ipynb (SEED = 19)
and write ../cache/results.json for build_html.py.

Run:  ../../../../.venv/bin/python compute.py      (about 1-2 minutes)
"""
import base64
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(HERE, "..", "cache", "results.json")
SEED = 19
CLASSES = list("abcdefghk")

with np.load(os.path.join(ROOT, "student_dataset.npz"), allow_pickle=False) as d:
    X, y = d["images"], d["labels"]
N = len(X)
flat = X.reshape(N, -1)
counts = pd.Series(y).value_counts().reindex(CLASSES)
rng = np.random.default_rng(7)


def enc(i):
    return base64.b64encode(np.round(X[i] * 255).astype(np.uint8).tobytes()).decode()


# --- orientation (Section 5) ---
rr, cc = np.mgrid[0:32, 0:32]
inner = ((rr > 0) & (cc > 0)).ravel()
DX, DY = (cc - 16).ravel(), -(rr - 16).ravel()
MASK = (~((np.abs(cc - 16) <= 1) & (np.abs(rr - 16) <= 1))).ravel() & inner
W = np.clip(flat - np.median(flat, axis=1, keepdims=True), 0, None) * MASK
s = W.sum(axis=1)
mxx, myy, mxy = W @ (DX * DX) / s, W @ (DY * DY) / s, W @ (DX * DY) / s
theta = 0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy)) % 180
anis = np.sqrt((mxx - myy) ** 2 + 4 * mxy ** 2) / (mxx + myy)
mean_b = flat.mean(axis=1)

# --- 6.1 ---
pca50 = PCA(n_components=50, random_state=SEED).fit(flat)
Z50 = pca50.transform(flat)


def evenness(labels):
    share = pd.Series(labels).value_counts(normalize=True).values
    return float(-(share * np.log(share)).sum() / np.log(len(CLASSES)))


def junk_clusters(n_clusters, seed, min_even=0.97):
    lab = KMeans(n_clusters=n_clusters, n_init=4, random_state=seed).fit_predict(Z50)
    ev = np.array([evenness(y[lab == k]) for k in range(n_clusters)])
    return lab, ev, np.isin(lab, np.flatnonzero(ev >= min_even))


km, ev, junk_seed = junk_clusters(30, SEED)
clusters = []
for k in np.argsort(-ev):
    m = km == k
    mem = np.flatnonzero(m)
    clusters.append({
        "id": int(k), "n": int(m.sum()), "evenness": round(float(ev[k]), 4), "junk": bool(ev[k] >= 0.97),
        "labels": [int((y[m] == c).sum()) for c in CLASSES],
        "samples": [enc(i) for i in rng.choice(mem, 12, replace=False)],
    })
print("6.1 done", int(junk_seed.sum()))

# --- 6.2 ---
stability = []
for n_k, seed in [(20, SEED), (30, SEED + 1), (30, SEED + 2), (40, SEED), (50, SEED), (60, SEED)]:
    _, ev_k, j_k = junk_clusters(n_k, seed)
    stability.append({"clusters": n_k, "seed": seed, "junk_clusters": int((ev_k >= 0.97).sum()),
                      "junk_images": int(j_k.sum()), "agreement": float((j_k == junk_seed).mean()),
                      "best_non_junk": float(ev_k[ev_k < 0.97].max())})
print("6.2 done")

# --- 6.3 ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
score = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                          Z50, junk_seed.astype(int), cv=cv, method="predict_proba")[:, 1]
JUNK = score > 0.5
hist_edges = np.linspace(0, 1, 51)
pool = np.flatnonzero((score > 0.05) & (score < 0.95))
pool = pool[np.argsort(score[pool])]
if len(pool) > 700:
    pool = pool[np.linspace(0, len(pool) - 1, 700).astype(int)]
scores = {
    "hist": np.histogram(score, bins=hist_edges)[0].tolist(),
    "count_above": [int((score > t).sum()) for t in np.round(np.arange(0, 1.001, 0.01), 2)],  # threshold slider
    "pool": [{"s": round(float(score[i]), 3), "y": str(y[i]), "b": enc(i), "inSeed": bool(junk_seed[i])} for i in pool],
    "clear_junk": [enc(i) for i in rng.choice(np.flatnonzero(score > 0.99), 10, replace=False)],
    "clear_real": [enc(i) for i in rng.choice(np.flatnonzero(score < 0.01), 10, replace=False)],
    "flagged": int(JUNK.sum()), "seed_n": int(junk_seed.sum()),
    "both": int((JUNK & junk_seed).sum()), "only_score": int((JUNK & ~junk_seed).sum()),
    "only_seed": int((junk_seed & ~JUNK).sum()),
    "uncertain": int(((score > 0.2) & (score < 0.8)).sum()),
}
print("6.3 done", scores["flagged"])

# --- 6.4 ---
jc = pd.Series(y[JUNK]).value_counts().reindex(CLASSES)
exp = JUNK.sum() * counts / N
chi = stats.chisquare(jc.values, exp.values)
pred = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), Z50, y,
                         cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))
jf = np.column_stack([Z50[JUNK], theta[JUNK], anis[JUNK], mean_b[JUNK]])
cvj = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
acc_lr = (cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), jf, y[JUNK], cv=cvj) == y[JUNK]).mean()
acc_kn = (cross_val_predict(make_pipeline(StandardScaler(), KNeighborsClassifier(15)), jf, y[JUNK], cv=cvj) == y[JUNK]).mean()
tests = {"junk_counts": jc.astype(int).tolist(), "expected": exp.round(1).tolist(), "class_sizes": counts.astype(int).tolist(),
         "chi2": float(chi.statistic), "p": float(chi.pvalue),
         "acc_all": float((pred == y).mean()), "acc_real": float((pred[~JUNK] == y[~JUNK]).mean()),
         "acc_junk": float((pred[JUNK] == y[JUNK]).mean()), "acc_junk_lr": float(acc_lr), "acc_junk_knn": float(acc_kn)}
print("6.4 done", tests["acc_real"], tests["acc_junk"])

# --- 6.5 ---
b_o = np.arange(0, 181, 5)
b_m = np.linspace(0.18, 0.38, 41)
look = {"orient_edges": b_o.tolist(), "bright_edges": b_m.round(4).tolist(),
        "orient_junk": np.histogram(theta[JUNK], bins=b_o, density=True)[0].round(5).tolist(),
        "orient_real": np.histogram(theta[~JUNK], bins=b_o, density=True)[0].round(5).tolist(),
        "bright_junk": np.histogram(mean_b[JUNK], bins=b_m, density=True)[0].round(4).tolist(),
        "bright_real": np.histogram(mean_b[~JUNK], bins=b_m, density=True)[0].round(4).tolist(),
        "med_junk": float(np.median(mean_b[JUNK])), "med_real": float(np.median(mean_b[~JUNK])),
        "dark1000": float(JUNK[np.argsort(mean_b)[:1000]].mean())}

# --- 6.6 ---
folds = []
for f, (tr, va) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(Z50, y)):
    row = {"fold": f + 1}
    for name, idx in [("all", tr), ("clean", tr[~JUNK[tr]])]:
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Z50[idx], y[idx]).predict(Z50[va])
        row[name + "_all"] = float((p == y[va]).mean())
        row[name + "_real"] = float((p[~JUNK[va]] == y[va][~JUNK[va]]).mean())
    folds.append(row)
print("6.6 done")

json.dump({"N": N, "classes": CLASSES, "pca_var": float(pca50.explained_variance_ratio_.sum()),
           "clusters": clusters, "stability": stability, "scores": scores, "tests": tests, "look": look,
           "folds": folds, "junk_share": float(JUNK.mean())}, open(OUT, "w"))
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
