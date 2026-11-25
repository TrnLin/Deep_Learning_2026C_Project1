"""Data for the PCA-100 + RBF-SVM explainer (the best Section 9 baseline, SEED 19).

Refits the exact notebook pipeline -- PCA(100) -> StandardScaler -> SVC(C=10, RBF, gamma='scale') on the
non-junk training rows of the 80/20 stratified split -- checks it reproduces the notebook's 79.2% / 86.7%,
then extracts what the page needs to show how it works inside.
"""
import base64, io, json, os, time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STATE = Path(os.environ.get("S7_NB_DIR", "/tmp/claude-2524/-localhome-local-lintran-Coding-Deep-Learning-2026C-Project1/"
                            "264da0bd-f2db-4cc0-84c1-ce4b0e98338c/scratchpad/nb")) / "state.npz"
SEED, CLASSES, K, C = 19, list("abcdefghk"), 100, 10

def png(a, scale=3, vmin=0.0, vmax=1.0):
    t = np.clip((np.asarray(a, float) - vmin) / (vmax - vmin), 0, 1)
    im = Image.fromarray((t * 255).astype(np.uint8), "L")
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def f32(a):
    return base64.b64encode(np.asarray(a, np.float32).tobytes()).decode()

def main():
    with np.load(ROOT / "student_dataset.npz") as d:
        X, y = d["images"], d["labels"]
    JUNK = np.load(STATE)["JUNK"]
    N = len(y); flat = X.reshape(N, -1)
    tr, va = train_test_split(np.arange(N), test_size=0.2, stratify=y, random_state=SEED)
    trc = tr[~JUNK[tr]]

    t0 = time.time()
    pca = PCA(K, random_state=SEED).fit(flat[trc])
    Ztr = pca.transform(flat[trc]); sc = StandardScaler().fit(Ztr); Str = sc.transform(Ztr)
    svm = SVC(C=C).fit(Str, y[trc])
    fit_s = time.time() - t0
    Sva = sc.transform(pca.transform(flat[va]))
    t0 = time.time(); pred = svm.predict(Sva); ms = (time.time() - t0) / len(va) * 1000
    ok = pred == y[va]; acc_all, acc_clean = ok.mean(), ok[~JUNK[va]].mean()
    print(f"fit {fit_s:.0f}s | all {acc_all:.3f} non-junk {acc_clean:.3f} | {ms:.2f} ms/img")
    assert round(acc_all, 3) == 0.792 and round(acc_clean, 3) == 0.867, "does not reproduce the notebook"

    gamma = float(svm._gamma)
    sv_idx = svm.support_                      # indices into trc
    n_sv = dict(zip(map(str, svm.classes_), map(int, svm.n_support_)))
    dual = np.abs(svm.dual_coef_).max(axis=0)  # per SV, largest |alpha * y| over its 8 duels
    at_bound = float((dual >= C - 1e-6).mean())
    stored = int(pca.components_.size + pca.mean_.size + sc.mean_.size + sc.scale_.size
                 + svm.support_vectors_.size + svm.dual_coef_.size + svm.intercept_.size)

    rng = np.random.default_rng(SEED)
    # PCA pieces: mean, components (for live reconstruction in the browser), variance
    comp_lim = float(np.abs(pca.components_[:24]).max())
    pca_out = {"mean": f32(pca.mean_), "comps": f32(pca.components_), "evr": pca.explained_variance_ratio_.tolist(),
               "sd": np.sqrt(pca.explained_variance_).tolist(), "comp_lim": comp_lim}

    # distances in the scaled 100-D space: same-class vs other-class pairs (non-junk validation images)
    vc = va[~JUNK[va]]; Svc = sc.transform(pca.transform(flat[vc]))
    a, b = rng.integers(0, len(vc), 6000), rng.integers(0, len(vc), 6000)
    keep = a != b; a, b = a[keep], b[keep]
    dist = np.linalg.norm(Svc[a] - Svc[b], axis=1); same = y[vc][a] == y[vc][b]
    # distance from each validation image to its nearest support vector
    SV = svm.support_vectors_
    sub = rng.choice(len(vc), 1500, replace=False)
    d2 = ((Svc[sub, None, :] - SV[None, :, :]) ** 2).sum(-1)
    near_sv = np.sqrt(d2.min(1))
    bins = np.linspace(0, 40, 41)
    dist_out = {"bins": bins.tolist(),
                "same": np.histogram(dist[same], bins)[0].tolist(), "diff": np.histogram(dist[~same], bins)[0].tolist(),
                "near_sv": np.histogram(near_sv, bins)[0].tolist(),
                "median_same": float(np.median(dist[same])), "median_diff": float(np.median(dist[~same])),
                "median_near_sv": float(np.median(near_sv))}

    # support vectors vs ignored training images, per class
    sv_set = np.zeros(len(trc), bool); sv_set[sv_idx] = True
    dual_tr = np.zeros(len(trc)); dual_tr[sv_idx] = dual          # support_ is grouped by class, not sorted
    gallery = {}
    for c in CLASSES:
        cls = np.flatnonzero(y[trc] == c)
        svs = np.intersect1d(cls, sv_idx)
        order = svs[np.argsort(-dual_tr[svs])][:8]          # most influential
        easy = rng.choice(cls[~sv_set[cls]], min(8, (~sv_set[cls]).sum()), replace=False) if (~sv_set[cls]).any() else []
        gallery[c] = {"sv": [png(X[trc[i]]) for i in order], "easy": [png(X[trc[i]]) for i in easy],
                      "share": float(sv_set[cls].mean())}

    # one traced prediction per class: a non-junk validation image, plus its duels and most similar SVs
    svm.decision_function_shape = "ovo"
    pairs = [(i, j) for i in range(9) for j in range(i + 1, 9)]
    examples = []
    for c in CLASSES:
        pool = va[(y[va] == c) & ~JUNK[va]]
        i = int(rng.choice(pool))
        s = sc.transform(pca.transform(flat[i][None]))
        dec = svm.decision_function(s)[0]
        votes = np.zeros(9, int)
        for (p, q), v in zip(pairs, dec):
            votes[p if v > 0 else q] += 1
        p_lab = str(svm.predict(s)[0])
        assert CLASSES[int(np.argmax(votes))] == p_lab or votes.max() == np.sort(votes)[-2], "vote decoding mismatch"
        sim = np.exp(-gamma * ((SV - s) ** 2).sum(1))
        top = np.argsort(-sim)[:8]
        examples.append({"index": i, "label": c, "pred": p_lab, "img": png(X[i]),
                         "z": pca.transform(flat[i][None])[0].tolist(), "zs": s[0].tolist(),
                         "duels": [[CLASSES[p], CLASSES[q], float(v)] for (p, q), v in zip(pairs, dec)],
                         "votes": dict(zip(CLASSES, votes.tolist())),
                         "near": [{"img": png(X[trc[sv_idx[t]]]), "label": str(y[trc[sv_idx[t]]]), "sim": float(sim[t])} for t in top],
                         "sim_mean": float(sim.mean()), "sim_gt01": int((sim > 0.1).sum())})
        print(c, "->", p_lab, examples[-1]["votes"])

    # 2-D toy: an RBF-SVM on the first two scaled PCA coordinates, two classes, several settings
    pair = ("a", "e")
    m = np.isin(y[trc], pair)
    P2, l2 = Str[m][:, :2], (y[trc][m] == pair[1]).astype(int)
    pick = rng.choice(len(P2), 700, replace=False); P2, l2 = P2[pick], l2[pick]
    lo, hi = np.quantile(P2, 0.01, 0) - 0.4, np.quantile(P2, 0.99, 0) + 0.4
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 150), np.linspace(hi[1], lo[1], 100))
    G = np.c_[gx.ravel(), gy.ravel()]
    toy = {"pair": pair, "lo": lo.tolist(), "hi": hi.tolist(), "pts": P2.round(3).tolist(), "lab": l2.tolist(), "maps": {}}
    for gm in (0.05, 0.5, 5.0):
        for cc in (0.1, 10.0, 1000.0):
            t = SVC(C=cc, gamma=gm).fit(P2, l2)
            dg = t.decision_function(G).reshape(gx.shape)
            sv = np.zeros(len(P2), bool); sv[t.support_] = True
            toy["maps"][f"{gm:g}|{cc:g}"] = {"dec": base64.b64encode((np.clip(dg, -2.5, 2.5) * 50).round().astype(np.int8).tobytes()).decode(), "sv": sv.astype(int).tolist(),
                                          "acc": float(t.score(P2, l2)), "n_sv": int(sv.sum())}
    toy["shape"] = list(gx.shape)

    train_acc = float(svm.score(Str, y[trc]))
    print("training accuracy", train_acc)
    out = {"train_acc": train_acc, "acc_all": float(acc_all), "acc_clean": float(acc_clean), "ms": ms, "fit_s": fit_s,
           "n_train": int(len(trc)), "n_sv": n_sv, "n_sv_total": int(len(sv_idx)), "at_bound": at_bound,
           "gamma": gamma, "C": C, "stored": stored, "pca": pca_out, "dist": dist_out, "gallery": gallery,
           "examples": examples, "toy": toy}
    (HERE.parent / "cache" / "results.json").write_text(json.dumps(out))
    print(f"gamma {gamma:.4f} | SVs {len(sv_idx)} of {len(trc)} | at bound {at_bound:.2f} | stored {stored:,}")
    print("medians: same", dist_out["median_same"], "diff", dist_out["median_diff"], "near SV", dist_out["median_near_sv"])

if __name__ == "__main__":
    main()
