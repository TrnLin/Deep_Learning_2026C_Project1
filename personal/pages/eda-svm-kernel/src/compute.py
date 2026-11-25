"""Data for the RBF-kernel explainer (step 3 of the PCA-100 + RBF-SVM baseline, SEED 19).

Refits the notebook pipeline (PCA(100) -> StandardScaler -> SVC(C=10, gamma="scale")) on the non-junk
training rows, then exports (1) a 2-D toy SVM with its real support vectors and weights for several
gammas, (2) for 9 validation images, their distances to every support vector, grouped by class.
"""
import base64, io, json, os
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
EXPLAINER = HERE.parents[1] / "eda-svm-explained" / "cache" / "results.json"
SEED, CLASSES = 19, list("abcdefghk")

def png(a, scale=3):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), "L").resize((32 * scale, 32 * scale), Image.NEAREST)
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def main():
    with np.load(ROOT / "student_dataset.npz") as d:
        X, y = d["images"], d["labels"]
    JUNK = np.load(STATE)["JUNK"]
    N = len(y); flat = X.reshape(N, -1)
    tr, va = train_test_split(np.arange(N), test_size=0.2, stratify=y, random_state=SEED)
    trc = tr[~JUNK[tr]]
    pca = PCA(100, random_state=SEED).fit(flat[trc])
    sc = StandardScaler().fit(pca.transform(flat[trc])); Str = sc.transform(pca.transform(flat[trc]))
    svm = SVC(C=10).fit(Str, y[trc])
    SV, sv_lab, gamma = svm.support_vectors_, y[trc][svm.support_], float(svm._gamma)
    print("SVs", len(SV), "gamma", gamma)

    # (1) toy 2-D SVM, real support vectors and weights
    rng = np.random.default_rng(SEED)
    pair = ("a", "e"); m = np.isin(y[trc], pair)
    P2, l2 = Str[m][:, :2], (y[trc][m] == pair[1]).astype(int)
    pick = rng.choice(len(P2), 400, replace=False); P2, l2 = P2[pick], l2[pick]
    lo, hi = (np.quantile(P2, 0.01, 0) - 0.5).tolist(), (np.quantile(P2, 0.99, 0) + 0.5).tolist()
    toy = {"pair": pair, "pts": P2.round(3).tolist(), "lab": l2.tolist(), "lo": lo, "hi": hi, "fits": {}}
    for g in (0.1, 1.0, 10.0):
        t = SVC(C=10, gamma=g).fit(P2, l2)
        toy["fits"][f"{g:g}"] = {"sv": t.support_.tolist(), "alpha": t.dual_coef_[0].round(4).tolist(),
                                 "b": float(t.intercept_[0]), "acc": float(t.score(P2, l2))}
        print("toy gamma", g, "SVs", len(t.support_), "acc", round(t.score(P2, l2), 3))

    # (2) real images: distance to every support vector, histogram per class
    ex_idx = [e["index"] for e in json.loads(EXPLAINER.read_text())["examples"]] if EXPLAINER.exists() else \
             [int(rng.choice(va[(y[va] == c) & ~JUNK[va]])) for c in CLASSES]
    bins = np.arange(0, 30.01, 0.25)
    imgs = []
    for i in ex_idx:
        s = sc.transform(pca.transform(flat[i][None]))[0]
        d = np.sqrt(((SV - s) ** 2).sum(1))
        hist = {c: np.histogram(d[sv_lab == c], bins)[0].tolist() for c in CLASSES}
        samp = rng.choice(len(d), 1500, replace=False)
        sim = np.exp(-gamma * d ** 2)
        raw = {c: float(sim[sv_lab == c].mean()) for c in CLASSES}
        imgs.append({"index": int(i), "label": str(y[i]), "pred": str(svm.predict(s[None])[0]), "img": png(X[i]),
                     "hist": hist, "dmin": float(d.min()), "dmed": float(np.median(d)), "dmax": float(d.max()),
                     "samp_d": d[samp].round(3).tolist(), "samp_c": [CLASSES.index(c) for c in sv_lab[samp]],
                     "raw_mean": raw})
        top = max(raw, key=raw.get)
        print(y[i], "pred", imgs[-1]["pred"], "| d min/med/max", round(d.min(), 1), round(np.median(d), 1), round(d.max(), 1),
              "| highest unweighted mean similarity:", top)
    out = {"gamma": gamma, "n_sv": int(len(SV)), "n_sv_class": {c: int((sv_lab == c).sum()) for c in CLASSES},
           "bins": bins.tolist(), "images": imgs, "toy": toy}
    (HERE.parent / "cache" / "results.json").write_text(json.dumps(out))

if __name__ == "__main__":
    main()
