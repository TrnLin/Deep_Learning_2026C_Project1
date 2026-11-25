"""Data for the Section 9 explainer page (EDA notebook, SEED 19).

Results tables are copied from the executed notebook's Section 9 outputs and checked against it.
Illustrations (example image, feature views, PCA reconstructions, logistic weight maps, k-NN
neighbours) are recomputed here on the same split and training rows as the notebook.
"""
import base64, io, json, os, re, time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NB = Path(os.environ.get("EDA_NB", ROOT.parent / "Deep_Learning_2026C_Project1-eda/notebooks/01_eda.ipynb"))
STATE = Path(os.environ.get("S7_NB_DIR", "/tmp/claude-2524/-localhome-local-lintran-Coding-Deep-Learning-2026C-Project1/"
                            "264da0bd-f2db-4cc0-84c1-ce4b0e98338c/scratchpad/nb")) / "state.npz"
SEED, CLASSES = 19, list("abcdefghk")

# ---- results from notebook Section 9 (run of 2026-11-16) ----
LADDER = [  # name, all val, non-junk val, fit s, ms/img, stored values (None = not counted)
    ("majority class", 0.116, 0.117, 0.0, 0.001, None),
    ("intensity stats + logistic", 0.450, 0.486, 1.2, 0.000, 317),
    ("hand features + logistic", 0.683, 0.746, 3.2, 0.000, 669),
    ("hand features + gradient boosting", 0.728, 0.795, 7.5, 0.018, None),
    ("PCA-50 + logistic", 0.612, 0.667, 3.4, 0.009, 52783),
    ("half-plane pixels + logistic", 0.719, 0.783, 37.1, 0.018, 5663),
    ("PCA-50 + 15-NN", 0.709, 0.773, 3.8, 0.036, 1126024),
    ("PCA-100 + RBF-SVM", 0.792, 0.867, 23.8, 1.544, 1934584),
]
CLEANING = [  # name, trained on all (all val), trained on non-junk (all val), change all, change non-junk
    ("hand features + logistic", 0.672, 0.683, 0.011, 0.012),
    ("PCA-50 + logistic", 0.592, 0.612, 0.020, 0.025),
    ("PCA-50 + 15-NN", 0.699, 0.709, 0.010, 0.009),
    ("PCA-100 + RBF-SVM", 0.778, 0.792, 0.014, 0.017),
]
SWEEP = [(25, 0.708, 0.774, 0.70, 499039), (50, 0.764, 0.835, 0.77, 934134),
         (100, 0.792, 0.867, 1.74, 1934584), (200, 0.782, 0.855, 3.89, 4124772)]
RECALL = dict(zip(CLASSES, [0.95, 0.87, 0.86, 0.92, 0.87, 0.74, 0.90, 0.88, 0.82]))
CONFUSIONS = [("f–k", 0.19), ("c–e", 0.08), ("b–c", 0.07), ("b–g", 0.05), ("d–g", 0.05), ("c–h", 0.04)]
SPLIT = {"train": 24000, "train_clean": 21476, "val": 6000, "val_clean": 5398, "val_junk_share": 0.100, "ceiling": 0.911}

def check_against_notebook():
    import nbformat
    nb = nbformat.read(NB, 4)
    text = ""
    for c in nb.cells:
        if c.cell_type == "code":
            for o in c.outputs:
                text += o.get("text", "") + "".join(o.get("data", {}).get("text/html", ""))
    text = re.sub(r"<[^>]+>", " ", text)
    want = [f"{v * 100:.1f}%" for _, a, b, *_ in LADDER for v in (a, b)]
    want += [f"{v:,}" for *_, v in LADDER if v] + ["91.1%", "21,476", "f–k 19%"]
    want += [f"{v * 100:.1f}%" for _, a, b, *_ in SWEEP for v in (a, b)]
    missing = [w for w in want if w not in text]
    if missing:
        raise SystemExit(f"numbers not found in the notebook outputs: {missing}")
    print(f"checked {len(want)} numbers against {NB.name}: all present")

def png(a, scale=4, cmap=None, vmin=None, vmax=None):
    a = np.asarray(a, float)
    vmin = a.min() if vmin is None else vmin
    vmax = a.max() if vmax is None else vmax
    t = np.clip((a - vmin) / (vmax - vmin + 1e-12), 0, 1)
    if cmap == "div":  # orange (neg) - white - blue (pos)
        neg, pos, mid = np.array([235, 104, 52]), np.array([42, 120, 214]), np.array([250, 250, 248])
        s = t[..., None] * 2 - 1
        rgb = np.where(s < 0, mid + (-s) * (neg - mid), mid + s * (pos - mid))
        im = Image.fromarray(rgb.astype(np.uint8), "RGB")
    elif cmap == "mask":
        im = Image.fromarray(a.astype(np.uint8), "RGB")
    else:
        im = Image.fromarray((t * 255).astype(np.uint8), "L")
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def main():
    check_against_notebook()
    with np.load(ROOT / "student_dataset.npz") as d:
        X, y = d["images"], d["labels"]
    JUNK = np.load(STATE)["JUNK"]
    N = len(y); flat = X.reshape(N, -1)
    tr, va = train_test_split(np.arange(N), test_size=0.2, stratify=y, random_state=SEED)
    tr_clean = tr[~JUNK[tr]]

    rng = np.random.default_rng(SEED)
    # example: a non-junk validation image of class f that 15-NN classifies correctly (first in SEED order)
    p50 = PCA(50, random_state=SEED).fit(flat[tr_clean])
    nn = NearestNeighbors(n_neighbors=15).fit(p50.transform(flat[tr_clean]))
    pool = rng.permutation(va[(y[va] == "f") & ~JUNK[va]])
    for ex in pool:
        _, idx = nn.kneighbors(p50.transform(flat[ex][None]))
        labs = y[tr_clean[idx[0]]]
        if (labs == "f").sum() == max((labs == c).sum() for c in CLASSES):
            break
    ex = int(ex)
    img = X[ex]; v = flat[ex]

    rr, cc = np.mgrid[0:32, 0:32]
    radius = np.rint(np.hypot(rr - 16, cc - 16)).astype(int).ravel()
    inner = ((rr > 0) & (cc > 0)).ravel()
    radial = [float(v[(radius == r) & inner].mean()) for r in range(17)]
    DX, DY = (cc - 16).ravel(), -(rr - 16).ravel()
    ring = inner & (radius >= 2) & (radius <= 14)
    abin = np.minimum((np.degrees(np.arctan2(DY, DX)) % 180 // 10).astype(int), 17)
    angular = [float(v[ring & (abin == b)].mean()) for b in range(18)]
    hist = (np.histogram(v, 20, (0, 1))[0] / 1024).tolist()

    NEG = (-np.arange(32)) % 32
    pid = np.arange(1024).reshape(32, 32)
    HALF = (pid <= pid[NEG][:, NEG])
    g = (img * 255)
    mask_rgb = np.stack([g, g, g], -1)
    mask_rgb[~HALF] = mask_rgb[~HALF] * 0.25 + np.array([235, 104, 52]) * 0.55

    # PCA reconstructions (fitted on the non-junk training rows, like the notebook)
    pca = PCA(200, random_state=SEED).fit(flat[tr_clean])
    z = pca.transform(v[None])
    recon = {}
    for k in (25, 50, 100, 200):
        zk = z.copy(); zk[:, k:] = 0
        r = pca.inverse_transform(zk)[0].reshape(32, 32)
        recon[k] = {"img": png(r, vmin=0, vmax=1), "rms": float(np.sqrt(((r - img) ** 2).mean()))}
    evr = np.cumsum(pca.explained_variance_ratio_)
    var_kept = {k: float(evr[k - 1]) for k in (25, 50, 100, 200)}

    # 15-NN in PCA-50: the example's nearest training neighbours
    dist, idx = nn.kneighbors(p50.transform(v[None]))
    nbrs = [{"img": png(X[tr_clean[i]], vmin=0, vmax=1, scale=3), "label": str(y[tr_clean[i]])} for i in idx[0]]

    # logistic regression on half-plane pixels: one weight map per class
    t0 = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    lr.fit(flat[tr_clean][:, HALF.ravel()], y[tr_clean])
    print(f"logistic fit {time.time() - t0:.0f}s")
    coef = lr[-1].coef_
    lim = float(np.quantile(np.abs(coef), 0.97))
    wmaps = {}
    for ci, c in enumerate(lr[-1].classes_):
        w = np.zeros(1024); w[HALF.ravel()] = coef[ci]
        W = w.reshape(32, 32)
        W = np.where(HALF, W, W[NEG][:, NEG])          # fill the mirrored half for display
        wmaps[str(c)] = png(W, cmap="div", vmin=-lim, vmax=lim)
    probs = lr.predict_proba(flat[ex][HALF.ravel()][None])[0]

    typical = {}
    for c in CLASSES:
        p = va[(y[va] == c) & ~JUNK[va]]
        typical[c] = png(X[int(rng.choice(p))], vmin=0, vmax=1, scale=3)

    out = {
        "ladder": [dict(zip(["name", "all", "clean", "fit", "ms", "stored"], r)) for r in LADDER],
        "cleaning": [dict(zip(["name", "all_train_all", "clean_train_all", "d_all", "d_clean"], r)) for r in CLEANING],
        "sweep": [dict(zip(["k", "all", "clean", "ms", "stored"], r)) for r in SWEEP],
        "recall": RECALL, "confusions": CONFUSIONS, "split": SPLIT,
        "example": {"index": ex, "label": str(y[ex]), "img": png(img, vmin=0, vmax=1),
                    "half": png(mask_rgb, cmap="mask"), "radial": radial, "angular": angular, "hist": hist,
                    "mean": float(v.mean()), "std": float(v.std())},
        "recon": {str(k): v_ for k, v_ in recon.items()}, "var_kept": var_kept,
        "nbrs": nbrs, "nbr_votes": {c: sum(n["label"] == c for n in nbrs) for c in CLASSES},
        "wmaps": wmaps, "probs": dict(zip(map(str, lr[-1].classes_), map(float, probs))),
        "typical": typical,
    }
    (HERE.parent / "cache" / "results.json").write_text(json.dumps(out))
    print("example #", ex, "| votes", out["nbr_votes"], "| logistic P(f) =", round(out["probs"]["f"], 2))

if __name__ == "__main__":
    main()
