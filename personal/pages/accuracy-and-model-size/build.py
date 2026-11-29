"""Build results/accuracy-and-model-size.html from template.html.

Run from the project root (CPU only, trains nothing):
    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python3 personal/pages/accuracy-and-model-size/build.py

Reads (read-only): the validation split and cached phase-retrieval sources, the stored validation predictions of
the three incumbent spectrum CNNs (runs/<member>/val_pred.npy, val_proba.npy) and of the width-16 source CNNs
(runs/source_cnn_w16/val-pred-<seed>.npy), their training histories, the seed-19 width-16 source model, and
results/multiview-sources-validation.json + accuracy-size-paired.json. The headline numbers and the comparison
table are the figures of the reviewed report (Gemini 4 Neon check, 2026-11-28) and are kept as constants here.
"""

import base64
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402

SEEDS = (19, 20, 21)
INCUMBENT = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
             21: "20261120-172956_cnn_base_3b2c2f83"}

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
truth = encode_labels(letters)[split.val]
clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD
spectra = X[split.val]
sources = np.load(glob.glob("cache/sources_val_ce1ae4ceb3b1_*.npz")[0])["sources"]
assert len(truth) == len(sources) == 4500 and clean.sum() == 4031

inc_pred = {s: np.load(f"runs/{INCUMBENT[s]}/val_pred.npy").astype(int) for s in SEEDS}
src_pred = {s: np.load(f"runs/source_cnn_w16/val-pred-{s}.npy").astype(int) for s in SEEDS}
for p in (*inc_pred.values(), *src_pred.values()):
    assert p.shape == (4500,)


# ---- per-letter recall on non-junk images, mean over the three seeds (ordinary single reconstruction) --------
def recall(pred):
    return [float((pred[clean & (truth == k)] == k).mean()) for k in range(len(CLASSES))]


per_class = {
    "letters": list(CLASSES),
    "n": [int((clean & (truth == k)).sum()) for k in range(len(CLASSES))],
    "incumbent": np.mean([recall(inc_pred[s]) for s in SEEDS], axis=0).round(5).tolist(),
    "source": np.mean([recall(src_pred[s]) for s in SEEDS], axis=0).round(5).tolist(),
}

# ---- confusion: where the incumbent's f/k errors go, and how many the source model keeps --------------------
fk = {}
for a, b in (("f", "k"), ("k", "f")):
    ia, ib = CLASSES.index(a), CLASSES.index(b)
    m = clean & (truth == ia)
    fk[f"{a}->{b}"] = {"incumbent": float(np.mean([(inc_pred[s][m] == ib).sum() for s in SEEDS])),
                       "source": float(np.mean([(src_pred[s][m] == ib).sum() for s in SEEDS]))}

# ---- training curves (validation accuracy logged each epoch; final weights kept, nothing selected on it) -----
def curve(path):
    h = json.loads(Path(path).read_text())
    return (h.get("history") or h)["val_accuracy"]


curves = {
    "incumbent": np.mean([curve(f"runs/{INCUMBENT[s]}/history.json") for s in SEEDS], axis=0).round(5).tolist(),
    "source": np.mean([curve(f"runs/source_cnn_w16/seed-{s}-history.json") for s in SEEDS], axis=0).round(5).tolist(),
}
assert len(curves["incumbent"]) == len(curves["source"]) == 100

# ---- worked examples: the seed-19 width-16 source model on single reconstructions ----------------------------
import keras  # noqa: E402

model = keras.models.load_model("runs/source_cnn_w16/seed-19.keras", compile=False)
trunk, dense = model.get_layer("shared_trunk"), model.layers[-1]
standardise = model.get_layer("standardise")
inc_proba = np.load(f"runs/{INCUMBENT[19]}/val_proba.npy")


def turn(img):
    return img[(-np.arange(32)) % 32][:, (-np.arange(32)) % 32]


ok_src, ok_inc = src_pred[19] == truth, inc_pred[19] == truth
rng = np.random.default_rng(19)
picks = {"fixed": [], "both": [], "lost": []}
for group, mask in (("fixed", ok_src & ~ok_inc), ("both", ok_src & ok_inc), ("lost", ~ok_src & ok_inc)):
    for k in range(len(CLASSES)):
        idx = np.flatnonzero(mask & clean & (truth == k))
        if len(idx):
            picks[group].append(int(rng.choice(idx)))
picks["fixed"] = picks["fixed"][:9]
picks["both"] = picks["both"][:6]
picks["lost"] = picks["lost"][:4]


def b64(img):
    img = np.asarray(img, np.float32)
    img = (img - img.min()) / max(float(img.max() - img.min()), 1e-9)
    return base64.b64encode((img * 255).round().astype(np.uint8).tobytes()).decode()


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


samples = []
for group, idxs in picks.items():
    if not idxs:
        continue
    src = sources[idxs]
    x = np.asarray(standardise(src))
    xt = np.stack([turn(i) for i in x])
    fa, fb = np.asarray(trunk(x)), np.asarray(trunk(xt))
    w, bias = [np.asarray(v) for v in dense.weights]
    pa, pb = softmax(fa @ w + bias), softmax(fb @ w + bias)
    pm = softmax(0.5 * (fa + fb) @ w + bias)
    full = np.asarray(model(src, training=False))
    assert np.allclose(pm, full, atol=1e-5)
    for j, i in enumerate(idxs):
        assert int(pm[j].argmax()) == src_pred[19][i], (i, pm[j].argmax(), src_pred[19][i])
        samples.append({"group": group, "index": i, "label": CLASSES[truth[i]],
                        "spectrum": b64(spectra[i]), "source": b64(src[j]),
                        "pa": pa[j].round(4).tolist(), "pb": pb[j].round(4).tolist(), "pm": pm[j].round(4).tolist(),
                        "inc": inc_proba[i].round(4).tolist()})

# ---- train-validation gap on comparable (filter-retained) images -------------------------------------------
# Source models: from the generalization audit (one ordinary reconstruction, inference mode). The submitted
# spectrum CNN is scored here the same way: same filter threshold on both splits, inference mode, raw spectra.
from p1.predict import predict_proba  # noqa: E402

junk_all = junk_scores_for_split(X, letters, split)
train_clean = junk_all["train"] <= JUNK_THRESHOLD
train_truth = encode_labels(letters)[split.train]
assert train_clean.sum() == 18785
audit = json.loads(Path("results/source-generalization-audit.json").read_text())
gap = {}
for width, key in (("16", "w16"), ("32", "w32")):
    gap[key] = [{"seed": r["seed"], "train": r["train_clean_correct"] / 18785, "val": r["val_clean_correct"] / 4031,
                 "gap": r["clean_gap_pp"]} for r in audit["families"][width]]
gap["inc"] = []
for s in SEEDS:
    m = keras.models.load_model(f"runs/{INCUMBENT[s]}/model.keras", compile=False)
    tr = float((predict_proba(m, X[split.train][train_clean]).argmax(1) == train_truth[train_clean]).mean())
    va = float((predict_proba(m, spectra[clean]).argmax(1) == truth[clean]).mean())
    gap["inc"].append({"seed": s, "train": tr, "val": va, "gap": 100 * (tr - va)})
for k, rows in gap.items():
    print(k, [round(r["gap"], 2) for r in rows], "mean", round(float(np.mean([r["gap"] for r in rows])), 2))

# ---- layer tables read from the trained files (what each predictor actually computes) ----------------------
ARCH_FILES = {
    "w16_3v": "exports/source_w16_min.keras", "w16": "runs/source_cnn_w16/seed-19.keras",
    "pair_3v": "exports/source_w16_pair_min.keras", "lowrank": "exports/source_cnn_lowrank_r32_seed19.keras",
    "compact": "exports/s4043097_project1_model_compact.keras", "w32_3v": "exports/source_w32_min.keras",
    "inc": "exports/s4043097_project1_model.keras", "w32": "runs/source_cnn/seed-19.keras",
    "dualac": "runs/20261128-064346_cnn_dual_ac_17e85873/model.keras",
}


def n_weights(ws):
    return int(sum(int(np.prod(w.shape)) for w in ws))


def describe(layer):
    c, kind = layer.get_config(), type(layer).__name__
    if kind in ("Conv2D", "SeparableConv2D"):
        k = c["kernel_size"]
        note = f"{k[0]}×{k[1]}, {c['filters']} filters"
        if layer.name.endswith("_bn_relu"):
            note += ", BatchNorm folded in, ReLU"
        elif c.get("activation") not in (None, "linear"):
            note += f", {c['activation']}"
        return note + ("" if c.get("use_bias") else ", no bias")
    if kind == "Dense":
        if not layer.trainable:
            return "frozen 32×32 matrix (not trained)"
        return f"{c['units']} units" + (f", {c['activation']}" if c.get("activation") not in (None, "linear") else "")
    if kind == "BatchNormalization":
        return "γ, β learned; mean, variance stored"
    if kind == "MaxPooling2D":
        return f"{c['pool_size'][0]}×{c['pool_size'][1]} max"
    if kind == "Dropout":
        return f"rate {c['rate']} (training only)"
    if kind == "LayerNormalization":
        return "per-image zero mean, unit variance"
    if kind == "Average":
        return "mean of its inputs"
    if kind == "Rescaling":
        return f"× {c['scale']:g}" + (f" + {c['offset']:g}" if c.get("offset") else "")
    if kind == "Activation":
        return c.get("activation", "")
    return ""


def layer_rows(model, depth=0):
    rows = []
    for layer in model.layers:
        kind = type(layer).__name__
        try:
            shape = tuple(layer.output.shape)[1:]
        except Exception:
            shape = ()
        rows.append([depth, layer.name, kind, "×".join(str(s) for s in shape), n_weights(layer.weights),
                     n_weights(layer.trainable_weights), describe(layer)])
        if isinstance(layer, keras.Model) and depth == 0:
            rows += layer_rows(layer, 1)
    return rows


arch = {}
for key, path in ARCH_FILES.items():
    m = keras.models.load_model(path, compile=False)
    arch[key] = {"file": path, "total": int(m.count_params()), "trainable": n_weights(m.trainable_weights),
                 "rows": layer_rows(m)}
    print(f"{key:8s} {arch[key]['total']:7d} {arch[key]['trainable']:7d} {len(arch[key]['rows'])} layers")

DATA = {"per_class": per_class, "fk": fk, "curves": curves, "samples": samples, "gap": gap, "arch": arch,
        "multiview": json.loads(Path("results/multiview-sources-validation.json").read_text())["per_family"]["w16"]["summary_over_seeds"],
        "paired": {k: {kk: v[kk] for kk in ("correct", "base_correct", "fixed", "lost", "difference_pp")}
                   for k, v in json.loads(Path("results/accuracy-size-paired.json").read_text())["comparisons"].items()}}

html = (HERE / "template.html").read_text().replace("/*__DATA__*/null", json.dumps(DATA, separators=(",", ":")))
out = ROOT / "results/accuracy-and-model-size.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB), {len(samples)} examples")
print(json.dumps({"per_class": per_class, "fk": fk, "curve_end": [curves["incumbent"][-1], curves["source"][-1]],
                  "groups": {g: len(v) for g, v in picks.items()}, "paired_multi16": DATA["paired"].get("multi16")}, indent=1))
