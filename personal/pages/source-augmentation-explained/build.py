"""Build source_augmentation_explained.html: what source-domain augmentation is, what the run did and why.

Run from this folder with the main checkout's venv:
    ../../../.venv/bin/python3 build.py && node src/test_aug.js
Reads src_data/ (model.keras + history.json of the three seed-19 width-32 runs: none, rotation, source; the
recovered validation digits; copies of results/phase-retrieval-controls.json, shift-robustness-validation.json
and source-augmentation-cv.jsonl), the dataset and results/runs.jsonl of the main checkout, and inlines
src/style.css, src/engine.js, src/aug.js and src/app_*.js into src/template.html.
Writes source_augmentation_explained.html, src_data/page_data.json (the embedded data) and
src_data/test_ref.json (TensorFlow reference values for node src/test_aug.js).
"""
import base64
import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from p1 import augment as aug  # noqa: E402
from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, PHASE_PARAMS, spectrum  # noqa: E402

RUNS = {"none": "20261118-102329_cnn_base_1a1719fc", "rotation": "20261119-075715_cnn_base_24742d0d",
        "source": "20261120-172448_cnn_base_7abc102c"}
FULL = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
DIGITS = dict(zip(CLASSES, "023456789"))
PER_CLASS = 4


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def engine_weights(model):
    """Weights re-laid out for the JS engine: conv [Cout, Cin, 3, 3], BN gamma/beta/mean/var, dense [9, C*H*W]."""
    blob, layers_meta, convs = [], [], []
    for layer in model.layers:
        kind = layer.__class__.__name__
        w = layer.get_weights()
        layers_meta.append({"name": layer.name, "kind": kind, "out": [int(d) for d in layer.output.shape[1:]],
                            "trainable": int(sum(int(np.prod(v.shape)) for v in layer.trainable_weights)),
                            "frozen": int(sum(int(np.prod(v.shape)) for v in layer.non_trainable_weights))})
        if kind == "Conv2D":
            assert layer.kernel_size == (3, 3) and layer.padding == "same" and not layer.use_bias
            convs.append({"cin": int(w[0].shape[2]), "cout": int(w[0].shape[3])})
            blob.append(np.transpose(w[0], (3, 2, 0, 1)))
        elif kind == "BatchNormalization":
            assert abs(layer.epsilon - 1e-3) < 1e-9 and len(w) == 4
            blob.extend(w)
        elif kind == "Dense":
            c = convs[-1]["cout"]
            blob.append(np.transpose(w[0].reshape(4, 4, c, 9), (3, 2, 0, 1)).reshape(9, -1))
            blob.append(w[1])
        elif kind == "Dropout":
            layers_meta[-1]["rate"] = float(layer.rate)
    weights = np.concatenate([np.asarray(a, np.float32).ravel() for a in blob])
    assert len(weights) == model.count_params()
    return weights, layers_meta, convs


def main():
    models = {k: keras.models.load_model(HERE / f"src_data/{k}/model.keras", compile=False) for k in RUNS}
    X, letters = load_data(ROOT / "student_dataset.npz")
    y = encode_labels(letters)
    split = make_split(letters)
    junk = np.load(ROOT / f"cache/junk_{split.fingerprint()}_s19_50_30_0.97_5.npz")["val"] > JUNK_THRESHOLD
    Xv, yv = X[split.val], y[split.val]
    with np.load(HERE / "src_data/sources_val.npz") as cached:
        sources, src_error, log_range = cached["sources"], cached["error"], cached["log_range"]
    rows = [json.loads(line) for line in open(ROOT / "results/runs.jsonl")]
    by_id = {r["run_id"]: r for r in rows}
    run = by_id[RUNS["source"]]
    assert run["split"] == split.fingerprint() and run["augment"] == FULL

    pred, errors = {}, {}
    for k, model in models.items():
        pred[k] = model.predict(Xv, batch_size=1024, verbose=0).argmax(1)
        assert abs((pred[k] == yv).mean() - by_id[RUNS[k]]["val"]["acc_all"]) < 2e-3, k
        errors[k] = int((pred[k][~junk] != yv[~junk]).sum())

    weights, layers_meta, convs = {}, None, None
    for k in ("none", "source"):
        weights[k], layers_meta, convs = engine_weights(models[k])

    # ---- sample digits: validation images the models never trained on, PER_CLASS per class, drawn at random ----
    rng = np.random.default_rng(19)
    trusted = src_error <= MAX_ROUND_TRIP
    chosen = np.array([i for k in range(len(CLASSES))
                       for i in rng.choice(np.flatnonzero((yv == k) & ~junk & trusted), PER_CLASS, replace=False)])
    img8 = np.round(Xv[chosen] * 255).astype(np.uint8)
    given = img8.astype(np.float32) / 255
    probs = {k: models[k].predict(given, verbose=0) for k in ("none", "source")}
    src = sources[chosen].astype(np.float32)
    samples = [{"y": int(yv[i]), "M": round(float(log_range[i]), 3), "err": round(float(src_error[i]), 5),
                "pn": [round(float(v), 5) for v in probs["none"][n]],
                "ps": [round(float(v), 5) for v in probs["source"][n]]} for n, i in enumerate(chosen)]

    # ---- TensorFlow reference for the JS port of redraw(): same draws, with the elastic field exported ----
    n_ref = 4
    seeds = tf.random.experimental.stateless_split(tf.constant([19, 7], tf.int64), num=8)[:7]
    g = tf.constant(src[:n_ref])
    redrawn = aug.redraw(g, seeds, FULL).numpy()

    def uniform(i, limit):
        return (tf.random.stateless_uniform([n_ref], seeds[i], -1.0, 1.0) * limit).numpy()

    radius = int(math.ceil(3 * aug.ELASTIC_SIGMA))
    kernel = [math.exp(-0.5 * (i / aug.ELASTIC_SIGMA) ** 2) for i in range(-radius, radius + 1)]
    kernel = tf.constant([k / sum(kernel) for k in kernel], tf.float32)
    field = tf.random.stateless_normal([n_ref * 2, 32, 32, 1], seeds[4])
    field = tf.nn.conv2d(field, kernel[:, None, None, None], 1, "SAME")
    field = tf.nn.conv2d(field, kernel[None, :, None, None], 1, "SAME")
    field = tf.reshape(field, [n_ref, 2, 32, 32])
    field /= tf.sqrt(tf.reduce_mean(field ** 2, axis=(1, 2, 3), keepdims=True))
    amp = (tf.random.stateless_uniform([n_ref], seeds[5]) * FULL["src_elastic"]).numpy()
    ref = {
        "theta": uniform(0, math.radians(FULL["src_rotate"])).tolist(), "shear": uniform(1, FULL["src_shear"]).tolist(),
        "size": uniform(2, math.log1p(FULL["src_scale"])).tolist(), "aspect": uniform(3, math.log1p(FULL["src_aspect"])).tolist(),
        "amp": amp.tolist(), "field": [[round(float(v), 6) for v in f.ravel()] for f in field.numpy()],
        "redrawn": [[round(float(v), 6) for v in r.ravel()] for r in redrawn],
        "spectrum": [[round(float(v), 6) for v in s.ravel()] for s in spectrum(redrawn).numpy()],
        "spectrum_of_source": [[round(float(v), 6) for v in s.ravel()] for s in spectrum(src[:n_ref]).numpy()],
        "probs_source_model": models["source"].predict(spectrum(redrawn).numpy(), verbose=0).tolist(),
    }
    (HERE / "src_data/test_ref.json").write_text(json.dumps(ref))

    # ---- results ----
    def seeds_of(width, smoothing, augment, epochs=100):
        accs = {}
        for r in rows:
            if (r["model"] == "cnn_base" and {"width": 16, **r["model_args"]} == {"width": width}
                    and r.get("schedule") == "cosine" and r["epochs"] == epochs and not r.get("supcon_epochs")
                    and not r.get("distill_from") and (r.get("label_smoothing") or 0) == smoothing
                    and (r.get("augment") or None) == augment and r.get("val") and r["seed"] in (19, 20, 21)):
                accs[r["seed"]] = (r["val"]["acc_all"], r["val"]["acc_nonjunk"])
        a = np.array([accs[s] for s in sorted(accs)])
        return {"seeds": sorted(accs), "all": [round(100 * v, 2) for v in a[:, 0]],
                "nonjunk": [round(100 * v, 2) for v in a[:, 1]],
                "mean_all": round(100 * a[:, 0].mean(), 2), "mean_nonjunk": round(100 * a[:, 1].mean(), 2)}

    regimes = {"none": seeds_of(32, 0.05, None), "rotation": seeds_of(32, 0.05, {"rotate": 10}),
               "source": seeds_of(32, 0.05, FULL)}
    assert all(v["seeds"] == [19, 20, 21] for v in regimes.values())

    def pilot(label, augment, note=""):
        r = seeds_of(32, 0.05, augment)
        i = r["seeds"].index(19)
        return {"label": label, "note": note, "all": r["all"][i], "nonjunk": r["nonjunk"][i]}

    affine = {k: v for k, v in FULL.items() if k != "src_elastic"}
    pilots = [
        pilot("no augmentation", None),
        pilot("rotate the spectrum ±10°", {"rotate": 10}, "the earlier method"),
        pilot("turn the digit ±10°", {"src_rotate": 10}),
        pilot("turn, slant, size, stretch", affine),
        pilot("+ bend up to 1 px", FULL, "adopted"),
        pilot("+ stroke thickness ±0.05", {**FULL, "src_stroke": 0.05}),
        pilot("bend up to 2 px instead", {**FULL, "src_elastic": 2.0}),
        pilot("all ranges ×1.5, bend 2 px", {"src_rotate": 18, "src_shear": 0.3, "src_scale": 0.12, "src_aspect": 0.12,
                                             "src_elastic": 2.0}),
    ]

    cv_rows = [json.loads(line) for line in open(HERE / "src_data/source-augmentation-cv.jsonl")]
    cv = {}
    for name in ("none", "rotation", "source"):
        part = sorted((r for r in cv_rows if r["setting"] == name), key=lambda r: r["fold"])
        assert [r["fold"] for r in part] == [0, 1, 2]
        cv[name] = {
            "all": [round(100 * r["acc_all"], 2) for r in part], "nonjunk": [round(100 * r["acc_nonjunk"], 2) for r in part],
            "pooled": round(100 * sum(r["correct"] for r in part) / sum(r["n_val"] for r in part), 2),
            "pooled_nonjunk": round(100 * sum(r["correct_nonjunk"] for r in part) / sum(r["n_val_nonjunk"] for r in part), 2),
            "recall": {c: round(100 * float(np.mean([r["recall_nonjunk"][c] for r in part])), 2) for c in CLASSES},
        }

    shift = json.loads((HERE / "src_data/shift-robustness-validation.json").read_text())
    assert shift["base_transform"] == FULL and shift["regimes"]["source"]["19"] == RUNS["source"]
    robust = [{"name": c["name"], "family": c["family"], "level": c["level"], "rms": round(c["rms_change"], 4),
               **{k: round(100 * v["mean"], 2) for k, v in c["accuracy"].items()}} for c in shift["conditions"]]

    controls = json.loads((HERE / "src_data/phase-retrieval-controls.json").read_text())
    control_sets = {name: {"median": s["median"], "p90": s["p90"], "p99": s["p99"], "within": s["within_tolerance"],
                           "counts": s["histogram"]["counts"]} for name, s in controls["sets"].items()}
    edges = next(iter(controls["sets"].values()))["histogram"]["edges"]

    history = {}
    for k in RUNS:
        h = json.loads((HERE / f"src_data/{k}/history.json").read_text())
        history[k] = {m: [round(float(v), 5) for v in h[m]] for m in ("accuracy", "val_accuracy", "loss", "val_loss")}

    data = {
        "run_id": RUNS["source"], "runs": RUNS, "classes": list(CLASSES), "digits": DIGITS, "convs": convs,
        "layers": layers_meta, "models": {k: b64(w) for k, w in weights.items()},
        "images": b64(img8), "sources": b64(src), "samples": samples, "full": FULL,
        "phase": {**{k: v for k, v in PHASE_PARAMS.items() if k not in ("coarse", "refine")},
                  "coarse": list(PHASE_PARAMS["coarse"]), "tolerance": MAX_ROUND_TRIP,
                  "val": {"n": int(len(src_error)), "median": float(np.median(src_error)),
                          "p99": float(np.percentile(src_error, 99)), "trusted": float(trusted.mean())}},
        "run": {"n_train": run["n_train"], "n_removed": run["n_train_junk_removed"], "n_val": run["n_val"],
                "n_val_nonjunk": int((~junk).sum()), "batch_size": run["batch_size"], "epochs": run["epochs"],
                "label_smoothing": run["label_smoothing"], "train_seconds": round(run["train_seconds"], 1),
                "params_trainable": run["params_trainable"], "val": {k: run["val"][k] for k in ("acc_all", "acc_nonjunk")}},
        "seconds": {k: round(by_id[v]["train_seconds"], 1) for k, v in RUNS.items()},
        "errors": errors, "regimes": regimes, "pilots": pilots, "cv": cv, "robust": robust,
        "controls": {"sets": control_sets, "edges": edges, "n": controls["n"], "ink": controls["ink_pixels"],
                     "offsets": controls["log_range_offset"]},
        "history": history,
    }
    (HERE / "src_data/page_data.json").write_text(json.dumps(data))

    page = (HERE / "src/template.html").read_text()
    app = "\n".join(p.read_text() for p in sorted((HERE / "src").glob("app_*.js")))
    parts = {"/*__STYLE__*/": (HERE / "src/style.css").read_text(),
             "/*__ENGINE__*/": (HERE / "src/engine.js").read_text() + "\n" + (HERE / "src/aug.js").read_text(),
             "/*__APP__*/": "(() => {\n" + app + "\n})();"}
    for token, text in parts.items():
        assert token in page, token
        page = page.replace(token, text)
    page = page.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    out = HERE / "source_augmentation_explained.html"
    out.write_text(page)
    print(f"{out}  {out.stat().st_size / 1e6:.2f} MB, {len(samples)} samples")
    print("  errors on non-junk validation:", errors, "of", int((~junk).sum()))
    for k, v in regimes.items():
        print(f"  {k:9s} {v['all']} mean {v['mean_all']}  non-junk {v['mean_nonjunk']}   cv pooled {cv[k]['pooled']}")
    print("  pilots", [(p["label"], p["all"]) for p in pilots])
    print("  sample accuracy at rest: none", int(sum(np.argmax(s["pn"]) == s["y"] for s in samples)),
          "source", int(sum(np.argmax(s["ps"]) == s["y"] for s in samples)), "of", len(samples))


if __name__ == "__main__":
    main()
