"""Build cnn_w32_explained.html: the width-32 cnn_base trained with source-domain augmentation (seed 19).

Run from this folder with the main checkout's venv:
    ../../../.venv/bin/python3 build.py
Reads src_data/ (model.keras and history.json of run 20261120-172448_cnn_base_7abc102c, and the recovered
validation digits), the dataset and results/runs.jsonl of the main checkout, and inlines src/style.css,
src/engine.js and src/app.js into src/template.html. Writes cnn_w32_explained.html and src_data/page_data.json
(the same data, for the node test of the engine: node src/test_engine.js).
"""
import base64
import json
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

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402

RUN_ID = "20261120-172448_cnn_base_7abc102c"
DIGITS = dict(zip(CLASSES, "023456789"))
PER_CLASS_RIGHT, PER_CLASS_WRONG, N_JUNK = 4, 2, 6


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    model = keras.models.load_model(HERE / "src_data/model.keras", compile=False)
    X, letters = load_data(ROOT / "student_dataset.npz")
    y = encode_labels(letters)
    split = make_split(letters)
    junk = np.load(ROOT / f"cache/junk_{split.fingerprint()}_s19_50_30_0.97_5.npz")["val"] > JUNK_THRESHOLD
    Xv, yv = X[split.val], y[split.val]
    with np.load(HERE / "src_data/sources_val.npz") as cached:
        sources, src_error = cached["sources"], cached["error"]
    run = next(r for r in map(json.loads, open(ROOT / "results/runs.jsonl")) if r["run_id"] == RUN_ID)
    assert run["split"] == split.fingerprint()

    pred = model.predict(Xv, batch_size=1024, verbose=0).argmax(1)
    assert abs((pred == yv).mean() - run["val"]["acc_all"]) < 2e-3, (pred == yv).mean()

    # ---- weights, re-laid out for the JS engine: conv [Cout, Cin, 3, 3], dense [9, C*H*W] ----
    blob, layers_meta, convs = [], [], []
    for layer in model.layers:
        kind = layer.__class__.__name__
        shape = [int(d) for d in layer.output.shape[1:]]
        w = layer.get_weights()
        layers_meta.append({"name": layer.name, "kind": kind, "out": shape,
                            "trainable": int(sum(int(np.prod(v.shape)) for v in layer.trainable_weights)),
                            "frozen": int(sum(int(np.prod(v.shape)) for v in layer.non_trainable_weights))})
        if kind == "Conv2D":
            assert layer.kernel_size == (3, 3) and layer.padding == "same" and not layer.use_bias
            convs.append({"cin": int(w[0].shape[2]), "cout": int(w[0].shape[3])})
            blob.append(np.transpose(w[0], (3, 2, 0, 1)))
        elif kind == "BatchNormalization":
            assert abs(layer.epsilon - 1e-3) < 1e-9 and len(w) == 4
            blob.extend(w)  # gamma, beta, moving mean, moving variance
        elif kind == "Dense":
            c = convs[-1]["cout"]
            kernel = w[0].reshape(4, 4, c, 9)  # Flatten runs over (row, column, channel)
            blob.append(np.transpose(kernel, (3, 2, 0, 1)).reshape(9, -1))
            blob.append(w[1])
        elif kind == "Dropout":
            layers_meta[-1]["rate"] = float(layer.rate)
    weights = np.concatenate([np.asarray(a, np.float32).ravel() for a in blob])
    assert len(weights) == model.count_params(), (len(weights), model.count_params())

    # ---- sample images: per class a few right and wrong non-junk ones, plus flagged junk ----
    rng = np.random.default_rng(19)
    trusted = src_error <= 0.02
    chosen = []
    for k in range(len(CLASSES)):
        pool = np.flatnonzero((yv == k) & ~junk & trusted)
        right, wrong = pool[pred[pool] == k], pool[pred[pool] != k]
        chosen += list(rng.choice(right, PER_CLASS_RIGHT, replace=False))
        chosen += list(rng.choice(wrong, min(PER_CLASS_WRONG, len(wrong)), replace=False))
    chosen += list(rng.choice(np.flatnonzero(junk & trusted), N_JUNK, replace=False))
    chosen = np.array(chosen)
    img8 = np.round(Xv[chosen] * 255).astype(np.uint8)
    probs = model.predict(img8.astype(np.float32) / 255, verbose=0)  # exactly what the page feeds the engine
    src = sources[chosen]
    src8 = np.round(255 * src / np.maximum(src.max(axis=(1, 2), keepdims=True), 1e-9)).clip(0, 255).astype(np.uint8)
    samples = [{"y": int(yv[i]), "junk": bool(junk[i]), "p": [round(float(v), 5) for v in probs[n]],
                "ink": round(float(sources[i].sum()), 1)}
               for n, i in enumerate(chosen)]

    # ---- reference numbers for the node test: one image, every stage ----
    probe = keras.Model(model.input, [l.output for l in model.layers[1:]])
    outs = probe.predict(img8[:1].astype(np.float32) / 255, verbose=0)
    reference = {l.name: {"sum": float(np.sum(o)), "absmax": float(np.abs(o).max())}
                 for l, o in zip(model.layers[1:], outs)}

    history = json.loads((HERE / "src_data/history.json").read_text())
    rows = [json.loads(line) for line in open(ROOT / "results/runs.jsonl")]

    def mean_acc(width, smoothing, augment, epochs=100):
        accs = {}
        for r in rows:
            if (r["model"] == "cnn_base" and {"width": 16, **r["model_args"]} == {"width": width}
                    and r.get("schedule") == "cosine" and r["epochs"] == epochs and not r.get("supcon_epochs")
                    and (r.get("label_smoothing") or 0) == smoothing and (r.get("augment") or None) == augment
                    and r.get("val") and r["seed"] in (19, 20, 21)):
                accs[r["seed"]] = (r["val"]["acc_all"], r["val"]["acc_nonjunk"])
        a = np.array([accs[s] for s in sorted(accs)])
        return {"seeds": sorted(accs), "all": [round(100 * v, 2) for v in a[:, 0]],
                "nonjunk": [round(100 * v, 2) for v in a[:, 1]],
                "mean_all": round(100 * a[:, 0].mean(), 2), "mean_nonjunk": round(100 * a[:, 1].mean(), 2)}

    full = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    ladder = [
        {"label": "width 16, no extras", **mean_acc(16, 0, None)},
        {"label": "width 32", **mean_acc(32, 0, None)},
        {"label": "+ label smoothing 0.05", **mean_acc(32, 0.05, None)},
        {"label": "+ spectrum rotation ±10°", **mean_acc(32, 0.05, {"rotate": 10})},
        {"label": "+ source-domain augmentation", **mean_acc(32, 0.05, full)},
    ]
    widths = [{"width": w, **mean_acc(w, 0.05, full)} for w in (8, 16, 32, 48)]

    def other(model, args):
        accs = [r["val"]["acc_all"] for r in rows if r["model"] == model and r["model_args"] == args and r.get("val")
                and r.get("schedule") == "cosine" and r["epochs"] == 100 and not r.get("label_smoothing")
                and not r.get("augment") and not r.get("supcon_epochs") and r["seed"] in (19, 20, 21)]
        assert len(accs) == 3, (model, args, accs)
        return round(100 * float(np.mean(accs)), 2)

    extras = {"mlp": other("mlp", {}), "gap16": other("cnn_base", {"head": "gap"}), "flat16": other("cnn_base", {})}
    epochs200 = mean_acc(32, 0.05, full, epochs=200)

    data = {
        "run_id": RUN_ID, "classes": list(CLASSES), "digits": DIGITS, "convs": convs, "layers": layers_meta,
        "weights": b64(weights), "n_weights": int(len(weights)),
        "images": b64(img8), "sources": b64(src8), "samples": samples, "reference": reference,
        "history": {k: [round(float(v), 6) for v in history[k]] for k in
                    ("accuracy", "val_accuracy", "loss", "val_loss", "learning_rate")},
        "run": {"n_train": run["n_train"], "n_removed": run["n_train_junk_removed"], "n_val": run["n_val"],
                "batch_size": run["batch_size"], "learning_rate": run["learning_rate"],
                "weight_decay": run["weight_decay"], "label_smoothing": run["label_smoothing"],
                "epochs": run["epochs"], "seed": run["seed"], "augment": run["augment"],
                "train_seconds": round(run["train_seconds"], 1), "macs": run["macs"],
                "params_trainable": run["params_trainable"], "params_frozen": run["params_non_trainable"],
                "cpu_ms_per_image": round(run["timing_cpu"]["ms_per_image"], 4),
                "gpu_ms_per_image": round(run["timing_gpu"]["ms_per_image"], 4),
                "cpu": run["env"]["cpu"], "gpu": run["env"]["gpu"], "val": run["val"]},
        "ladder": ladder, "widths": widths, "epochs200": epochs200, "extras": extras,
    }
    (HERE / "src_data/page_data.json").write_text(json.dumps(data))

    page = (HERE / "src/template.html").read_text()
    app = "\n".join(p.read_text() for p in sorted((HERE / "src").glob("app_*.js")))
    parts = {"/*__STYLE__*/": (HERE / "src/style.css").read_text(), "/*__ENGINE__*/": (HERE / "src/engine.js").read_text(),
             "/*__APP__*/": "(() => {\n" + app + "\n})();"}
    for token, text in parts.items():
        assert token in page, token
        page = page.replace(token, text)
    page = page.replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    out = HERE / "cnn_w32_explained.html"
    out.write_text(page)
    print(f"{out}  {out.stat().st_size / 1e6:.2f} MB, {len(samples)} samples, {len(weights):,} weights")
    for step in ladder:
        print(f"  {step['label']:32s} {step['mean_all']:.2f}  nonjunk {step['mean_nonjunk']:.2f}  seeds {step['seeds']}")
    print("  widths", [(w["width"], w["all"]) for w in widths], "200 epochs", epochs200["all"])


if __name__ == "__main__":
    main()
