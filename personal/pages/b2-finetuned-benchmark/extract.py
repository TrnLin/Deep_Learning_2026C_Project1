"""Measure the exported, Reader-fine-tuned NeuroHIO B2 for the benchmark page; writes src_data/measured.json.

Run from the repo root with the main checkout's venv (TensorFlow) and one free GPU:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:exports/second_proposal_model <main checkout>/.venv/bin/python3 \
        personal/pages/b2-finetuned-benchmark/extract.py --old <seed-19 export before the fine-tune>

The pre-fine-tune seed-19 export is in git: git show bdeb37a:exports/second_proposal_model/second_proposal_model.keras.
A CPU pass runs in a child process with CUDA_VISIBLE_DEVICES="" (same script, --cpu-child).
Validation part only. The hold-out test part is never touched (its one score is copied from results/ by build.py).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

import second_proposal_hio  # noqa: F401  (registers StaticMultiStartHIOLayer)
from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split

HERE = Path(__file__).resolve().parent
EXP = Path("exports/second_proposal_model")
FILES = {19: "second_proposal_model.keras", 20: "second_proposal_model_seed20.keras", 21: "second_proposal_model_seed21.keras"}
CNN = Path("exports/s4043097_project1_model.keras")
FK = (5, 8)  # indices of f and k


def data():
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)[split.val]
    x = X[split.val].astype(np.float32)
    clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD
    return x, y, clean


def probs(model, x, bs=1024):
    return np.concatenate([np.asarray(model.predict_on_batch(x[i:i + bs])) for i in range(0, len(x), bs)])


def timed(fn, reps):
    out = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); out.append(time.perf_counter() - t)
    return out


def speed(path, x, reps_full, reps_one):
    t = time.perf_counter(); m = keras.models.load_model(path, compile=False); load_s = time.perf_counter() - t
    t = time.perf_counter(); m.predict_on_batch(x[:1024]); first_s = time.perf_counter() - t
    full = timed(lambda: probs(m, x), reps_full)
    m.predict_on_batch(x[:1])
    one = timed(lambda: m.predict_on_batch(x[:1]), reps_one)
    return {"load_s": load_s, "first_call_s": first_s, "full_pass_s": full, "one_image_s": one, "n": len(x)}, m


def metrics(P, y, clean):
    pred = P.argmax(1)
    ok = pred == y
    conf = P.max(1)
    top2 = (np.argsort(-P, 1)[:, :2] == y[:, None]).any(1)
    nll = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
    def ece(sel, bins=15):
        e, rows = 0.0, []
        edges = np.linspace(0, 1, bins + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = sel & (conf > lo) & (conf <= hi)
            if s.any():
                e += s.sum() / sel.sum() * abs(ok[s].mean() - conf[s].mean())
                rows.append({"lo": float(lo), "hi": float(hi), "n": int(s.sum()), "acc": float(ok[s].mean()), "conf": float(conf[s].mean())})
        return float(e), rows
    ece_nj, rel_nj = ece(clean)
    ece_all, _ = ece(np.ones_like(clean))
    conf_nj = np.zeros((9, 9), int)
    for t, p in zip(y[clean], pred[clean]):
        conf_nj[t, p] += 1
    fk = clean & (((pred == FK[0]) & (y == FK[1])) | ((pred == FK[1]) & (y == FK[0])))
    return {
        "correct": int(ok.sum()), "n": int(len(y)), "correct_nj": int(ok[clean].sum()), "n_nj": int(clean.sum()),
        "correct_junk": int(ok[~clean].sum()), "n_junk": int((~clean).sum()), "fk_errors": int(fk.sum()),
        "top2_nj": float(top2[clean].mean()), "top2_all": float(top2.mean()),
        "nll_all": float(nll.mean()), "nll_nj": float(nll[clean].mean()),
        "ece_all": ece_all, "ece_nj": ece_nj, "reliability_nj": rel_nj,
        "conf_right_nj": float(conf[clean & ok].mean()), "conf_wrong_nj": float(conf[clean & ~ok].mean()),
        "conf_junk": float(conf[~clean].mean()),
        "recall_nj": [float(ok[clean & (y == c)].mean()) for c in range(9)],
        "recall_all": [float(ok[y == c].mean()) for c in range(9)],
        "confusion_nj": conf_nj.tolist(),
    }, pred


def part_of(path):
    """Model part for a weight/layer path inside the exported functional model."""
    if path.startswith("init"):
        return "guesser"
    if path.startswith("static_hio"):
        return "fixer"
    if "digit_encoder" in path:
        return "draw"
    if "/probs/" in path or path.endswith("/probs"):
        return "out"
    return "reader_rest"


def layer_table(full, gate_names):
    rows = []
    def walk(model, prefix, depth):
        for l in model.layers:
            if isinstance(l, keras.layers.InputLayer):
                continue
            path = f"{prefix}{l.name}"
            tr = int(sum(np.prod(w.shape) for w in l.trainable_weights))
            nt = int(sum(np.prod(w.shape) for w in l.non_trainable_weights))
            try:
                shape = str(tuple(l.output.shape[1:]))
            except (AttributeError, ValueError):
                shape = "?"
            part = part_of(path + "/")
            if l.name in gate_names:
                part = "gates"
            elif part == "reader_rest":
                part = "spec"
            nested = isinstance(l, keras.Model)
            rows.append({"path": path, "name": l.name, "type": type(l).__name__, "shape": shape, "tr": tr, "nt": nt,
                         "part": part, "depth": depth, "nested": nested})
            if nested:
                walk(l, path + "/", depth + 1)
    walk(full, "", 0)
    return rows


def weight_change(new, old):
    """Relative change ||new-old|| / ||old|| per variable, matched by variable path."""
    o = {v.path: v.numpy() for v in old.weights}
    out = []
    for v in new.weights:
        a = v.numpy(); b = o.get(v.path)
        if b is None or b.shape != a.shape:
            out.append({"path": v.path, "missing": True}); continue
        nb = float(np.linalg.norm(b))
        out.append({"path": v.path, "n": int(a.size), "trainable": bool(v.trainable),
                    "rel": float(np.linalg.norm(a - b) / nb) if nb else None, "max_abs": float(np.abs(a - b).max())})
    return out


def cpu_child():
    x, y, clean = data()
    res = {"threads": os.cpu_count()}
    for key, path in (("b2", EXP / FILES[19]), ("cnn", CNN)):
        sp, m = speed(path, x, 3, 30)
        P = probs(m, x)
        res[key] = {"speed": sp, "pred": P.argmax(1).tolist()}
    print("JSON:" + json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="seed-19 export before the Reader fine-tune")
    ap.add_argument("--cpu-child", action="store_true")
    a = ap.parse_args()
    if a.cpu_child:
        return cpu_child()
    x, y, clean = data()
    gpu = tf.config.list_physical_devices("GPU")
    out = {"classes": list(CLASSES), "gpu": tf.config.experimental.get_device_details(gpu[0]).get("device_name") if gpu else None,
           "tf": tf.__version__, "keras": keras.__version__, "n": int(len(y)), "n_nj": int(clean.sum())}

    # ---- speed + accuracy on the GPU (seed 19 and the CNN), then the other seeds ----
    sp, m19 = speed(EXP / FILES[19], x, 5, 100)
    out["speed_gpu_b2"] = sp
    spc, cnn = speed(CNN, x, 5, 100)
    out["speed_gpu_cnn"] = spc
    seeds, preds = {}, {}
    for s, f in FILES.items():
        m = m19 if s == 19 else keras.models.load_model(EXP / f, compile=False)
        P = probs(m, x)
        seeds[s], preds[s] = metrics(P, y, clean)
        print("seed", s, seeds[s]["correct"], seeds[s]["correct_nj"])
    out["seeds"] = seeds
    out["cnn"], pc = metrics(probs(cnn, x), y, clean)
    old = keras.models.load_model(a.old, compile=False)
    out["old19"], po = metrics(probs(old, x), y, clean)
    p = preds[19]
    def h2h(q):
        return {"both_right": int(((p == y) & (q == y)).sum()), "new_only": int(((p == y) & (q != y)).sum()),
                "other_only": int(((p != y) & (q == y)).sum()), "both_wrong": int(((p != y) & (q != y)).sum()),
                "labels_differ": int((p != q).sum())}
    out["h2h_cnn"], out["h2h_old"] = h2h(pc), h2h(po)
    out["h2h_cnn_nj"] = {k: v for k, v in zip(("both_right", "new_only", "other_only", "both_wrong"),
                         [int(((p == y) & (pc == y) & clean).sum()), int(((p == y) & (pc != y) & clean).sum()),
                          int(((p != y) & (pc == y) & clean).sum()), int(((p != y) & (pc != y) & clean).sum())])}

    # ---- run-to-run: same file, other batch sizes, eager ----
    rep = [{"mode": "batch 1,024 (reference)", "correct": seeds[19]["correct"], "differ": 0}]
    for bs in (1024, 512, 256, 64):
        q = probs(m19, x, bs).argmax(1)
        rep.append({"mode": f"batch {bs:,}" + (" (repeat)" if bs == 1024 else ""), "correct": int((q == y).sum()), "differ": int((q != p).sum())})
    q = np.concatenate([np.asarray(m19(x[i:i + 1024], training=False)).argmax(1) for i in range(0, len(x), 1024)])
    rep.append({"mode": "eager call, batch 1,024", "correct": int((q == y).sum()), "differ": int((q != p).sum())})
    out["repeat"] = rep

    # ---- structure ----
    cls = [l for l in m19.layers if l.name.startswith("cls")][0]
    gates = [l.name for l in cls.layers if isinstance(l, keras.layers.Dense) and l.units == 1]
    out["layers"] = layer_table(m19, set(gates))
    out["params_trainable"] = int(sum(np.prod(w.shape) for w in m19.trainable_weights))
    out["params_total"] = int(sum(np.prod(w.shape) for w in m19.weights))
    out["cnn_params_trainable"] = int(sum(np.prod(w.shape) for w in cnn.trainable_weights))
    out["weight_change"] = weight_change(m19, old)
    hio = [l for l in m19.layers if l.name == "static_hio"][0]
    out["hio_config"] = {k: v for k, v in hio.get_config().items() if k not in ("name", "dtype", "trainable")}
    out["io"] = {"input": str(m19.input_shape), "output": str(m19.output_shape)}

    # ---- CPU, in a child process without the GPU ----
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, __file__, "--old", a.old, "--cpu-child"], env=env, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON:")]
    if not line:
        print(r.stderr[-3000:]); raise SystemExit("CPU child failed")
    cpu = json.loads(line[0][5:])
    for key, ref in (("b2", p), ("cnn", pc)):
        q = np.array(cpu[key].pop("pred"))
        cpu[key].update({"correct": int((q == y).sum()), "correct_nj": int((q[clean] == y[clean]).sum()), "differ_from_gpu": int((q != ref).sum())})
    out["cpu"] = cpu

    (HERE / "src_data").mkdir(exist_ok=True)
    (HERE / "src_data/measured.json").write_text(json.dumps(out, indent=1, default=float))
    print("wrote src_data/measured.json")


if __name__ == "__main__":
    main()
