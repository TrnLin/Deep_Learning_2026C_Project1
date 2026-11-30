"""Pull everything the NeuroHIO B2 explainer page needs out of the real model and write src_data/page_data.json.

Run from the research worktree (it holds the model, the teachers, the caches and the dataset):

    cd <research worktree>
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts/research <main checkout>/.venv/bin/python3 \
        <this folder>/extract.py --cnn <path to the width-32 CNN export>

Validation part only. The hold-out test part is never touched.
"""
import argparse
import base64
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

import neuro_physics_hio  # noqa: F401  (registers StaticMultiStartHIOLayer)
from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.phase import sources_for_part

HERE = Path(__file__).resolve().parent
RUN = "runs/research/fair100_b2_nhio_153k_100ep_s19"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def tr_params(m):
    return int(sum(int(np.prod(w.shape)) for w in m.trainable_weights))


def nontr_params(m):
    return int(sum(int(np.prod(w.shape)) for w in m.non_trainable_weights))


def twin_rms(a, b):
    """RMS difference after scaling both pictures to peak 1, allowing the 180-degree twin and a shift of up to two pixels
    (all three are invisible in a normalised spectrum). Returned as a fraction of the peak."""
    a = a / max(float(a.max()), 1e-12)
    b = b / max(float(b.max()), 1e-12)
    best = np.inf
    for cand in (a, a[::-1, ::-1]):
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                best = min(best, float(np.sqrt(np.mean((np.roll(cand, (dr, dc), (0, 1)) - b) ** 2))))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--model", default=f"{RUN}/model.keras",
                    help="B2 file; since 2026-11-30 the page uses the adopted fine-tune, "
                         "<repo>/exports/second_proposal_model/second_proposal_model.keras")
    args = ap.parse_args()

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    va = split.val
    Xv, yv = X[va].astype(np.float32), y[va]
    clean = junk["val"] <= JUNK_THRESHOLD
    src = sources_for_part(X, split, "val")

    full = keras.models.load_model(args.model, compile=False)
    init = [l for l in full.layers if l.name.startswith("init")][0]
    hio = [l for l in full.layers if l.name == "static_hio"][0]
    cls = [l for l in full.layers if l.name.startswith("cls")][0]

    # ---- the three stages, run separately on all 4,500 validation spectra ----
    # One probe model over the same graph, run with predict_on_batch at batch 1,024 (the project's prediction path).
    # HIO amplifies float rounding, so a different batch size or eager execution changes a few labels.
    inp = keras.Input((32, 32))
    io_sym = init(inp)
    s_sym, e_sym = hio([inp, io_sym["s0"], io_sym["log_range"]])
    probe = keras.Model(inp, [io_sym["s0"], io_sym["log_range"], s_sym, e_sym, cls([s_sym, inp, e_sym])])
    outs = [probe.predict_on_batch(Xv[i:i + 1024]) for i in range(0, len(Xv), 1024)]
    s0, mhat, srec, rterr, P = (np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(5))
    mhat, rterr = mhat[:, 0], rterr[:, 0]
    mode_check = {}
    for name, fn in (("predict_on_batch, batch 1,024", lambda: np.concatenate([np.asarray(full.predict_on_batch(Xv[i:i + 1024])) for i in range(0, len(Xv), 1024)])),
                     ("predict_on_batch, batch 512", lambda: np.concatenate([np.asarray(full.predict_on_batch(Xv[i:i + 512])) for i in range(0, len(Xv), 512)])),
                     ("eager call, batch 500", lambda: np.concatenate([full(tf.constant(Xv[i:i + 500]), training=False).numpy() for i in range(0, len(Xv), 500)]))):
        pp = fn(); mode_check[name] = {"correct": int((pp.argmax(1) == yv).sum()), "labels_vs_1024": int((pp.argmax(1) != P.argmax(1)).sum())}
    print(mode_check)
    pred = P.argmax(1)
    saved_path = Path(args.model).parent / "val_probs.npy"
    differ = None
    if saved_path.exists():  # the original training run logged its validation probabilities; the export does not
        saved = np.load(saved_path)
        differ = int((pred != saved.argmax(1)).sum())
        print("labels differing from the saved val_probs.npy:", differ, "max prob diff", float(np.abs(P - saved).max()))
        assert differ <= 40
    correct = int((pred == yv).sum())
    print("B2 correct", correct, "of", len(yv))

    cnn = keras.models.load_model(args.cnn, compile=False)
    Pc = np.concatenate([cnn.predict_on_batch(Xv[i:i + 1000]) for i in range(0, len(Xv), 1000)])
    predc = Pc.argmax(1)
    print("CNN correct", int((predc == yv).sum()))

    # ---- gates: the two learned Dense(1, sigmoid) layers fed by softsign(50 e), softsign(150 e) ----
    gates = [l for l in cls.layers if isinstance(l, keras.layers.Dense) and l.units == 1]
    gw = []
    for l in gates:
        w, b = l.get_weights()
        gw.append({"name": l.name, "w": w[:, 0].tolist(), "b": float(b[0])})
    # build_dual_hio_classifier creates the picture gate (g_sp, bias init 1.5) before the spectrum gate (g_fx),
    # so the lower Keras name suffix is the picture gate.
    def gate_vals(e):
        f = np.stack([(50 * e) / (1 + np.abs(50 * e)), (150 * e) / (1 + np.abs(150 * e))], 1)
        return [1 / (1 + np.exp(-(f @ np.array(g["w"]) + g["b"]))) for g in gw]

    gw.sort(key=lambda g: int(g["name"].rsplit("_", 1)[-1]) if g["name"][-1].isdigit() else 0)
    gate_pic, gate_spec = gw

    gv = dict(zip([g["name"] for g in gw], gate_vals(rterr)))
    g_pic_all, g_spec_all = gv[gate_pic["name"]], gv[gate_spec["name"]]

    # ---- the two teachers (training only): they see the recovered digit, not the spectrum ----
    tdir = Path("cache/privileged_teachers")
    teachers = [keras.models.load_model(tdir / n, compile=False) for n in ("oracle_cnn_swish_s19.keras", "oracle_seresnet_s20.keras")]

    def teacher(g):
        g = tf.constant(g, tf.float32)
        acc = 0
        for t in teachers:
            acc = acc + 0.5 * (t(g, training=False) + t(tf.reverse(g, [1, 2]), training=False))
        q = (acc / len(teachers)).numpy()
        q = np.maximum(q - 0.004, 1e-5)
        return q / q.sum(1, keepdims=True)

    Q = np.concatenate([teacher(src["sources"][i:i + 500]) for i in range(0, len(Xv), 500)])
    teacher_acc_nj = float((Q.argmax(1)[clean] == yv[clean]).mean())
    teacher_info = [{"name": t.name, "params": tr_params(t)} for t in teachers]

    # ---- pick examples ----
    rng = np.random.default_rng(7)
    true_src = src["sources"]
    recon_err = np.array([twin_rms(srec[i], true_src[i]) for i in range(len(Xv))])
    guess_err = np.array([twin_rms(s0[i], true_src[i]) for i in range(len(Xv))])
    picks, why = [], {}
    for c in range(9):  # one easy, typical example per class
        ok = np.where(clean & (yv == c) & (pred == yv) & (predc == yv) & (rterr < np.percentile(rterr, 50)))[0]
        i = int(rng.choice(ok)); picks.append(i); why[i] = "typical"
    win = np.where(clean & (pred == yv) & (predc != yv) & (rterr < 0.01))[0]
    for i in rng.choice(win, 3, replace=False):
        picks.append(int(i)); why[int(i)] = "b2_wins"
    loss = np.where(clean & (pred != yv) & (predc == yv))[0]
    i = int(rng.choice(loss)); picks.append(i); why[i] = "cnn_wins"
    bad = np.where(clean & (rterr > np.percentile(rterr, 97)))[0]
    i = int(rng.choice(bad)); picks.append(i); why[i] = "bad_fit"
    jk = np.where(~clean)[0]
    i = int(rng.choice(jk)); picks.append(i); why[i] = "junk"

    # stage-by-stage internals for the picked examples (the layer's own methods)
    xb = tf.constant(Xv[picks])
    io = init(xb, training=False)
    s0p, m0 = io["s0"], io["log_range"][:, 0]
    b = len(picks)
    x3 = tf.repeat(xb, 3, axis=0); s3 = tf.repeat(s0p, 3, axis=0)
    m3 = tf.reshape(m0[:, None] + tf.constant([0.0, -hio.dm1, hio.dm1])[None, :], [-1])
    g3 = hio._run_hio(s3, x3, m3, hio.n_hio1, hio.n_er1)
    e3 = tf.reshape(tf.sqrt(tf.reduce_mean(tf.square(hio._spec(g3) - x3), axis=(1, 2))), [b, 3]).numpy()
    g3 = tf.reshape(g3, [b, 3, 32, 32]).numpy()
    pick1 = e3.argmin(1)
    best_m = m3.numpy().reshape(b, 3)[np.arange(b), pick1]
    offs2 = np.concatenate([[0.0], np.linspace(-hio.dm2, hio.dm2, hio.r2 - 1)]).astype(np.float32)
    rnd = (tf.random.stateless_uniform([hio.r2 - 1, 32, 32], [19, 73]) * tf.cast(hio._support, tf.float32)).numpy()
    g_init2 = np.concatenate([g3[np.arange(b), pick1][:, None], np.tile(rnd[None], (b, 1, 1, 1))], 1).reshape(-1, 32, 32)
    mr = (best_m[:, None] + offs2[None, :]).reshape(-1).astype(np.float32)
    xr = tf.repeat(xb, hio.r2, axis=0)
    gr = hio._run_hio(tf.constant(g_init2), xr, tf.constant(mr), hio.n_hio2, hio.n_er2)
    er = tf.reshape(tf.sqrt(tf.reduce_mean(tf.square(hio._spec(gr) - xr), axis=(1, 2))), [b, hio.r2]).numpy()

    # the reader on the 180-degree-flipped drawing (the twin the solver might have returned instead)
    sp = tf.constant(srec[picks]); ep = tf.constant(rterr[picks][:, None])
    p_same = cls([sp, xb, ep], training=False).numpy()
    p_flip = cls([tf.reverse(sp, [1, 2]), xb, ep], training=False).numpy()
    flip_maxdiff = float(np.abs(p_same - p_flip).max())
    print("reader: max probability change when the drawing is flipped 180 degrees:", flip_maxdiff)

    examples = []
    for k, i in enumerate(picks):
        examples.append({
            "idx": int(i), "why": why[i], "label": int(yv[i]), "junk": bool(not clean[i]),
            "x": b64(Xv[i]), "src": b64(true_src[i]), "s0": b64(s0[i]), "srec": b64(srec[i]),
            "m_hat": float(mhat[i]), "m_true": float(src["log_range"][i]), "src_err": float(src["error"][i]),
            "e3": e3[k].tolist(), "e2": er[k].tolist(), "rt_err": float(rterr[i]),
            "g_pic": float(g_pic_all[i]), "g_spec": float(g_spec_all[i]),
            "p": P[i].round(5).tolist(), "p_cnn": Pc[i].round(5).tolist(), "q": Q[i].round(5).tolist(),
            "guess_err": float(guess_err[i]), "recon_err": float(recon_err[i]),
        })

    # ---- validation-wide summaries ----
    edges = [0, 0.004, 0.006, 0.01, 0.02, 0.04, 1.0]
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = clean & (rterr >= lo) & (rterr < hi)
        buckets.append({"lo": lo, "hi": hi, "n": int(sel.sum()),
                        "b2": float((pred[sel] == yv[sel]).mean()) if sel.any() else None,
                        "cnn": float((predc[sel] == yv[sel]).mean()) if sel.any() else None,
                        "g_pic": float(np.mean(g_pic_all[sel])) if sel.any() else None,
                        "g_spec": float(np.mean(g_spec_all[sel])) if sel.any() else None})
    hist, hedges = np.histogram(np.log10(np.clip(rterr, 1e-4, 1)), bins=40, range=(-3.2, -0.7))
    per_class = [{"b2": float((pred[clean & (yv == c)] == c).mean()), "cnn": float((predc[clean & (yv == c)] == c).mean()),
                  "n": int((clean & (yv == c)).sum())} for c in range(9)]
    conf_b2 = np.zeros((9, 9), int); conf_cnn = np.zeros((9, 9), int)
    for t, p_, pc in zip(yv[clean], pred[clean], predc[clean]):
        conf_b2[t, p_] += 1; conf_cnn[t, pc] += 1
    both = {"both_right": int(((pred == yv) & (predc == yv)).sum()), "b2_only": int(((pred == yv) & (predc != yv)).sum()),
            "cnn_only": int(((pred != yv) & (predc == yv)).sum()), "both_wrong": int(((pred != yv) & (predc != yv)).sum())}

    # ---- layer tables ----
    def layer_rows(model, skip_zero=True):
        rows = []
        for l in model.layers:
            if isinstance(l, keras.layers.InputLayer):
                continue
            t, n = tr_params(l), nontr_params(l)
            if skip_zero and t == 0 and type(l).__name__ not in ("MaxPooling2D", "GlobalAveragePooling2D", "Flatten", "Concatenate"):
                continue
            rows.append({"name": l.name, "type": type(l).__name__, "shape": str(tuple(l.output.shape[1:])), "tr": t, "nt": n})
        return rows

    enc = [l for l in cls.layers if l.name == "digit_encoder"][0]
    probs_layer = [l for l in cls.layers if l.name == "probs"][0]
    spec_branch = tr_params(cls) - tr_params(enc) - sum(tr_params(l) for l in gates) - tr_params(probs_layer)
    parts = {"init": tr_params(init), "encoder": tr_params(enc), "spec": spec_branch,
             "gates": sum(tr_params(l) for l in gates), "head": tr_params(probs_layer), "total": tr_params(full)}

    data = {
        "classes": list(CLASSES), "n_val": int(len(yv)), "n_clean": int(clean.sum()),
        "b2_correct": correct, "b2_correct_clean": int((pred[clean] == yv[clean]).sum()),
        "cnn_correct": int((predc == yv).sum()), "cnn_correct_clean": int((predc[clean] == yv[clean]).sum()),
        "model_path": args.model, "agreement": both, "differ_from_saved": differ, "mode_check": mode_check, "flip_maxdiff": flip_maxdiff, "parts": parts,
        "hio_cfg": {k: getattr(hio, k) for k in ("n_hio1", "n_er1", "dm1", "r2", "n_hio2", "n_er2", "dm2", "box", "beta")},
        "rnd_starts": [b64(r) for r in rnd],
        "gates": {"pic": gate_pic, "spec": gate_spec},
        "examples": examples,
        "buckets": buckets, "hist": {"counts": hist.tolist(), "edges": hedges.tolist()},
        "rt_err_median": float(np.median(rterr)), "rt_err_p90": float(np.percentile(rterr, 90)),
        "m_mae": float(np.mean(np.abs(mhat - src["log_range"]))),
        "guess_err_median": float(np.median(guess_err[clean])), "recon_err_median": float(np.median(recon_err[clean])),
        "per_class": per_class, "conf_b2": conf_b2.tolist(), "conf_cnn": conf_cnn.tolist(),
        "teachers": teacher_info, "teacher_acc_clean": teacher_acc_nj,
        "gate_pic_mean": float(g_pic_all.mean()), "gate_spec_mean": float(g_spec_all.mean()),
        "layers_init": layer_rows(init), "layers_enc": layer_rows(enc), "layers_cls": layer_rows(cls),
    }
    out = HERE / "src_data" / "page_data.json"
    out.write_text(json.dumps(data))
    print("wrote", out, out.stat().st_size // 1024, "KB")
    print(json.dumps({k: data[k] for k in ("parts", "agreement", "rt_err_median", "m_mae", "guess_err_median",
                                           "recon_err_median", "teacher_acc_clean", "gate_pic_mean", "gate_spec_mean")}, indent=1))
    print(json.dumps(buckets, indent=0))
    print("gates", gate_pic, gate_spec)
    for e in examples:
        print(e["why"], CLASSES[e["label"]], "rt", round(e["rt_err"], 4), "e3", np.round(e["e3"], 4), "e2", np.round(e["e2"], 4),
              "gp", round(e["g_pic"], 2), "gs", round(e["g_spec"], 2), "pred", CLASSES[int(np.argmax(e["p"]))], CLASSES[int(np.argmax(e["p_cnn"]))])


if __name__ == "__main__":
    main()
