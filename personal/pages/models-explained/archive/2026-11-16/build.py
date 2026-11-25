"""Build models_explained.html: every number is computed here from the code and the results log.

Run (CPU only, trains nothing, writes only into this folder):
    cd personal/pages/models-explained && ../../../.venv/bin/python3 build.py

Sources (read-only): the p1 package, results/runs.jsonl and runs/<run_id>/history.json of the worktree
below (override with P1_ROOT=<folder holding student_dataset.npz>).
"""

import base64
import html
import io
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: never touch the GPUs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get(
    "P1_ROOT",
    "/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/model-pipeline-baseline-00a3790ccd8bc02d"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from p1.config import CLASSES  # noqa: E402

RUNS = [json.loads(line) for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines() if line.strip()]
FK = (CLASSES.index("f"), CLASSES.index("k"))


# ---------------------------------------------------------------- formatting
def num(n):
    return f"{int(round(n)):,}"


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def pts(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def k_(n):
    return f"{n / 1000:.1f}k" if n < 100_000 else f"{n / 1000:.0f}k"


def mega(n):
    return f"{n / 1e6:.2f} M"


def prange(v):
    lo, hi = round(100 * min(v)), round(100 * max(v))
    return f"{lo}%" if lo == hi else f"{lo}–{hi}%"


def esc(s):
    return html.escape(str(s), quote=True)


# ---------------------------------------------------------------- configurations
def cfg_key(model, args):
    return ("half" if model == "cnn_half" else "full", args.get("head", "flatten"), int(args.get("width", 16)))


TAGS = {  # (input, head, width) -> id used on the page
    ("full", "flatten", 16): "C1", ("full", "flatten", 8): "C2-w8", ("full", "flatten", 24): "C2-w24",
    ("full", "flatten", 32): "C2-w32", ("full", "gap", 16): "C3", ("half", "flatten", 16): "C4",
    ("full", "gap", 8): "C2+C3", ("half", "gap", 16): "C4+C3", ("half", "flatten", 8): "C4+C2",
    ("half", "gap", 8): "C4+C2+C3",
}


def label(key):
    inp, head, w = key
    return f"{inp} · {'GAP' if head == 'gap' else 'Flatten'} · w{w}"


def registry_call(key):
    inp, head, w = key
    args = []
    if w != 16:
        args.append(f"width={w}")
    if head != "flatten":
        args.append('head="gap"')
    return f"{'cnn_half' if inp == 'half' else 'cnn_base'}({', '.join(args)})"


def is_fixed(r):
    return r.get("schedule") == "cosine" and r["epochs"] == 60


def is_first(r):
    return (r.get("schedule") or "plateau_es") == "plateau_es" and (r.get("early_stop_on") or "all") == "all"


def history(r):
    return json.loads((ROOT / "runs" / r["run_id"] / "history.json").read_text())


def fk_share(rs):
    cm = sum(np.array(r["val"]["confusion_nonjunk"]) for r in rs)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    fk = int(off[FK[0], FK[1]] + off[FK[1], FK[0]])
    recall = cm.diagonal() / cm.sum(axis=1)
    return fk, int(off.sum()), {c: float(v) for c, v in zip(CLASSES, recall)}


def summarise(rs):
    a = np.array([r["val"]["acc_all"] for r in rs])
    n = np.array([r["val"]["acc_nonjunk"] for r in rs])
    fk, errs, recall = fk_share(rs)
    r0 = rs[0]
    return {
        "seeds": sorted(int(r["seed"]) for r in rs),
        "acc": float(a.mean()), "sd": float(a.std(ddof=1)), "nj": float(n.mean()), "njsd": float(n.std(ddof=1)),
        "per_seed": {int(r["seed"]): float(r["val"]["acc_all"]) for r in rs},
        "params": int(r0["params_trainable"]), "nontrain": int(r0["params_non_trainable"]), "macs": int(r0["macs"]),
        "cpu": float(np.median([r["timing_cpu"]["total_ms_median"] for r in rs])),
        "gpu": float(np.median([r["timing_gpu"]["total_ms_median"] for r in rs])),
        "fk": fk, "errs": errs, "recall": recall,
    }


groups = defaultdict(list)
for r in RUNS:
    if is_fixed(r) and r["model"] != "mlp":
        groups[cfg_key(r["model"], r["model_args"])].append(r)
FIXED = {k: summarise(v) for k, v in groups.items()}
assert all(len(v["seeds"]) == 3 for v in FIXED.values()), "every configuration needs 3 seeds"
assert set(FIXED) == set(TAGS), set(FIXED) ^ set(TAGS)
MLP = summarise([r for r in RUNS if is_fixed(r) and r["model"] == "mlp"])
CEIL = RUNS[0]["val"]["ceiling"]
JUNK = RUNS[0]["val"]["junk_share"]
N_TRAIN, N_REMOVED, N_VAL = RUNS[0]["n_train"], RUNS[0]["n_train_junk_removed"], RUNS[0]["n_val"]
N_VAL_JUNK = round(JUNK * N_VAL)
ENV = next(r["env"] for r in RUNS if is_fixed(r))

REF = {}
for r in RUNS:
    if r["model"] in ("majority", "logreg_halfplane", "svm_pca100"):
        REF[r["model"]] = {"acc": r["val"]["acc_all"], "nj": r["val"]["acc_nonjunk"], "stored": r["stored_values"],
                           "cpu": r["timing_cpu"]["total_ms_median"], "train_s": r["train_seconds"],
                           "pred": None}
SVM = REF["svm_pca100"]

# ---------------------------------------------------------------- factor effects (2x2x2, paired by seed)
grid = {}
for r in RUNS:
    if is_fixed(r) and r["model"] != "mlp":
        k = cfg_key(r["model"], r["model_args"])
        if k[2] in (8, 16):
            grid[(*k, int(r["seed"]))] = r


def effect(idx, base, alt):
    d = []
    for key, r in grid.items():
        if key[idx] != alt:
            continue
        other = list(key)
        other[idx] = base
        d.append(100 * (r["val"]["acc_all"] - grid[tuple(other)]["val"]["acc_all"]))
    d = np.array(d)
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    A = [r for key, r in grid.items() if key[idx] == alt]
    B = [r for key, r in grid.items() if key[idx] == base]

    def ratio(f):
        return float(np.median([f(r) for r in A]) / np.median([f(r) for r in B]))

    return {"n": len(d), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "params": ratio(lambda r: r["params_trainable"]), "macs": ratio(lambda r: r["macs"]),
            "cpu": ratio(lambda r: r["timing_cpu"]["total_ms_median"]),
            "diffs": [float(x) for x in d]}


EFF = {"half": effect(0, "full", "half"), "gap": effect(1, "flatten", "gap"), "w8": effect(2, 16, 8)}

# ---------------------------------------------------------------- first protocol (early stopping)
FIRST = []
for r in RUNS:
    if is_first(r) and r["model"] not in REF:
        va = history(r)["val_accuracy"]
        b = int(r["best_epoch"])
        k = cfg_key(r["model"], r["model_args"]) if r["model"] != "mlp" else None
        FIRST.append({"id": TAGS[k] if k else "M1", "label": label(k) if k else "mlp", "seed": int(r["seed"]),
                      "stopped": len(va), "restored": b, "kept": va[b - 1], "best": max(va),
                      "best_ep": int(np.argmax(va)) + 1, "lost": 100 * (max(va) - va[b - 1]),
                      "width": k[2] if k else None, "key": k})
FIRST.sort(key=lambda x: -x["lost"])
c1_first = [x["kept"] for x in FIRST if x["id"] == "C1"]
C1_FIRST_SD = float(np.std(c1_first, ddof=1))
C1_FIRST_MEAN = float(np.mean(c1_first))

# Width sweep under both protocols (full input, Flatten head)
SWEEP = {"first": [], "fixed": []}
for w in (8, 16, 24, 32):
    kept = [x["kept"] for x in FIRST if x["key"] == ("full", "flatten", w)]
    SWEEP["first"].append({"w": w, "acc": float(np.mean(kept)), "n": len(kept), "vals": kept})
    s = FIXED[("full", "flatten", w)]
    SWEEP["fixed"].append({"w": w, "acc": s["acc"], "sd": s["sd"], "n": 3, "vals": list(s["per_seed"].values())})

# Curves: width 32, seed 19, early stopping vs fixed 60-epoch cosine; and the pilot
def find(model, args, seed, pred):
    rs = [r for r in RUNS if r["model"] == model and r["model_args"] == args and int(r["seed"]) == seed and pred(r)]
    assert len(rs) == 1, (model, args, seed, len(rs))
    return rs[0]


w32_es = find("cnn_base", {"width": 32}, 19, is_first)
w32_cos = find("cnn_base", {"width": 32}, 19, is_fixed)
c1_cos = find("cnn_base", {}, 19, is_fixed)
h_es, h_cos, h_c1 = history(w32_es), history(w32_cos), history(c1_cos)
CURVES = {
    "es": [float(v) for v in h_es["val_accuracy"]], "es_restored": int(w32_es["best_epoch"]),
    "es_lr": [float(v) for v in h_es["learning_rate"]],
    "cos": [float(v) for v in h_cos["val_accuracy"]], "cos_train": [float(v) for v in h_cos["accuracy"]],
    "cos_lr": [float(v) for v in h_cos["learning_rate"]],
    "c1_train": [float(v) for v in h_c1["accuracy"]], "c1_val": [float(v) for v in h_c1["val_accuracy"]],
}
PILOT = []
for args in ({}, {"width": 32}):
    for ep in (60, 100):
        r = next(r for r in RUNS if r["model"] == "cnn_base" and r["model_args"] == args and int(r["seed"]) == 19
                 and r.get("schedule") == "cosine" and r["epochs"] == ep)
        va = history(r)["val_accuracy"]
        PILOT.append({"w": args.get("width", 16), "epochs": ep, "acc": r["val"]["acc_all"], "best": max(va),
                      "train_s": r["train_seconds"]})

# ---------------------------------------------------------------- architectures from the code
import keras  # noqa: E402

from p1.measure import count_macs, count_params  # noqa: E402
from p1.models import build_model  # noqa: E402


def layer_rows(model):
    out = []
    for layer in model.layers:
        shape = [int(s) for s in layer.output.shape[1:]]
        tr = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        nt = sum(int(np.prod(w.shape)) for w in layer.non_trainable_weights)
        pos = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        kernel = getattr(layer, "kernel", None)
        macs = pos * int(np.prod(kernel.shape)) if kernel is not None else 0
        row = {"type": layer.__class__.__name__, "shape": shape, "tr": tr, "nt": nt, "macs": macs}
        if row["type"] == "Conv2D":
            row["k"] = [int(s) for s in kernel.shape]
        if row["type"] == "Dense":
            row["k"] = [int(s) for s in kernel.shape]
        out.append(row)
    return out


ARCH = {}
for inp in ("full", "half"):
    for head in ("flatten", "gap"):
        for w in (8, 16, 24, 32):
            m = build_model("cnn_half" if inp == "half" else "cnn_base", width=w, head=head)
            p = count_params(m)
            rows = layer_rows(m)
            assert sum(r["macs"] for r in rows) == count_macs(m)
            key = (inp, head, w)
            ARCH[f"{inp}|{head}|{w}"] = {
                "call": registry_call(key), "name": m.name, "tr": p["params_trainable"],
                "nt": p["params_non_trainable"], "macs": count_macs(m), "layers": rows,
                "id": TAGS.get(key), "label": label(key),
                "res": ({k: FIXED[key][k] for k in ("acc", "sd", "nj", "njsd", "cpu", "gpu")} if key in FIXED else None),
            }
            if key in FIXED:
                assert FIXED[key]["params"] == p["params_trainable"] and FIXED[key]["macs"] == count_macs(m), key
            keras.backend.clear_session()
mlp_model = build_model("mlp")
MLP_LAYERS = layer_rows(mlp_model)
assert count_params(mlp_model)["params_trainable"] == MLP["params"]

C1 = ARCH["full|flatten|16"]
c1_conv = sum(l["tr"] for l in C1["layers"] if l["type"] == "Conv2D")
c1_bn = sum(l["tr"] for l in C1["layers"] if l["type"] == "BatchNormalization")
c1_dense = sum(l["tr"] for l in C1["layers"] if l["type"] == "Dense")
assert c1_conv + c1_bn + c1_dense == C1["tr"]

# Receptive field along cnn_base (3x3 convs stride 1, 2x2 pools stride 2)
RF = []
rf, jump = 1, 1
conv_i = 0
for l in C1["layers"]:
    if l["type"] == "Conv2D":
        rf += 2 * jump
        conv_i += 1
        RF.append({"after": f"conv {conv_i}", "rf": rf, "shape": l["shape"]})
    elif l["type"] == "MaxPooling2D":
        rf += jump
        jump *= 2
        RF.append({"after": f"pool → {l['shape'][0]}×{l['shape'][1]}", "rf": rf, "shape": l["shape"]})

# ---------------------------------------------------------------- example images (training split only)
from PIL import Image  # noqa: E402

from p1.data import load_data, make_split  # noqa: E402

X, letters = load_data(ROOT / "student_dataset.npz")
split = make_split(letters)
Xtr, ytr = X[split.train], letters[split.train]


def png_uri(img):
    a = np.clip(np.round(255 * img), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def typical(c):
    imgs = Xtr[ytr == c]
    mean = imgs.mean(axis=0)
    i = int(np.argmin(((imgs - mean) ** 2).sum(axis=(1, 2))))
    return imgs[i], mean, len(imgs)


sample_a, _, _ = typical("a")
sym_err = float(np.abs(sample_a - np.roll(np.roll(sample_a[::-1, ::-1], 1, 0), 1, 1)).max())
_, mean_f, n_f = typical("f")
_, mean_k, n_k = typical("k")
IMG = {"a": png_uri(sample_a), "f": png_uri(mean_f / mean_f.max()), "k": png_uri(mean_k / mean_k.max())}

# ---------------------------------------------------------------- frontiers per cost
def frontier(cost):
    pts_ = sorted(FIXED.items(), key=lambda kv: (cost(kv[1]), -kv[1]["acc"]))
    out, best = [], -1
    for k, s in pts_:
        if s["acc"] > best:
            out.append(f"{k[0]}|{k[1]}|{k[2]}")
            best = s["acc"]
    return out


FRONT = {"params": frontier(lambda s: s["params"]), "cpu": frontier(lambda s: s["cpu"])}

# ---------------------------------------------------------------- HTML pieces
def stat(s):
    return f"{100 * s['acc']:.2f} ± {100 * s['sd']:.2f}%"


def stat_nj(s):
    return f"{100 * s['nj']:.2f} ± {100 * s['njsd']:.2f}%"


ORDER = [("full", "flatten", 16), ("full", "flatten", 8), ("full", "flatten", 24), ("full", "flatten", 32),
         ("full", "gap", 16), ("half", "flatten", 16), ("full", "gap", 8), ("half", "gap", 16),
         ("half", "flatten", 8), ("half", "gap", 8)]
ANCHOR = {"C1": "m-c1", "C2-w8": "s-width", "C2-w24": "s-width", "C2-w32": "s-width", "C3": "s-head",
          "C4": "s-input", "C2+C3": "s-factorial", "C4+C3": "s-factorial", "C4+C2": "s-factorial",
          "C4+C2+C3": "s-factorial"}


def index_table():
    best = max(FIXED.values(), key=lambda s: s["acc"])["acc"]
    rows = []
    maj = REF["majority"]
    rows.append(("R1", "#m-refs", "majority", "always the largest class", "—", "0 stored", "—",
                 f"{maj['cpu']:.2f}", pct(maj["acc"]), pct(maj["nj"]), ""))
    lr = REF["logreg_halfplane"]
    rows.append(("R2", "#m-refs", "logreg_halfplane", "logistic regression, 514 pixels", "—",
                 f"{num(lr['stored'])} stored", "—", f"{lr['cpu']:.0f}", pct(lr["acc"]), pct(lr["nj"]), ""))
    rows.append(("R3", "#m-refs", "svm_pca100", "PCA-100 + RBF-SVM (baseline to beat)", "—",
                 f"{num(SVM['stored'])} stored", "—", f"{SVM['cpu']:,.0f}", pct(SVM["acc"]), pct(SVM["nj"]), ""))
    rows.append(("M1", "#m-mlp", "mlp()", "dense network, no convolution", num(MLP["params"]), "",
                 num(MLP["macs"]), f"{MLP['cpu']:.0f}", stat(MLP), stat_nj(MLP), ""))
    for k in ORDER:
        s = FIXED[k]
        rows.append((TAGS[k], "#" + ANCHOR[TAGS[k]], registry_call(k), label(k), num(s["params"]), "",
                     num(s["macs"]), f"{s['cpu']:.0f}", stat(s), stat_nj(s), "best" if s["acc"] == best else ""))
    rows = [r[:8] + (r[8].replace("%", ""), r[9].replace("%", "")) + r[10:] for r in rows]
    body = []
    for (i, href, call, what, params, stored, macs, cpu, acc, nj, flag) in rows:
        p = params if params != "—" else stored
        body.append(
            f'<tr{" class=\"hi\"" if flag else ""}><td><a href="{href}">{esc(i)}</a></td>'
            f'<td class="left"><code>{esc(call)}</code><div class="what">{esc(what)}</div></td>'
            f"<td>{esc(p)}</td><td>{esc(macs)}</td><td>{esc(cpu)}</td><td>{esc(acc)}</td><td>{esc(nj)}</td></tr>")
    return "\n".join(body)


EXPLAIN_C1 = {  # (what it does, why it is there), keyed by position in C1's layer list
    0: ("The 32×32 image arrives exactly as the evaluation passes it in, values 0–1, no scaling.",
        "The model contract: <code>predict_fn</code> gets raw images, so any adaptation must happen inside the model."),
    1: ("Adds a channel axis: 32×32 becomes 32×32×1 (one grey channel).",
        "<a class=\"t\" href=\"#g-conv\">Conv2D</a> expects height × width × channels."),
    2: ("16 <a class=\"t\" href=\"#g-filter\">filters</a> of 3×3 slide over every pixel; each writes one number per position, so 16 <a class=\"t\" href=\"#g-fmap\">feature maps</a>. <a class=\"t\" href=\"#g-pad\">\"Same\" padding</a> keeps 32×32.",
        "Detects tiny local patterns (an edge of a ring, a bright dot) at full resolution. No <a class=\"t\" href=\"#g-bias\">bias</a>: BatchNorm's β, right after, would cancel it."),
    3: ("<a class=\"t\" href=\"#g-bn\">BatchNorm</a>: rescales each of the 16 maps to a steady mean and spread, then applies a learned scale γ and shift β.",
        "Keeps the numbers in a well-behaved range, so training is faster and less sensitive to the learning rate."),
    4: ("<a class=\"t\" href=\"#g-relu\">ReLU</a>: negative values become 0, positive ones pass unchanged.",
        "The non-linearity. Without it, stacked convolutions would collapse into one big linear filter."),
    5: ("16 → 16 filters of 3×3, still at 32×32.",
        "A second convolution before any pooling: each output now sees a 5×5 patch. The fine rings near the centre are only a few pixels apart, so pooling earlier would blur them together."),
    8: ("<a class=\"t\" href=\"#g-pool\">Max pooling</a> 2×2: keeps the largest of each 2×2 block, so 32×32 → 16×16.",
        "Quarter of the positions, so the next layers cost less, and each later filter covers twice the distance."),
    9: ("32 filters, each looking at all 16 maps through a 3×3 window.", "Combines stage-1 patterns into larger ones."),
    12: ("32 → 32 filters.", "A second convolution in the stage widens the view again (14×14 pixels of the input)."),
    15: ("Pooling: 16×16 → 8×8.", ""),
    16: ("64 filters, one convolution only.", "By now each output sees 24×24 input pixels: whole rings and spokes."),
    19: ("Pooling: 8×8 → 4×4. Each of the 16 cells now summarises a 28×28 window of the input.", ""),
    20: ("<a class=\"t\" href=\"#g-flatten\">Flatten</a>: lines up 4×4×64 into 1,024 numbers, each with a fixed slot.",
        "Keeps <em>where</em> each feature sits. In a spectrum, position means frequency and orientation, so place is information."),
    21: ("<a class=\"t\" href=\"#g-dropout\">Dropout</a> 0.3: during training, each step zeroes a random 30% of the 1,024 numbers. At prediction time it does nothing.",
        "Stops the classifier leaning on a few features; a cheap regulariser (no data augmentation is used)."),
    22: ("<a class=\"t\" href=\"#g-dense\">Dense</a> layer + <a class=\"t\" href=\"#g-softmax\">softmax</a>: 9 weighted sums of the 1,024 numbers (plus a bias each), turned into 9 probabilities that add up to 1.",
        "One score per letter. The predicted letter is the most probable one."),
}


def shape_str(shape):
    return "×".join(str(s) for s in shape)


def layer_name(l):
    t = l["type"]
    if t == "Conv2D":
        return f"Conv2D 3×3, {l['k'][3]} filters"
    if t == "Dense":
        return f"Dense {l['k'][1]}" + (", softmax" if l["k"][1] == 9 else "")
    return {"InputLayer": "Input", "BatchNormalization": "BatchNorm", "MaxPooling2D": "MaxPool 2×2",
            "GlobalAveragePooling2D": "GlobalAveragePooling2D", "Cropping2D": "Cropping2D"}.get(t, t)


def param_formula(l, prev_c):
    if l["type"] == "Conv2D":
        return f"3·3·{l['k'][2]}·{l['k'][3]}"
    if l["type"] == "BatchNormalization":
        return f"2·{l['shape'][-1]}"
    if l["type"] == "Dense":
        return f"{l['k'][0]}·{l['k'][1]} + {l['k'][1]}"
    return ""


def c1_table():
    out = []
    stage = 0
    for i, l in enumerate(C1["layers"]):
        what, why = EXPLAIN_C1.get(i, ("", ""))
        if l["type"] == "ReLU" and i not in EXPLAIN_C1:
            continue  # merged into the BatchNorm row above
        minor = l["type"] == "BatchNormalization" and i not in EXPLAIN_C1
        if minor:
            what = "As above: normalise each channel, then ReLU."
        tr = f"{num(l['tr'])}" if l["tr"] else "0"
        if l["nt"]:
            tr += f'<div class="what">+{l["nt"]} fixed</div>'
        formula = param_formula(l, None) if l["type"] != "BatchNormalization" else ""
        macs = num(l["macs"]) if l["macs"] else "—"
        cls = ""
        if l["type"] == "MaxPooling2D":
            stage += 1
            cls = ' class="stage-end"'
        if minor:
            cls = ' class="minor"'
        name = "BatchNorm → ReLU" if minor else layer_name(l)
        out.append(
            f"<tr{cls}><td class=\"left\">{esc(name) if minor else '<b>' + esc(name) + '</b>'}</td><td>{shape_str(l['shape'])}</td>"
            f"<td data-l=\"params\">{tr}{f'<div class=\"what\">{formula}</div>' if formula and l['tr'] else ''}</td><td data-l=\"MACs\">{macs}</td>"
            f"<td class=\"left prose\">{what}{(' <span class=\"why\">' + why + '</span>') if why else ''}</td></tr>")
    out.append(f'<tr class="total"><td class="left"><b>Total</b></td><td></td><td data-l="params"><b>{num(C1["tr"])}</b>'
               f'<div class="what">+{C1["nt"]} fixed</div></td><td data-l="MACs"><b>{num(C1["macs"])}</b></td>'
               f'<td class="left prose">Convolutions {num(c1_conv)} ({pct(c1_conv / C1["tr"], 0)}), BatchNorm γ/β {c1_bn}, '
               f'dense {num(c1_dense)} ({pct(c1_dense / C1["tr"], 0)}).</td></tr>')
    return "\n".join(out)


def width_table():
    rows = []
    for w in (8, 16, 24, 32):
        a = ARCH[f"full|flatten|{w}"]
        conv = sum(l["tr"] for l in a["layers"] if l["type"] == "Conv2D")
        bn = sum(l["tr"] for l in a["layers"] if l["type"] == "BatchNormalization")
        dense = sum(l["tr"] for l in a["layers"] if l["type"] == "Dense")
        gap = ARCH[f"full|gap|{w}"]["tr"]
        s = FIXED[("full", "flatten", w)]
        rows.append(f"<tr{' class=\"hi\"' if w == 16 else ''}><td class=\"left\">w = {w}</td><td>{w} / {2 * w} / {4 * w}</td>"
                    f"<td>{num(conv)}</td><td>{bn}</td><td>{num(dense)}</td><td><b>{num(a['tr'])}</b></td>"
                    f"<td>{num(gap)}</td><td>{mega(a['macs'])}</td><td>{s['cpu']:.0f}</td><td>{stat(s)}</td><td>{stat_nj(s)}</td></tr>")
    return "\n".join(rows)


def factorial_table():
    rows = []
    for k in sorted(FIXED, key=lambda k: -FIXED[k]["acc"]):
        if k[2] not in (8, 16):
            continue
        s = FIXED[k]
        seeds = " / ".join(f"{100 * s['per_seed'][sd]:.2f}" for sd in (19, 20, 21))
        rows.append(f"<tr><td class=\"left\"><a href=\"#{ANCHOR[TAGS[k]]}\">{TAGS[k]}</a></td><td class=\"left\">{esc(label(k))}</td>"
                    f"<td class=\"left\"><code>{esc(registry_call(k))}</code></td><td>{num(s['params'])}</td>"
                    f"<td>{mega(s['macs'])}</td><td>{s['cpu']:.0f}</td><td>{stat(s)}</td><td>{seeds}</td><td>{stat_nj(s)}</td></tr>")
    return "\n".join(rows)


def first_table():
    rows = []
    for x in FIRST:
        rows.append(f"<tr{' class=\"hi\"' if x['id'] == 'C2-w32' else ''}><td class=\"left\">{esc(x['id'])}</td><td class=\"left\">{esc(x['label'])}</td><td>{x['seed']}</td>"
                    f"<td>{x['stopped']}</td><td>{x['restored']}</td><td>{pct(x['kept'])}</td>"
                    f"<td>{pct(x['best'])} <span class=\"what\">(ep {x['best_ep']})</span></td><td>{x['lost']:.2f}</td></tr>")
    return "\n".join(rows)


def fk_table():
    rows = []
    items = [(TAGS[k], label(k), FIXED[k]) for k in sorted(FIXED, key=lambda k: -FIXED[k]["acc"])]
    items.append(("M1", "mlp", MLP))
    for i, lab, s in items:
        rows.append(f"<tr><td class=\"left\">{esc(i)}</td><td class=\"left\">{esc(lab)}</td><td>{pct(s['acc'])}</td>"
                    f"<td>{s['errs']:,}</td><td>{s['fk']}</td><td><b>{pct(s['fk'] / s['errs'], 0)}</b></td>"
                    f"<td>{pct(s['recall']['f'], 1)}</td><td>{pct(s['recall']['k'], 1)}</td></tr>")
    return "\n".join(rows)


def pilot_table():
    rows = []
    for p in PILOT:
        rows.append(f"<tr><td class=\"left\">w = {p['w']}</td><td>{p['epochs']}</td><td>{pct(p['acc'])}</td>"
                    f"<td>{pct(p['best'])}</td><td>{p['train_s']:.0f} s</td></tr>")
    return "\n".join(rows)


def rf_table():
    return "\n".join(f"<tr><td class=\"left\">{esc(x['after'])}</td><td>{shape_str(x['shape'])}</td><td>{x['rf']}×{x['rf']}</td></tr>" for x in RF)


def mlp_table():
    rows = []
    for l in MLP_LAYERS:
        rows.append(f"<tr><td class=\"left\">{esc(layer_name(l))}</td><td>{shape_str(l['shape'])}</td>"
                    f"<td>{num(l['tr'])}{f' <span class=\"what\">+{l['nt']} fixed</span>' if l['nt'] else ''}</td>"
                    f"<td>{num(l['macs']) if l['macs'] else '—'}</td></tr>")
    return "\n".join(rows)


# ---------------------------------------------------------------- text values
F = FIXED
c1, c3, c4 = F[("full", "flatten", 16)], F[("full", "gap", 16)], F[("half", "flatten", 16)]
w8, w24, w32 = F[("full", "flatten", 8)], F[("full", "flatten", 24)], F[("full", "flatten", 32)]
tiny = F[("half", "gap", 8)]
best_key = max(F, key=lambda k: F[k]["acc"])
fk_counts = [F[k]["fk"] for k in F]
w32_es_first = next(x for x in FIRST if x["id"] == "C2-w32")
half_dense = ARCH["half|flatten|16"]["layers"][-1]["tr"]
c1_dense_full = C1["layers"][-1]["tr"]
gap_dense = ARCH["full|gap|16"]["layers"][-1]["tr"]
c1_conv_macs = [l["macs"] for l in C1["layers"] if l["type"] == "Conv2D"]
fk_w16_32 = [F[k]["fk"] / F[k]["errs"] for k in F if k[2] >= 16]
fk_w8 = [F[k]["fk"] / F[k]["errs"] for k in F if k[2] == 8]

T = {
    "ceiling": pct(CEIL, 1), "junk_share": pct(JUNK, 1), "n_val_junk": num(N_VAL_JUNK),
    "n_train": num(N_TRAIN + N_REMOVED), "n_used": num(N_TRAIN), "n_removed": num(N_REMOVED), "n_val": num(N_VAL),
    "svm_acc": pct(SVM["acc"], 1), "svm_nj": pct(SVM["nj"], 1), "svm_stored": num(SVM["stored"]),
    "svm_cpu": f"{SVM['cpu'] / 1000:.1f} s", "lr_acc": pct(REF["logreg_halfplane"]["acc"], 1),
    "lr_nj": pct(REF["logreg_halfplane"]["nj"], 1), "lr_stored": num(REF["logreg_halfplane"]["stored"]),
    "lr_cpu": f"{REF['logreg_halfplane']['cpu']:.0f} ms", "maj_acc": pct(REF["majority"]["acc"], 1),
    "c1_acc": stat(c1), "c1_nj": stat_nj(c1), "c1_params": num(c1["params"]), "c1_nt": str(c1["nontrain"]),
    "c1_macs": num(c1["macs"]), "c1_macs_m": mega(c1["macs"]), "c1_cpu": f"{c1['cpu']:.0f} ms",
    "c1_gpu": f"{c1['gpu']:.0f} ms", "c1_conv": num(c1_conv), "c1_bn": str(c1_bn), "c1_dense": num(c1_dense),
    "c1_cpu_per_img": f"{c1['cpu'] / N_VAL * 1000:.0f} µs",
    "c1_conv_big": num(max(c1_conv_macs)), "c1_conv_big_share": pct(2 * max(c1_conv_macs) / c1["macs"], 0),
    "c1_first_sd": f"{100 * C1_FIRST_SD:.2f}", "c1_fixed_sd": f"{100 * c1['sd']:.2f}",
    "c1_first_mean": pct(C1_FIRST_MEAN),
    "c3_acc": stat(c3), "c3_nj": stat_nj(c3), "c3_params": num(c3["params"]), "c3_cpu": f"{c3['cpu']:.0f} ms",
    "c4_acc": stat(c4), "c4_nj": stat_nj(c4), "c4_params": num(c4["params"]), "c4_macs": num(c4["macs"]),
    "c4_cpu": f"{c4['cpu']:.0f} ms",
    "w8_acc": stat(w8), "w8_params": num(w8["params"]), "w8_cpu": f"{w8['cpu']:.0f} ms",
    "w24_acc": stat(w24), "w24_params": num(w24["params"]), "w24_cpu": f"{w24['cpu']:.0f} ms",
    "w32_acc": stat(w32), "w32_nj": stat_nj(w32), "w32_params": num(w32["params"]), "w32_cpu": f"{w32['cpu']:.0f} ms",
    "w32_macs_m": mega(w32["macs"]), "w32_over_svm": f"{100 * (w32['acc'] - SVM['acc']):.1f}",
    "w32_gap_to_ceiling": f"{100 * (CEIL - w32['acc']):.1f}",
    "tiny_acc": stat(tiny), "tiny_params": num(tiny["params"]), "tiny_cpu": f"{tiny['cpu']:.0f} ms",
    "tiny_over_svm": f"{100 * (tiny['acc'] - SVM['acc']):.1f}",
    "tiny_stored_x": f"{SVM['stored'] / tiny['params']:.0f}", "tiny_cpu_x": f"{SVM['cpu'] / tiny['cpu']:.0f}",
    "mlp_acc": stat(MLP), "mlp_nj": stat_nj(MLP), "mlp_params": num(MLP["params"]), "mlp_macs": num(MLP["macs"]),
    "mlp_cpu": f"{MLP['cpu']:.0f} ms", "mlp_below_svm": f"{100 * (SVM['acc'] - MLP['acc']):.1f}",
    "mlp_below_c1": f"{100 * (c1['acc'] - MLP['acc']):.1f}",
    "gap_d": pts(EFF["gap"]["mean"]), "gap_lo": pts(EFF["gap"]["lo"]), "gap_hi": pts(EFF["gap"]["hi"]),
    "gap_params_x": f"{EFF['gap']['params']:.2f}", "gap_params_pct": f"{100 * (1 - EFF['gap']['params']):.0f}",
    "gap_cpu_x": f"{EFF['gap']['cpu']:.2f}", "gap_c1_saving": num(c1["params"] - c3["params"]),
    "gap_c1_pct": f"{100 * (1 - c3['params'] / c1['params']):.1f}",
    "half_d": pts(EFF["half"]["mean"]), "half_lo": pts(EFF["half"]["lo"]), "half_hi": pts(EFF["half"]["hi"]),
    "half_cpu_x": f"{EFF['half']['cpu']:.2f}", "half_params_x": f"{EFF['half']['params']:.2f}",
    "half_macs_x": f"{EFF['half']['macs']:.2f}",
    "w8_d": pts(EFF["w8"]["mean"]), "w8_lo": pts(EFF["w8"]["lo"]), "w8_hi": pts(EFF["w8"]["hi"]),
    "w8_params_x": f"{EFF['w8']['params']:.2f}", "w8_cpu_x": f"{EFF['w8']['cpu']:.2f}", "w8_macs_x": f"{EFF['w8']['macs']:.2f}",
    "half_dense": num(half_dense), "c1_dense_full": num(c1_dense_full), "gap_dense": num(gap_dense),
    "half_saving": num(c1["params"] - c4["params"]),
    "es_w32_kept": pct(w32_es_first["kept"], 1), "es_w32_best": pct(w32_es_first["best"], 1),
    "es_w32_restored": str(w32_es_first["restored"]), "es_w32_stopped": str(w32_es_first["stopped"]),
    "es_w32_cos": pct(CURVES["cos"][-1], 1), "max_lost": f"{FIRST[0]['lost']:.1f}",
    "pilot_gain": f"{min(100 * (p100['acc'] - p60['acc']) for p60, p100 in zip(PILOT[0::2], PILOT[1::2])):.1f}–"
                  f"{max(100 * (p100['acc'] - p60['acc']) for p60, p100 in zip(PILOT[0::2], PILOT[1::2])):.1f}",
    "pilot_time": " and ".join(f"+{100 * (b['train_s'] / a['train_s'] - 1):.0f}% (w{a['w']})" for a, b in zip(PILOT[0::2], PILOT[1::2])),
    "pilot_gap": f"{max(100 * (p['best'] - p['acc']) for p in PILOT if p['epochs'] == 60):.2f}",
    "width_steps": "; ".join(
        f"w{a} → w{b}: {pts(100 * (F[('full', 'flatten', b)]['acc'] - F[('full', 'flatten', a)]['acc']))} points for "
        f"×{F[('full', 'flatten', b)]['cpu'] / F[('full', 'flatten', a)]['cpu']:.1f} CPU time and "
        f"×{F[('full', 'flatten', b)]['params'] / F[('full', 'flatten', a)]['params']:.1f} parameters"
        for a, b in ((8, 16), (16, 24), (24, 32))),
    "c1_train_final": pct(CURVES["c1_train"][-1], 1), "w32_train_final": pct(CURVES["cos_train"][-1], 2),
    "fk_w16_32": prange(fk_w16_32), "fk_w8": prange(fk_w8),
    "fk_min": str(min(fk_counts)), "fk_max": str(max(fk_counts)),
    "w32_errs": f"{w32['errs']:,}", "w8_errs": f"{w8['errs']:,}", "w32_fk": str(w32["fk"]), "w8_fk": str(w8["fk"]),
    "best_label": label(best_key), "n_f": num(n_f), "n_k": num(n_k),
    "cpu_name": ENV["cpu"], "tf": ENV["tensorflow"], "keras": ENV["keras"],
    "sym_err": f"{sym_err:.0e}",
    "steps_per_epoch": str(math.ceil(N_TRAIN / 128)), "total_steps": num(60 * math.ceil(N_TRAIN / 128)),
    # tables
    "index_rows": index_table(), "c1_rows": c1_table(), "width_rows": width_table(),
    "factorial_rows": factorial_table(), "first_rows": first_table(), "fk_rows": fk_table(),
    "pilot_rows": pilot_table(), "rf_rows": rf_table(), "mlp_rows": mlp_table(),
    "img_a": IMG["a"], "img_f": IMG["f"], "img_k": IMG["k"],
}

DATA = {
    "arch": ARCH, "mlp": {**{k: MLP[k] for k in ("acc", "sd", "nj", "params", "macs", "cpu")}},
    "fixed": {f"{k[0]}|{k[1]}|{k[2]}": {**{x: v for x, v in s.items() if x not in ("recall",)}, "id": TAGS[k],
                                         "label": label(k), "call": registry_call(k)} for k, s in FIXED.items()},
    "svm": {"acc": SVM["acc"], "cpu": SVM["cpu"]}, "ceiling": CEIL,
    "eff": {k: {x: v for x, v in e.items()} for k, e in EFF.items()},
    "sweep": SWEEP, "curves": CURVES, "front": FRONT, "rf": RF, "img_a": IMG["a"],
}

template = (HERE / "template.html").read_text()
marker = "/*__DATA__*/null"
assert template.count(marker) == 1
page = template.replace(marker, json.dumps(DATA, separators=(",", ":")).replace("</", "<\\/"))


def fill(m):
    key = m.group(1)
    if key not in T:
        raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
    return T[key]


page = re.sub(r"\{\{(\w+)\}\}", fill, page)
assert "{{" not in page
out = HERE / "models_explained.html"
out.write_text(page)
print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")
print("check:", {k: T[k] for k in ("c1_acc", "gap_d", "gap_lo", "gap_hi", "half_d", "half_lo", "half_hi",
                                    "w8_d", "w8_lo", "w8_hi", "es_w32_kept", "es_w32_best", "fk_w16_32", "fk_w8")})
