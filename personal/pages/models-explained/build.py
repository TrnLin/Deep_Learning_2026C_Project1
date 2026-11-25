"""Build models_explained.html: every number is computed here from the code and the results log.

Run (CPU only, trains nothing, writes only into this folder):
    cd personal/pages/models-explained && ../../../.venv/bin/python3 build.py

Sources (read-only):
* the p1 package and results/runs.jsonl of the project checkout that holds this folder
  (override with P1_ROOT=<folder holding student_dataset.npz>);
* runs/<run_id>/history.json, looked up in that checkout and in every git worktree of it (run folders are
  git-ignored, so they stay in the checkout where the run was trained);
* side_results/*.json: two augmentation runs (seed 19) that the "Dataset augmentation" thread wrote outside
  runs.jsonl, copied here so the page does not depend on that worktree.

The catalogue below lists every configuration the page shows. Runs under the current protocol that no
catalogue entry matches are printed as a warning, so new experiments are not silently left out.
"""

import base64
import html
import io
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: never touch the GPUs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("P1_ROOT", HERE.parents[2]))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from p1.config import CLASSES  # noqa: E402

RUNS = [json.loads(line) for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines() if line.strip()]
FK = (CLASSES.index("f"), CLASSES.index("k"))
CLASSICAL = ("majority", "logreg_halfplane", "svm_pca100")


def checkouts():
    out = subprocess.run(["git", "-C", str(ROOT), "worktree", "list", "--porcelain"], capture_output=True,
                         text=True, check=True).stdout
    roots = [Path(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("worktree ")]
    return [ROOT] + [r for r in roots if r.resolve() != ROOT.resolve()]


RUN_DIR = {}
for _checkout in checkouts():
    if (_checkout / "runs").is_dir():
        for _d in (_checkout / "runs").iterdir():
            if (_d / "history.json").exists():
                RUN_DIR.setdefault(_d.name, _d)


def history(r):
    return json.loads((RUN_DIR[r["run_id"]] / "history.json").read_text())


# ---------------------------------------------------------------- formatting
def num(n):
    return f"{int(round(n)):,}"


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def pts(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def mega(n):
    return f"{n / 1e6:.2f} M"


def prange(v):
    lo, hi = round(100 * min(v)), round(100 * max(v))
    return f"{lo}%" if lo == hi else f"{lo}–{hi}%"


def esc(s):
    return html.escape(str(s), quote=True)


def macs_str(n):
    return f"{n / 1e9:.2f} G" if n >= 1e9 else mega(n)


def acc_cell(s, key="acc"):
    sd = s["sd"] if key == "acc" else s["njsd"]
    out = f"{100 * s[key]:.2f}"
    return out + (f'<div class="what">± {100 * sd:.2f}</div>' if sd is not None else "")


def params_cell(s):
    out = num(s["params"])
    if s["total"] - s["params"] > 0.2 * s["params"]:  # frozen weights, not just BatchNorm statistics
        out += f'<div class="what">of {num(s["total"])} in the model</div>'
    return out


def secs(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def ms_cell(s):
    if s["cpu"] is None:
        return '—<div class="what">not timed</div>'
    out = f"{s['cpu']:,.0f}"
    if s["cpu_batch"] != 1024:
        out += f'<div class="what">batch {s["cpu_batch"]}</div>'
    return out


# ---------------------------------------------------------------- the catalogue
FT = {"after": 20, "learning_rate": 1e-4}
PRETRAINED = ("mobilenetv3s", "efficientnetb0", "resnet50")
CAT = {}  # id -> config (insertion order = page order)
SECTIONS = {
    "t1": "Tier 1: the reference CNN, three knobs, and the no-convolution check",
    "t2": "Tier 2: other architecture families",
    "pre": "Tier 2: ImageNet-pretrained backbones",
    "ref": "After tier 2: refinements of the leading models",
}


def call(model, args):
    parts = []
    for k, v in args.items():
        if isinstance(v, str):
            parts.append(f'{k}="{v}"')
        elif isinstance(v, (list, tuple)):
            parts.append(f"{k}=({', '.join(map(str, v))})")
        else:
            parts.append(f"{k}={v}")
    return f"{model}({', '.join(parts)})"


def cfg(cid, model, args=None, *, sec, group, label, short, anchor, ls=0.0, ft=None, sc=0, key=None, seeds=3):
    args = args or {}
    recipe = []
    if model in PRETRAINED:
        recipe.append("head 20 epochs, then fine-tuned" if ft else "frozen backbone, head only")
    if sc:
        recipe.append(f"SupCon {sc} epochs + head {100 - sc}")
    if ls:
        recipe.append(f"label smoothing {ls}")
    CAT[cid] = {"id": cid, "model": model, "args": args, "ls": ls, "ft": ft, "sc": sc, "sec": sec, "group": group,
                "label": label, "short": short, "anchor": anchor, "key": key, "seeds": seeds,
                "call": call(model, args), "recipe": ", ".join(recipe)}


# Tier 1 (key = input, head, width: the coordinates of the 2x2x2 factorial and the explorer)
cfg("M1", "mlp", sec="t1", group="mlp", label="dense network, no convolution", short="MLP", anchor="m-mlp")
cfg("C1", "cnn_base", sec="t1", group="plain", label="full · Flatten · w16", short="C1", anchor="m-c1",
    key=("full", "flatten", 16))
for _w in (8, 24, 32, 40):
    cfg(f"C2-w{_w}", "cnn_base", {"width": _w}, sec="t1", group="plain", label=f"full · Flatten · w{_w}",
        short=f"w{_w}", anchor="s-width", key=("full", "flatten", _w))
cfg("C3", "cnn_base", {"head": "gap"}, sec="t1", group="plain", label="full · GAP · w16", short="GAP",
    anchor="s-head", key=("full", "gap", 16))
cfg("C4", "cnn_half", sec="t1", group="plain", label="half · Flatten · w16", short="half", anchor="s-input",
    key=("half", "flatten", 16))
cfg("C2+C3", "cnn_base", {"width": 8, "head": "gap"}, sec="t1", group="plain", label="full · GAP · w8",
    short="GAP w8", anchor="s-factorial", key=("full", "gap", 8))
cfg("C4+C3", "cnn_half", {"head": "gap"}, sec="t1", group="plain", label="half · GAP · w16", short="half GAP",
    anchor="s-factorial", key=("half", "gap", 16))
cfg("C4+C2", "cnn_half", {"width": 8}, sec="t1", group="plain", label="half · Flatten · w8", short="half w8",
    anchor="s-factorial", key=("half", "flatten", 8))
cfg("C4+C2+C3", "cnn_half", {"width": 8, "head": "gap"}, sec="t1", group="plain", label="half · GAP · w8",
    short="half GAP w8", anchor="s-factorial", key=("half", "gap", 8))
# Tier 2: own architectures
cfg("C5", "cnn_sep", sec="t2", group="other", label="separable · Flatten · w16", short="sep", anchor="m-c5")
cfg("C5+C3", "cnn_sep", {"head": "gap"}, sec="t2", group="other", label="separable · GAP · w16", short="sep GAP",
    anchor="m-c5")
cfg("C5+C2", "cnn_sep", {"width": 32}, sec="t2", group="other", label="separable · Flatten · w32",
    short="sep w32", anchor="m-c5")
cfg("C8", "cnn_dilated", sec="t2", group="other", label="dilated · Flatten · w16", short="dilated", anchor="m-c8")
cfg("C8+C3", "cnn_dilated", {"head": "gap"}, sec="t2", group="other", label="dilated · GAP · w16",
    short="dilated GAP", anchor="m-c8")
cfg("C6-14", "resnet_small", sec="t2", group="other", label="ResNet-14 · GAP · w16", short="ResNet-14",
    anchor="m-c6")
cfg("C6-20", "resnet_small", {"blocks_per_stage": [3, 3, 3]}, sec="t2", group="other",
    label="ResNet-20 · GAP · w16", short="ResNet-20", anchor="m-c6")
cfg("C7", "mini_xception", sec="t2", group="other", label="mini-Xception · GAP · w32", short="Xception",
    anchor="m-c7")
cfg("C7-w16", "mini_xception", {"width": 16}, sec="t2", group="other", label="mini-Xception · GAP · w16",
    short="Xception w16", anchor="m-c7")
# Tier 2: pretrained
cfg("P1-frozen", "mobilenetv3s", sec="pre", group="pre", label="MobileNetV3-Small at 96×96", short="P1 frozen",
    anchor="m-pre")
cfg("P1", "mobilenetv3s", ft=FT, sec="pre", group="pre", label="MobileNetV3-Small at 96×96", short="P1",
    anchor="m-pre")
cfg("P2-frozen", "efficientnetb0", sec="pre", group="pre", label="EfficientNet-B0 at 96×96", short="P2 frozen",
    anchor="m-pre")
cfg("P2", "efficientnetb0", ft=FT, sec="pre", group="pre", label="EfficientNet-B0 at 96×96", short="P2",
    anchor="m-pre")
cfg("P3", "resnet50", ft=FT, sec="pre", group="pre", label="ResNet50 at 96×96", short="P3", anchor="m-pre")
cfg("P3-224", "resnet50", {"size": 224}, ft=FT, sec="pre", group="pre", label="ResNet50 at 224×224",
    short="P3 224", anchor="m-pre224", seeds=1)
# Refinements
for _w in (24, 32, 40):
    cfg(f"C2-w{_w}+LS", "cnn_base", {"width": _w}, ls=0.05, sec="ref", group="plain",
        label=f"full · Flatten · w{_w}", short=f"w{_w}+LS", anchor="m-ls")
cfg("F1", "cnn_center", {"width": 32}, sec="ref", group="other", label="w32 + central-patch branch",
    short="center", anchor="m-f1")
cfg("F1+LS", "cnn_center", {"width": 32}, ls=0.05, sec="ref", group="other", label="w32 + central-patch branch",
    short="center+LS", anchor="m-f1")
cfg("F2+LS", "cnn_rings", {"width": 32}, ls=0.05, sec="ref", group="other", label="w32 + ring-mean profile",
    short="rings+LS", anchor="m-f2")
cfg("P2+LS", "efficientnetb0", ft=FT, ls=0.05, sec="ref", group="pre", label="EfficientNet-B0 at 96×96",
    short="P2+LS", anchor="m-ls")
cfg("P3+LS", "resnet50", ft=FT, ls=0.05, sec="ref", group="pre", label="ResNet50 at 96×96", short="P3+LS",
    anchor="m-ls")
cfg("P3-224+LS", "resnet50", {"size": 224}, ft=FT, ls=0.05, sec="ref", group="pre", label="ResNet50 at 224×224",
    short="P3 224+LS", anchor="m-pre224", seeds=1)
cfg("T1", "cnn_base", {"width": 32}, sc=80, sec="ref", group="plain", label="w32, supervised contrastive",
    short="SupCon", anchor="m-t1", seeds=1)
cfg("T1+LS", "cnn_base", {"width": 32}, sc=80, ls=0.05, sec="ref", group="plain", label="w32, supervised contrastive",
    short="SupCon+LS", anchor="m-t1", seeds=1)


def matches(r, c):
    return (r["model"] == c["model"] and r["model_args"] == c["args"] and r.get("schedule") == "cosine"
            and r["epochs"] == 100 and (r.get("label_smoothing") or 0) == c["ls"] and r.get("fine_tune") == c["ft"]
            and (r.get("supcon_epochs") or 0) == c["sc"])


RUNS_OF = {cid: [r for r in RUNS if matches(r, c)] for cid, c in CAT.items()}
for cid, rs in RUNS_OF.items():
    seeds = [int(r["seed"]) for r in rs]
    assert len(seeds) == len(set(seeds)) == CAT[cid]["seeds"], (cid, seeds)
_listed = {r["run_id"] for rs in RUNS_OF.values() for r in rs}
_unlisted = [r for r in RUNS if r.get("schedule") == "cosine" and r["epochs"] == 100 and r["run_id"] not in _listed]
if _unlisted:
    print("WARNING: runs under the current protocol that the page does not show:")
    for r in _unlisted:
        print("   ", r["run_id"], r["model"], r["model_args"], "seed", r["seed"])


# ---------------------------------------------------------------- summaries
def fk_counts(confusions):
    cm = sum(np.array(c) for c in confusions)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    fk = int(off[FK[0], FK[1]] + off[FK[1], FK[0]])
    recall = cm.diagonal() / cm.sum(axis=1)
    return fk, int(off.sum()), {c: float(v) for c, v in zip(CLASSES, recall)}, cm


def summarise(rs):
    n = len(rs)
    a = np.array([r["val"]["acc_all"] for r in rs])
    nj = np.array([r["val"]["acc_nonjunk"] for r in rs])
    fk, errs, recall, cm = fk_counts([r["val"]["confusion_nonjunk"] for r in rs])
    cpu = [r["timing_cpu"]["total_ms_median"] for r in rs if r.get("timing_cpu")]
    gpu = [r["timing_gpu"]["total_ms_median"] for r in rs if r.get("timing_gpu")]
    hs = [history(r) for r in rs]
    r0 = rs[0]
    return {
        "n": n, "seeds": sorted(int(r["seed"]) for r in rs),
        "acc": float(a.mean()), "sd": float(a.std(ddof=1)) if n > 1 else None,
        "nj": float(nj.mean()), "njsd": float(nj.std(ddof=1)) if n > 1 else None,
        "per_seed": {int(r["seed"]): float(r["val"]["acc_all"]) for r in rs},
        "params": int(r0["params_trainable"]), "total": int(r0["params_total"]),
        "nontrain": int(r0["params_non_trainable"]), "macs": int(r0["macs"]),
        "cpu": float(np.median(cpu)) if cpu else None,
        "cpu_batch": rs[[bool(r.get("timing_cpu")) for r in rs].index(True)]["timing_cpu"]["batch_size"] if cpu else None,
        "gpu": float(np.median(gpu)) if gpu else None,
        "fk": fk / n, "errs": errs / n, "recall": recall, "a_fk": int(cm[FK[0], FK[1]]) / n, "k_af": int(cm[FK[1], FK[0]]) / n,
        "train_final": float(np.mean([h["accuracy"][-1] for h in hs])),
        "vloss_final": float(np.mean([h["val_loss"][-1] for h in hs])),
        "vloss_min_ep": float(np.median([int(np.argmin(h["val_loss"])) + 1 for h in hs])),
        "train_min": float(np.mean([r["train_seconds"] for r in rs])) / 60,
    }


S = {cid: summarise(rs) for cid, rs in RUNS_OF.items()}
for cid, s in S.items():
    s.update({k: CAT[cid][k] for k in ("id", "label", "short", "call", "recipe", "group", "sec", "anchor")})
    s["ls"] = bool(CAT[cid]["ls"])

# Side results: two seed-19 augmentation runs outside runs.jsonl (same split, width 32, smoothing 0.05)
SIDE = {}
for cid, fname, label in (("T2", "20261118-165310_cnn_base_gamma_fixed_s19.json", "w32+LS, gamma augmentation"),
                          ("T3", "20261118-173749_cnn_base_supcon_s19.json", "w32+LS, SupCon on gamma views")):
    d = json.loads((HERE / "side_results" / fname).read_text())
    assert d["split"] == RUNS_OF["C2-w32+LS"][0]["split"] and d["seed"] == 19
    assert d["baseline"] in {r["run_id"] for r in RUNS_OF["C2-w32+LS"]}
    fk, errs, recall, cm = fk_counts([d["val"]["confusion_nonjunk"]])
    SIDE[cid] = {"id": cid, "label": label, "acc": d["val"]["acc_all"], "nj": d["val"]["acc_nonjunk"], "n": 1,
                 "per_seed": {19: d["val"]["acc_all"]}, "fk": fk, "errs": errs, "recall": recall,
                 "a_fk": int(cm[FK[0], FK[1]]), "k_af": int(cm[FK[1], FK[0]]), "raw": d}
GAMMA, SUPG = SIDE["T2"]["raw"], SIDE["T3"]["raw"]

ACC_OF = {cid: {int(r["seed"]): r["val"]["acc_all"] for r in rs} for cid, rs in RUNS_OF.items()}
ACC_OF.update({cid: s["per_seed"] for cid, s in SIDE.items()})


def paired(pairs):
    """Differences in accuracy (points), paired by seed, pooled over (a, b) configuration pairs."""
    d = []
    for a, b in pairs:
        A, B = ACC_OF[a], ACC_OF[b]
        d += [100 * (A[s] - B[s]) for s in sorted(set(A) & set(B))]
    d = np.array(d)
    out = {"n": len(d), "mean": float(d.mean()), "diffs": [float(x) for x in d], "lo": None, "hi": None}
    if len(d) > 1:
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        out["lo"], out["hi"] = float(lo), float(hi)
    A = [S[a] for a, _ in pairs if a in S]
    B = [S[b] for _, b in pairs if b in S]
    if A and B:
        out["params"] = float(np.median([s["params"] for s in A]) / np.median([s["params"] for s in B]))
        ca, cb = [s["cpu"] for s in A if s["cpu"]], [s["cpu"] for s in B if s["cpu"]]
        out["cpu"] = float(np.median(ca) / np.median(cb)) if ca and cb else None
    return out


def eff_str(e, d=2):
    if e["n"] == 1:
        return f"{pts(e['mean'], d)} (one seed)"
    return f"{pts(e['mean'], d)} [{pts(e['lo'], d)}, {pts(e['hi'], d)}]"


def stat(s):
    return pct(s["acc"]) if s["sd"] is None else f"{100 * s['acc']:.2f} ± {100 * s['sd']:.2f}%"


def stat_nj(s):
    return pct(s["nj"]) if s.get("njsd") is None else f"{100 * s['nj']:.2f} ± {100 * s['njsd']:.2f}%"


# ---------------------------------------------------------------- classical references
REF = {}
for r in RUNS:
    if r["model"] in CLASSICAL:
        REF[r["model"]] = {"acc": r["val"]["acc_all"], "nj": r["val"]["acc_nonjunk"], "stored": r["stored_values"],
                           "cpu": r["timing_cpu"]["total_ms_median"], "train_s": r["train_seconds"]}
SVM = REF["svm_pca100"]
R0 = RUNS_OF["C1"][0]
CEIL, JUNK = R0["val"]["ceiling"], R0["val"]["junk_share"]
N_TRAIN, N_REMOVED, N_VAL = R0["n_train"], R0["n_train_junk_removed"], R0["n_val"]
N_VAL_JUNK = round(JUNK * N_VAL)
ENV = R0["env"]

# ---------------------------------------------------------------- tier 1 under the current protocol
FIXED = {CAT[cid]["key"]: S[cid] for cid in CAT if CAT[cid]["key"]}
TAGS = {CAT[cid]["key"]: cid for cid in CAT if CAT[cid]["key"]}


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


grid = {}
for k, cid in TAGS.items():
    if k[2] in (8, 16):
        for seed, acc in ACC_OF[cid].items():
            grid[(*k, seed)] = (acc, S[cid])


def effect(idx, base, alt):
    d, A, B = [], [], []
    for key, (acc, s) in grid.items():
        if key[idx] != alt:
            continue
        other = list(key)
        other[idx] = base
        d.append(100 * (acc - grid[tuple(other)][0]))
        A.append(s)
        B.append(grid[tuple(other)][1])
    d = np.array(d)
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))

    def ratio(f):
        return float(np.median([f(s) for s in A]) / np.median([f(s) for s in B]))

    return {"n": len(d), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "diffs": [float(x) for x in d],
            "params": ratio(lambda s: s["params"]), "macs": ratio(lambda s: s["macs"]), "cpu": ratio(lambda s: s["cpu"])}


EFF = {"gap": effect(1, "flatten", "gap"), "half": effect(0, "full", "half"), "w8": effect(2, 16, 8)}


# ---------------------------------------------------------------- earlier protocols
def is_first(r):
    return (r.get("schedule") or "plateau_es") == "plateau_es" and (r.get("early_stop_on") or "all") == "all"


def is_v3(r):
    return (r.get("schedule") == "cosine" and r["epochs"] == 100 and not r.get("label_smoothing")
            and not r.get("fine_tune") and not r.get("supcon_epochs"))


def cfg_key(model, args):
    return ("half" if model == "cnn_half" else "full", args.get("head", "flatten"), int(args.get("width", 16)))


FIRST = []
for r in RUNS:
    if is_first(r) and r["model"] not in CLASSICAL:
        va = history(r)["val_accuracy"]
        b = int(r["best_epoch"])
        k = cfg_key(r["model"], r["model_args"]) if r["model"] != "mlp" else None
        FIRST.append({"id": TAGS[k] if k else "M1", "label": label(k) if k else "mlp", "seed": int(r["seed"]),
                      "stopped": len(va), "restored": b, "kept": va[b - 1], "best": max(va),
                      "best_ep": int(np.argmax(va)) + 1, "lost": 100 * (max(va) - va[b - 1]), "key": k})
FIRST.sort(key=lambda x: -x["lost"])
c1_first = [x["kept"] for x in FIRST if x["id"] == "C1"]
C1_FIRST_SD, C1_FIRST_MEAN = float(np.std(c1_first, ddof=1)), float(np.mean(c1_first))

SWEEP = {"first": [], "fixed": [], "ls": []}
for w in (8, 16, 24, 32):
    kept = [x["kept"] for x in FIRST if x["key"] == ("full", "flatten", w)]
    SWEEP["first"].append({"w": w, "acc": float(np.mean(kept)), "n": len(kept), "vals": kept})
for w in (8, 16, 24, 32, 40):
    s = FIXED[("full", "flatten", w)]
    SWEEP["fixed"].append({"w": w, "acc": s["acc"], "sd": s["sd"], "vals": list(s["per_seed"].values())})
for w in (24, 32, 40):
    s = S[f"C2-w{w}+LS"]
    SWEEP["ls"].append({"w": w, "acc": s["acc"], "sd": s["sd"], "vals": list(s["per_seed"].values())})


def find(model, args, seed, pred):
    rs = [r for r in RUNS if r["model"] == model and r["model_args"] == args and int(r["seed"]) == seed and pred(r)]
    assert len(rs) == 1, (model, args, seed, len(rs))
    return rs[0]


w32_es = find("cnn_base", {"width": 32}, 19, is_first)
w32_cos = find("cnn_base", {"width": 32}, 19, is_v3)
c1_cos = find("cnn_base", {}, 19, is_v3)
h_es, h_cos, h_c1 = history(w32_es), history(w32_cos), history(c1_cos)
CURVES = {
    "es": h_es["val_accuracy"], "es_restored": int(w32_es["best_epoch"]), "es_lr": h_es["learning_rate"],
    "cos": h_cos["val_accuracy"], "cos_train": h_cos["accuracy"], "cos_lr": h_cos["learning_rate"],
    "c1_train": h_c1["accuracy"],
}
PILOT = []
for args in ({}, {"width": 32}):
    for ep in (60, 100):
        r = next(r for r in RUNS if r["model"] == "cnn_base" and r["model_args"] == args and int(r["seed"]) == 19
                 and r.get("schedule") == "cosine" and r["epochs"] == ep and "pilot:epochs" in r["tags"])
        va = history(r)["val_accuracy"]
        PILOT.append({"w": args.get("width", 16), "epochs": ep, "acc": r["val"]["acc_all"], "best": max(va),
                      "train_s": r["train_seconds"]})

# 60 -> 100 epochs, paired by configuration and seed (ADR-fixed-budget-100-epochs)
P60 = {"t1": [], "t2": []}
for r in RUNS:
    if is_v3(r) and r["model"] not in CLASSICAL:
        twin = [q for q in RUNS if q["model"] == r["model"] and q["model_args"] == r["model_args"]
                and q["seed"] == r["seed"] and q.get("schedule") == "cosine" and q["epochs"] == 60]
        if twin:
            tier = "t2" if r["model"] in ("cnn_sep", "cnn_dilated", "resnet_small") else "t1"
            P60[tier].append(100 * (r["val"]["acc_all"] - twin[0]["val"]["acc_all"]))
for tier in P60:
    d = np.array(P60[tier])
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    P60[tier] = {"n": len(d), "mean": float(d.mean()), "lo": float(lo), "hi": float(hi)}
# the 60-epoch dilation gain that vanished at 100
def is_v2(r):
    return r.get("schedule") == "cosine" and r["epochs"] == 60


DIL60 = []
for args in ({}, {"head": "gap"}):
    for seed in (19, 20, 21):
        a, b = find("cnn_dilated", args, seed, is_v2), find("cnn_base", args, seed, is_v2)
        DIL60.append(100 * (a["val"]["acc_all"] - b["val"]["acc_all"]))
DIL60 = np.array(DIL60)
_lo, _hi = stats.t.interval(0.95, len(DIL60) - 1, loc=DIL60.mean(), scale=stats.sem(DIL60))
DIL60 = {"n": len(DIL60), "mean": float(DIL60.mean()), "lo": float(_lo), "hi": float(_hi)}

# Pretrained: frozen head, then unfrozen (seed 19 curves)
FTC = {}
for cid in ("P2-frozen", "P2", "P3", "P3-224"):
    r = next(r for r in RUNS_OF[cid] if int(r["seed"]) == 19)
    h = history(r)
    FTC[cid] = {"val": h["val_accuracy"], "train": h["accuracy"], "vloss": h["val_loss"]}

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
        if row["type"] in ("Conv2D", "Dense"):
            row["k"] = [int(s) for s in kernel.shape]
        out.append(row)
    return out


ARCH = {}
for inp in ("full", "half"):
    for head in ("flatten", "gap"):
        for w in (8, 16, 24, 32, 40):
            m = build_model("cnn_half" if inp == "half" else "cnn_base", width=w, head=head)
            p = count_params(m)
            rows = layer_rows(m)
            assert sum(r["macs"] for r in rows) == count_macs(m)
            key = (inp, head, w)
            ARCH[f"{inp}|{head}|{w}"] = {
                "call": registry_call(key), "tr": p["params_trainable"], "nt": p["params_non_trainable"],
                "macs": count_macs(m), "layers": rows, "id": TAGS.get(key), "label": label(key),
                "res": ({k: FIXED[key][k] for k in ("acc", "sd", "nj", "cpu")} if key in FIXED else None),
            }
            if key in FIXED:
                assert FIXED[key]["params"] == p["params_trainable"] and FIXED[key]["macs"] == count_macs(m), key
            keras.backend.clear_session()
mlp_model = build_model("mlp")
MLP_LAYERS = layer_rows(mlp_model)
assert count_params(mlp_model)["params_trainable"] == S["M1"]["params"]

C1 = ARCH["full|flatten|16"]
c1_conv = sum(l["tr"] for l in C1["layers"] if l["type"] == "Conv2D")
c1_bn = sum(l["tr"] for l in C1["layers"] if l["type"] == "BatchNormalization")
c1_dense = sum(l["tr"] for l in C1["layers"] if l["type"] == "Dense")
assert c1_conv + c1_bn + c1_dense == C1["tr"]

RF = []
rf, jump, conv_i = 1, 1, 0
for l in C1["layers"]:
    if l["type"] == "Conv2D":
        rf += 2 * jump
        conv_i += 1
        RF.append({"after": f"conv {conv_i}", "rf": rf, "shape": l["shape"]})
    elif l["type"] == "MaxPooling2D":
        rf += jump
        jump *= 2
        RF.append({"after": f"pool → {l['shape'][0]}×{l['shape'][1]}", "rf": rf, "shape": l["shape"]})


def rf_last_conv(model):
    """Receptive field (pixels) of the last 3x3 convolution of a chain-shaped model."""
    rf, jump, last = 1, 1, 1
    for layer in model.layers:
        t = layer.__class__.__name__
        if t in ("Conv2D", "SeparableConv2D"):
            rf += (layer.kernel_size[0] - 1) * layer.dilation_rate[0] * jump
            jump *= layer.strides[0]
            last = rf
        elif t == "MaxPooling2D":
            rf += (layer.pool_size[0] - 1) * jump
            jump *= layer.strides[0]
    return last


BREAK_COLS = ("3×3 conv", "separable conv", "1×1 shortcut", "BatchNorm γ/β", "dense")


def breakdown(model):
    parts, fixed_w, convs = defaultdict(int), 0, 0
    for layer in model.layers:
        t = layer.__class__.__name__
        tr = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        nt = sum(int(np.prod(w.shape)) for w in layer.non_trainable_weights)
        if t == "Conv2D":
            if layer.kernel_size[0] == 1:
                parts["1×1 shortcut"] += tr
            else:
                parts["3×3 conv"] += tr
                convs += 1
        elif t == "SeparableConv2D":
            parts["separable conv"] += tr
            convs += 1
        elif t == "BatchNormalization":
            parts["BatchNorm γ/β"] += tr
        elif t == "Dense":
            parts["dense"] += tr
            if not layer.trainable:
                fixed_w += nt
        else:
            assert tr == 0, t
    return dict(parts), fixed_w, convs


T2ARCH = {}
for cid in ("C1", "C2-w32", "C5", "C5+C3", "C5+C2", "C8", "C8+C3", "C6-14", "C6-20", "C7", "C7-w16", "F1", "F2+LS"):
    c = CAT[cid]
    m = build_model(c["model"], **c["args"])
    parts, fixed_w, convs = breakdown(m)
    p = count_params(m)
    assert p["params_trainable"] == S[cid]["params"] and count_macs(m) == S[cid]["macs"], cid
    assert sum(parts.values()) == p["params_trainable"], cid
    chain = c["model"] in ("cnn_base", "cnn_sep", "cnn_dilated", "cnn_rings")  # one path: the walk is valid
    T2ARCH[cid] = {"parts": parts, "fixed": fixed_w, "convs": convs, "rf": rf_last_conv(m) if chain else None,
                   "layers": len(m.layers)}
    keras.backend.clear_session()
RING_N = int(T2ARCH["F2+LS"]["fixed"] / 1024)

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

# ---------------------------------------------------------------- accuracy-vs-cost points and frontiers
Y_MIN = 0.81
POINTS = [{k: s[k] for k in ("id", "short", "label", "call", "recipe", "group", "ls", "acc", "sd", "nj", "params",
                              "total", "cpu", "n")}
          for s in S.values() if s["n"] == 3 and s["acc"] >= Y_MIN]
OFF_CHART = sorted((s for s in S.values() if s["n"] == 3 and s["acc"] < Y_MIN), key=lambda s: -s["acc"])


def frontier(cost):
    pts_ = sorted((p for p in POINTS if cost(p) is not None), key=lambda p: (cost(p), -p["acc"]))
    out, best = [], -1
    for p in pts_:
        if p["acc"] > best:
            out.append(p["id"])
            best = p["acc"]
    return out


FRONT = {"params": frontier(lambda p: p["params"]), "cpu": frontier(lambda p: p["cpu"])}

# ---------------------------------------------------------------- comparisons
COMP_T2 = [
    ("sep", "separable convolutions (C5) vs the regular twin", [("C5", "C1"), ("C5+C3", "C3"), ("C5+C2", "C2-w32")]),
    ("dil", "dilation instead of late pooling (C8) vs pooling", [("C8", "C1"), ("C8+C3", "C3")]),
    ("rn14", "ResNet-14 (C6) vs plain width 32", [("C6-14", "C2-w32")]),
    ("rn20", "ResNet-20 (C6) vs plain width 32", [("C6-20", "C2-w32")]),
    ("xcp", "mini-Xception (C7) vs its separable twin", [("C7", "C5+C2"), ("C7-w16", "C5")]),
    ("p2", "EfficientNet-B0, fine-tuned (P2) vs width 32", [("P2", "C2-w32")]),
    ("p3", "ResNet50, fine-tuned (P3) vs width 32", [("P3", "C2-w32")]),
]
COMP_REF = [
    ("ls_own", "label smoothing 0.05, own CNNs (w24, w32, w40, center)",
     [("C2-w24+LS", "C2-w24"), ("C2-w32+LS", "C2-w32"), ("C2-w40+LS", "C2-w40"), ("F1+LS", "F1")]),
    ("ls_pre", "label smoothing 0.05, pretrained (P2, P3)", [("P2+LS", "P2"), ("P3+LS", "P3")]),
    ("w40", "width 40 vs width 32, same smoothing", [("C2-w40", "C2-w32"), ("C2-w40+LS", "C2-w32+LS")]),
    ("center", "central-patch branch (F1) vs plain w32, same smoothing", [("F1", "C2-w32"), ("F1+LS", "C2-w32+LS")]),
    ("rings", "ring-mean profile (F2) vs plain w32+LS", [("F2+LS", "C2-w32+LS")]),
    ("supcon", "SupCon pre-training (T1) vs cross-entropy, w32", [("T1", "C2-w32")]),
    ("gamma", "gamma augmentation (T2) vs none, w32+LS", [("T2", "C2-w32+LS")]),
    ("supg", "SupCon on gamma views (T3) vs cross-entropy, w32+LS", [("T3", "C2-w32+LS")]),
    ("r224", "ResNet50 input 224×224 vs 96×96 (P3)", [("P3-224", "P3")]),
]
COMP = {k: {**paired(pairs), "name": name} for k, name, pairs in COMP_T2 + COMP_REF}
# pooled versions quoted in the text
COMP["xcp_c1"] = paired([("C7", "C1")])
COMP["p1"] = paired([("P1", "C2-w32")])
COMP["p1_ft"] = paired([("P1", "P1-frozen")])
COMP["p2_ft"] = paired([("P2", "P2-frozen")])
COMP["p1_mlp"] = paired([("P1-frozen", "M1")])
COMP["p3p2"] = paired([("P3", "P2")])
COMP["c5_w8"] = paired([("C5", "C2-w8")])
for cid, base in (("C2-w24+LS", "C2-w24"), ("C2-w32+LS", "C2-w32"), ("C2-w40+LS", "C2-w40"), ("F1+LS", "F1"),
                  ("P2+LS", "P2"), ("P3+LS", "P3"), ("P3-224+LS", "P3-224"), ("T1+LS", "T1")):
    COMP["ls:" + cid] = paired([(cid, base)])


def correct_total(cid, base):
    """Difference in correct predictions summed over the shared seeds."""
    A, B = ACC_OF[cid], ACC_OF[base]
    return round(sum((A[s] - B[s]) * N_VAL for s in set(A) & set(B)))


# ---------------------------------------------------------------- HTML pieces
SEC_ORDER = ("t1", "t2", "pre", "ref")


def index_table():
    best = max((s for s in S.values() if s["n"] == 3), key=lambda s: s["acc"])["id"]
    rows = []
    maj, lr = REF["majority"], REF["logreg_halfplane"]
    rows.append('<tr class="grp"><td colspan="7">Classical references (one fit each; no random seed to vary)</td></tr>')
    for i, call_, what, stored, cpu, r in (
            ("R1", "majority()", "always the largest class", "0", f"{maj['cpu']:.2f}", maj),
            ("R2", "logreg_halfplane()", "logistic regression, 514 pixels", num(lr["stored"]), f"{lr['cpu']:.0f}", lr),
            ("R3", "svm_pca100()", "PCA-100 + RBF-SVM (baseline to beat)", num(SVM["stored"]), f"{SVM['cpu']:,.0f}", SVM)):
        rows.append(f'<tr><td><a href="#m-refs">{i}</a></td><td class="left"><code>{esc(call_)}</code><div class="what">{esc(what)}</div></td>'
                    f'<td>{stored}<div class="what">stored values</div></td><td>—</td><td>{cpu}</td>'
                    f'<td>{100 * r["acc"]:.2f}</td><td>{100 * r["nj"]:.2f}</td></tr>')
    for sec in SEC_ORDER:
        rows.append(f'<tr class="grp"><td colspan="7">{esc(SECTIONS[sec])}</td></tr>')
        for cid, c in CAT.items():
            if c["sec"] != sec:
                continue
            s = S[cid]
            what = esc(c["label"]) + (f" · {esc(c['recipe'])}" if c["recipe"] else "")
            acc, nj = acc_cell(s), acc_cell(s, "nj")
            if s["n"] == 1:
                acc += '<div class="what"><span class="chip">1 seed</span></div>'
            cls = ' class="hi"' if cid == best else ""
            rows.append(f'<tr{cls}><td><a href="#{c["anchor"]}">{esc(cid)}</a></td>'
                        f'<td class="left"><code>{esc(c["call"])}</code><div class="what">{what}</div></td>'
                        f'<td>{params_cell(s)}</td><td>{macs_str(s["macs"])}</td>'
                        f'<td>{ms_cell(s)}</td><td>{acc}</td><td>{nj}</td></tr>')
    return "\n".join(rows)


def leader_table():
    ranked = sorted((s for s in S.values() if s["acc"] >= S["C2-w32"]["acc"] - 1e-9), key=lambda s: -s["acc"])
    w32 = S["C2-w32+LS"]
    rows = []
    for s in ranked:
        cpu = "—" if s["cpu"] is None else secs(s["cpu"])
        r = None if s["cpu"] is None else s["cpu"] / w32["cpu"]
        cpu_x = "" if r is None else f'<div class="what">×{r:.1f} w32+LS</div>' if r < 10 else f'<div class="what">×{r:.0f} w32+LS</div>'
        seeds = "19" if s["n"] == 1 else "19–21"
        acc = stat(s) + (' <span class="chip">1 seed</span>' if s["n"] == 1 else "")
        rows.append(f'<tr><td class="left"><a href="#{s["anchor"]}">{esc(s["id"])}</a></td>'
                    f'<td class="left"><code>{esc(s["call"])}</code><div class="what">{esc(s["recipe"] or "plain cross-entropy")}</div></td>'
                    f'<td>{seeds}</td><td>{acc}</td><td>{stat_nj(s)}</td><td>{params_cell(s)}</td><td>{cpu}{cpu_x}</td></tr>')
    return "\n".join(rows)


EXPLAIN_C1 = {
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


def param_formula(l):
    if l["type"] == "Conv2D":
        return f"3·3·{l['k'][2]}·{l['k'][3]}"
    if l["type"] == "Dense":
        return f"{l['k'][0]}·{l['k'][1]} + {l['k'][1]}"
    return ""


def c1_table():
    out = []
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
        formula = param_formula(l) if l["type"] != "BatchNormalization" else ""
        macs = num(l["macs"]) if l["macs"] else "—"
        cls = ' class="stage-end"' if l["type"] == "MaxPooling2D" else ""
        if minor:
            cls = ' class="minor"'
        name = "BatchNorm → ReLU" if minor else layer_name(l)
        name_html = esc(name) if minor else "<b>" + esc(name) + "</b>"
        formula_html = f'<div class="what">{formula}</div>' if formula and l["tr"] else ""
        why_html = f' <span class="why">{why}</span>' if why else ""
        out.append(f'<tr{cls}><td class="left">{name_html}</td><td>{shape_str(l["shape"])}</td>'
                   f'<td data-l="params">{tr}{formula_html}</td><td data-l="MACs">{macs}</td>'
                   f'<td class="left prose">{what}{why_html}</td></tr>')
    out.append(f'<tr class="total"><td class="left"><b>Total</b></td><td></td><td data-l="params"><b>{num(C1["tr"])}</b>'
               f'<div class="what">+{C1["nt"]} fixed</div></td><td data-l="MACs"><b>{num(C1["macs"])}</b></td>'
               f'<td class="left prose">Convolutions {num(c1_conv)} ({pct(c1_conv / C1["tr"], 0)}), BatchNorm γ/β {c1_bn}, '
               f'dense {num(c1_dense)} ({pct(c1_dense / C1["tr"], 0)}).</td></tr>')
    return "\n".join(out)


def width_table():
    rows = []
    for w in (8, 16, 24, 32, 40):
        a = ARCH[f"full|flatten|{w}"]
        conv = sum(l["tr"] for l in a["layers"] if l["type"] == "Conv2D")
        bn = sum(l["tr"] for l in a["layers"] if l["type"] == "BatchNormalization")
        dense = sum(l["tr"] for l in a["layers"] if l["type"] == "Dense")
        gap = ARCH[f"full|gap|{w}"]["tr"]
        s = FIXED[("full", "flatten", w)]
        ls = S.get(f"C2-w{w}+LS")
        ls_cell = stat(ls) if ls else "—"
        cls = ' class="hi"' if w == 16 else ""
        rows.append(f'<tr{cls}><td class="left">w = {w}</td><td>{w} / {2 * w} / {4 * w}</td>'
                    f"<td>{num(conv)}</td><td>{bn}</td><td>{num(dense)}</td><td><b>{num(a['tr'])}</b></td>"
                    f"<td>{num(gap)}</td><td>{mega(a['macs'])}</td><td>{s['cpu']:.0f}</td><td>{stat(s)}</td>"
                    f"<td>{stat_nj(s)}</td><td>{ls_cell}</td></tr>")
    return "\n".join(rows)


def factorial_table():
    rows = []
    for k in sorted((k for k in FIXED if k[2] in (8, 16)), key=lambda k: -FIXED[k]["acc"]):
        s = FIXED[k]
        seeds = " / ".join(f"{100 * s['per_seed'][sd]:.2f}" for sd in (19, 20, 21))
        rows.append(f'<tr><td class="left"><a href="#{CAT[TAGS[k]]["anchor"]}">{TAGS[k]}</a></td><td class="left">{esc(label(k))}</td>'
                    f'<td class="left"><code>{esc(registry_call(k))}</code></td><td>{num(s["params"])}</td>'
                    f"<td>{mega(s['macs'])}</td><td>{s['cpu']:.0f}</td><td>{stat(s)}</td><td>{seeds}</td><td>{stat_nj(s)}</td></tr>")
    return "\n".join(rows)


def tier2_table():
    rows = []
    for cid in ("C1", "C2-w32", "C5", "C5+C3", "C5+C2", "C8", "C8+C3", "C6-14", "C6-20", "C7", "C7-w16"):
        a, s = T2ARCH[cid], S[cid]
        cells = "".join(f"<td>{num(a['parts'][c]) if a['parts'].get(c) else '—'}</td>" for c in BREAK_COLS)
        cls = ' class="ref"' if cid in ("C1", "C2-w32") else ""
        rows.append(f'<tr{cls}><td class="left"><a href="#{CAT[cid]["anchor"]}">{cid}</a></td>'
                    f'<td class="left"><code>{esc(CAT[cid]["call"])}</code></td>{cells}<td><b>{num(s["params"])}</b></td>'
                    f'<td>{a["convs"]}</td><td>{a["rf"] or "—"}</td><td>{mega(s["macs"])}</td><td>{s["cpu"]:,.0f}</td>'
                    f'<td>{stat(s)}</td><td>{100 * s["train_final"]:.1f}%</td><td>{s["vloss_final"]:.2f}</td></tr>')
    return "\n".join(rows)


def pre_table():
    rows = []
    for cid in ("P1-frozen", "P1", "P2-frozen", "P2", "P3", "P3-224"):
        s = S[cid]
        tr_note = "head only" if "frozen" in cid else "all but BatchNorm"
        acc = acc_cell(s) + ('<div class="what"><span class="chip">1 seed</span></div>' if s["n"] == 1 else "")
        rows.append(f'<tr><td class="left">{cid}</td><td class="left">{esc(CAT[cid]["label"])}<div class="what">{esc(CAT[cid]["recipe"])}</div></td>'
                    f'<td>{num(s["total"])}</td><td>{num(s["params"])}<div class="what">{tr_note}</div></td>'
                    f'<td>{macs_str(s["macs"])}</td><td>{ms_cell(s)}</td><td>{s["train_min"]:.0f} min</td>'
                    f'<td>{100 * s["train_final"]:.1f}%</td><td>{acc}</td><td>{acc_cell(s, "nj")}</td></tr>')
    return "\n".join(rows)


def ref_table():
    items = [("C2-w32+LS", "C2-w32", "label smoothing on width 32"), ("C2-w24+LS", "C2-w24", "label smoothing on width 24"),
             ("C2-w40+LS", "C2-w40", "label smoothing on width 40"), ("C2-w40", "C2-w32", "width 40 instead of 32"),
             ("F1", "C2-w32", "central-patch branch"), ("F1+LS", "C2-w32+LS", "central-patch branch, both +LS"),
             ("F2+LS", "C2-w32+LS", "ring-mean profile, both +LS"), ("P2+LS", "P2", "label smoothing on EfficientNet-B0"),
             ("P3+LS", "P3", "label smoothing on ResNet50"), ("T1", "C2-w32", "SupCon pre-training"),
             ("T1+LS", "C2-w32+LS", "SupCon, both +LS"), ("T2", "C2-w32+LS", "gamma augmentation, both +LS"),
             ("T3", "C2-w32+LS", "SupCon on gamma views, both +LS"), ("P3-224", "P3", "ResNet50 input 224 instead of 96"),
             ("P3-224+LS", "P3+LS", "input 224 instead of 96, both +LS")]
    rows = []
    for cid, base, what in items:
        s = S.get(cid) or SIDE[cid]
        b = S[base]
        e = paired([(cid, base)])
        seeds = " / ".join(f"{100 * s['per_seed'][sd]:.2f}" if sd in s["per_seed"] else "—" for sd in (19, 20, 21))
        bseeds = " / ".join(f"{100 * b['per_seed'][sd]:.2f}" if sd in s["per_seed"] else "—" for sd in (19, 20, 21))
        anchor = CAT[cid]["anchor"] if cid in CAT else ("m-t2" if cid == "T2" else "m-t1")
        rows.append(f'<tr><td class="left"><a href="#{anchor}">{esc(cid)}</a></td><td class="left wrap">{esc(what)}</td>'
                    f'<td class="left">{esc(base)}</td><td>{seeds}</td><td>{bseeds}</td>'
                    f'<td><b>{eff_str(e) if e["n"] > 1 else pts(e["mean"])}</b></td>'
                    f'<td>{pts(correct_total(cid, base), 0)}</td></tr>')
    return "\n".join(rows)


def first_table():
    rows = []
    for x in FIRST:
        cls = ' class="hi"' if x["id"] == "C2-w32" else ""
        rows.append(f'<tr{cls}><td class="left">{esc(x["id"])}</td><td class="left">{esc(x["label"])}</td><td>{x["seed"]}</td>'
                    f"<td>{x['stopped']}</td><td>{x['restored']}</td><td>{pct(x['kept'])}</td>"
                    f'<td>{pct(x["best"])} <span class="what">(ep {x["best_ep"]})</span></td><td>{x["lost"]:.2f}</td></tr>')
    return "\n".join(rows)


FK_HI = ("F1", "F1+LS", "F2+LS", "T2", "T3")


def fk_table():
    items = [S[c] for c in CAT if "frozen" not in c] + list(SIDE.values())
    rows = []
    for s in sorted(items, key=lambda s: -s["acc"]):
        cls = ' class="hi"' if s["id"] in FK_HI else ""
        n = "" if s["n"] == 3 else ' <span class="chip">1 seed</span>'
        rows.append(f'<tr{cls}><td class="left">{esc(s["id"])}</td><td class="left">{esc(s["label"])}{" · LS" if s.get("ls") else ""}{n}</td><td>{pct(s["acc"])}</td>'
                    f"<td>{s['errs']:.0f}</td><td>{s['a_fk']:.0f} + {s['k_af']:.0f} = {s['fk']:.0f}</td>"
                    f"<td><b>{pct(s['fk'] / s['errs'], 0)}</b></td>"
                    f"<td>{pct(s['recall']['f'], 1)}</td><td>{pct(s['recall']['k'], 1)}</td></tr>")
    return "\n".join(rows)


def pilot_table():
    return "\n".join(f'<tr><td class="left">w = {p["w"]}</td><td>{p["epochs"]}</td><td>{pct(p["acc"])}</td>'
                     f'<td>{pct(p["best"])}</td><td>{p["train_s"]:.0f} s</td></tr>' for p in PILOT)


def rf_table():
    return "\n".join(f'<tr><td class="left">{esc(x["after"])}</td><td>{shape_str(x["shape"])}</td><td>{x["rf"]}×{x["rf"]}</td></tr>' for x in RF)


def mlp_table():
    rows = []
    for l in MLP_LAYERS:
        fixed = f' <span class="what">+{l["nt"]} fixed</span>' if l["nt"] else ""
        rows.append(f'<tr><td class="left">{esc(layer_name(l))}</td><td>{shape_str(l["shape"])}</td>'
                    f"<td>{num(l['tr'])}{fixed}</td><td>{num(l['macs']) if l['macs'] else '—'}</td></tr>")
    return "\n".join(rows)


# ---------------------------------------------------------------- text values
F = FIXED
c1, c3, c4 = S["C1"], S["C3"], S["C4"]
w8, w24, w32, w40 = S["C2-w8"], S["C2-w24"], S["C2-w32"], S["C2-w40"]
w32ls = S["C2-w32+LS"]
tiny = S["C4+C2+C3"]
MLP = S["M1"]
LEAD = max((s for s in S.values() if s["n"] == 3), key=lambda s: s["acc"])
fk_t1 = [S[c] for c in CAT if CAT[c]["sec"] == "t1" and c != "M1"]
fk_w16_40 = [s["fk"] / s["errs"] for s in fk_t1 if CAT[s["id"]]["key"][2] >= 16]
fk_w8 = [s["fk"] / s["errs"] for s in fk_t1 if CAT[s["id"]]["key"][2] == 8]
fk_own = [S[c] for c in CAT if CAT[c]["group"] in ("plain", "other")]
w32_es_first = next(x for x in FIRST if x["id"] == "C2-w32")
half_dense = ARCH["half|flatten|16"]["layers"][-1]["tr"]
c1_dense_full = C1["layers"][-1]["tr"]
gap_dense = ARCH["full|gap|16"]["layers"][-1]["tr"]
c1_conv_macs = [l["macs"] for l in C1["layers"] if l["type"] == "Conv2D"]
# regular-convolution models on the full input between 30k and 300k parameters, plain cross-entropy
own3 = [S[c] for c in CAT if CAT[c]["model"] in ("cnn_base", "cnn_dilated", "resnet_small") and not CAT[c]["ls"]
        and not CAT[c]["sc"] and 30000 <= S[c]["params"] <= 300000]
p1, p2, p3, p3b = S["P1"], S["P2"], S["P3"], S["P3-224"]
f1, f1ls, f2 = S["F1"], S["F1+LS"], S["F2+LS"]
ls_pos = sum(1 for k in COMP if k.startswith("ls:") and S[k[3:]]["n"] == 3 and COMP[k]["mean"] > 0)
ls_all = sum(1 for k in COMP if k.startswith("ls:") and S[k[3:]]["n"] == 3)
n_v3 = sum(1 for r in RUNS if r.get("schedule") == "cosine" and r["epochs"] == 100)
tri = lambda e: eff_str(e)  # noqa: E731

T = {
    # data and conventions
    "ceiling": pct(CEIL, 1), "junk_share": pct(JUNK, 1), "n_val_junk": num(N_VAL_JUNK),
    "n_train": num(N_TRAIN + N_REMOVED), "n_used": num(N_TRAIN), "n_removed": num(N_REMOVED), "n_val": num(N_VAL),
    "n_runs": str(len(RUNS)), "n_v3": str(n_v3), "n_cfg": str(len(CAT)), "built": RUNS[-1]["started"][:10],
    # references
    "svm_acc": pct(SVM["acc"], 1), "svm_nj": pct(SVM["nj"], 1), "svm_stored": num(SVM["stored"]),
    "svm_cpu": f"{SVM['cpu'] / 1000:.1f} s", "lr_acc": pct(REF["logreg_halfplane"]["acc"], 1),
    "lr_nj": pct(REF["logreg_halfplane"]["nj"], 1), "lr_stored": num(REF["logreg_halfplane"]["stored"]),
    "lr_cpu": f"{REF['logreg_halfplane']['cpu']:.0f} ms", "maj_acc": pct(REF["majority"]["acc"], 1),
    # leaders
    "lead_id": LEAD["id"], "lead_call": LEAD["call"], "lead_acc": stat(LEAD), "lead_nj": stat_nj(LEAD),
    "lead_cpu": secs(LEAD["cpu"]), "lead_params": num(LEAD["params"]),
    "lead_vs_w32ls": str(correct_total(LEAD["id"], "C2-w32+LS")),
    "lead_vs_f2": str(correct_total(LEAD["id"], "F2+LS")),
    "lead_gap_to_ceiling": f"{100 * (CEIL - LEAD['acc']):.1f}",
    "leader_rows": leader_table(),
    # C1
    "c1_acc": stat(c1), "c1_nj": stat_nj(c1), "c1_params": num(c1["params"]), "c1_nt": str(c1["nontrain"]),
    "c1_macs": num(c1["macs"]), "c1_macs_m": mega(c1["macs"]), "c1_cpu": f"{c1['cpu']:.0f} ms",
    "c1_gpu": f"{c1['gpu']:.0f} ms", "c1_conv": num(c1_conv), "c1_bn": str(c1_bn), "c1_dense": num(c1_dense),
    "c1_cpu_per_img": f"{c1['cpu'] / N_VAL * 1000:.0f} µs",
    "c1_over_svm": f"{100 * (c1['acc'] - SVM['acc']):.1f}",
    "c1_stored_pct": pct(c1["params"] / SVM["stored"], 1), "c1_cpu_frac": f"{SVM['cpu'] / c1['cpu']:.0f}",
    "c1_conv_big": num(max(c1_conv_macs)), "c1_conv_big_share": pct(2 * max(c1_conv_macs) / c1["macs"], 0),
    "c1_first_sd": f"{100 * C1_FIRST_SD:.2f}", "c1_fixed_sd": f"{100 * c1['sd']:.2f}",
    # three knobs
    "c3_acc": stat(c3), "c3_nj": stat_nj(c3), "c3_params": num(c3["params"]), "c3_cpu": f"{c3['cpu']:.0f} ms",
    "c4_acc": stat(c4), "c4_nj": stat_nj(c4), "c4_params": num(c4["params"]), "c4_macs": num(c4["macs"]),
    "c4_cpu": f"{c4['cpu']:.0f} ms",
    "w8_acc": stat(w8), "w8_params": num(w8["params"]), "w8_cpu": f"{w8['cpu']:.0f} ms",
    "w24_acc": stat(w24), "w40_acc": stat(w40), "w40_params": num(w40["params"]), "w40_cpu": f"{w40['cpu']:.0f} ms",
    "w32_acc": stat(w32), "w32_nj": stat_nj(w32), "w32_params": num(w32["params"]), "w32_cpu": f"{w32['cpu']:.0f} ms",
    "w32_macs_m": mega(w32["macs"]), "w32_over_svm": f"{100 * (w32['acc'] - SVM['acc']):.1f}",
    "w32_gap_to_ceiling": f"{100 * (CEIL - w32['acc']):.1f}", "w40_vs_w32": tri(paired([("C2-w40", "C2-w32")])),
    "w40_cpu_x": f"{w40['cpu'] / w32['cpu']:.2f}", "w40_params_x": f"{w40['params'] / w32['params']:.2f}",
    "tiny_acc": stat(tiny), "tiny_params": num(tiny["params"]), "tiny_cpu": f"{tiny['cpu']:.0f} ms",
    "tiny_over_svm": f"{100 * (tiny['acc'] - SVM['acc']):.1f}",
    "tiny_stored_x": f"{SVM['stored'] / tiny['params']:.0f}", "tiny_cpu_x": f"{SVM['cpu'] / tiny['cpu']:.0f}",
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
    "width_steps": "; ".join(
        f"w{a} → w{b}: {pts(100 * (F[('full', 'flatten', b)]['acc'] - F[('full', 'flatten', a)]['acc']))} points for "
        f"×{F[('full', 'flatten', b)]['cpu'] / F[('full', 'flatten', a)]['cpu']:.1f} CPU time and "
        f"×{F[('full', 'flatten', b)]['params'] / F[('full', 'flatten', a)]['params']:.1f} parameters"
        for a, b in ((8, 16), (16, 24), (24, 32), (32, 40))),
    # MLP
    "mlp_acc": stat(MLP), "mlp_nj": stat_nj(MLP), "mlp_params": num(MLP["params"]), "mlp_macs": num(MLP["macs"]),
    "mlp_cpu": f"{MLP['cpu']:.0f} ms", "mlp_below_svm": f"{100 * (SVM['acc'] - MLP['acc']):.1f}",
    "mlp_below_c1": f"{100 * (c1['acc'] - MLP['acc']):.1f}",
    # tier 2 own
    "t2_rows": tier2_table(),
    "c5_acc": stat(S["C5"]), "c5_params": num(S["C5"]["params"]), "c5_params_x": f"{S['C5']['params'] / c1['params']:.2f}",
    "c5_macs_x": f"{S['C5']['macs'] / c1['macs']:.2f}", "c5_cpu": f"{S['C5']['cpu']:.0f} ms",
    "c5_cpu_x": f"{S['C5']['cpu'] / c1['cpu']:.2f}", "c5gap_acc": stat(S["C5+C3"]), "c5gap_params": num(S["C5+C3"]["params"]),
    "c5w32_acc": stat(S["C5+C2"]), "c5w32_params": num(S["C5+C2"]["params"]), "c5w32_cpu": f"{S['C5+C2']['cpu']:.0f} ms",
    "sep_eff": tri(COMP["sep"]), "sep_n": str(COMP["sep"]["n"]), "c5_vs_w8": tri(COMP["c5_w8"]),
    "c8_acc": stat(S["C8"]), "c8gap_acc": stat(S["C8+C3"]), "c8_rf": str(T2ARCH["C8"]["rf"]), "c1_rf": str(T2ARCH["C1"]["rf"]),
    "c8_macs_m": mega(S["C8"]["macs"]), "c8_cpu": f"{S['C8']['cpu']:,.0f} ms", "c8_cpu_x": f"{S['C8']['cpu'] / c1['cpu']:.1f}",
    "dil_eff": tri(COMP["dil"]), "dil60_eff": eff_str(DIL60),
    "rn14_acc": stat(S["C6-14"]), "rn14_params": num(S["C6-14"]["params"]), "rn14_cpu": f"{S['C6-14']['cpu']:,.0f} ms",
    "rn20_acc": stat(S["C6-20"]), "rn20_params": num(S["C6-20"]["params"]), "rn20_cpu": f"{S['C6-20']['cpu']:,.0f} ms",
    "rn14_eff": tri(COMP["rn14"]), "rn20_eff": tri(COMP["rn20"]), "rn14_macs_m": mega(S["C6-14"]["macs"]),
    "rn20_macs_m": mega(S["C6-20"]["macs"]), "rn_vloss": f"{S['C6-20']['vloss_final']:.2f}",
    "w32_vloss": f"{w32['vloss_final']:.2f}",
    "x_acc": stat(S["C7"]), "x_params": num(S["C7"]["params"]), "x_macs_m": mega(S["C7"]["macs"]),
    "x_cpu": f"{S['C7']['cpu']:,.0f} ms", "x_cpu_x": f"{S['C7']['cpu'] / c1['cpu']:.1f}", "x16_acc": stat(S["C7-w16"]),
    "x16_params": num(S["C7-w16"]["params"]), "xcp_eff": tri(COMP["xcp"]), "xcp_c1": tri(COMP["xcp_c1"]),
    "x_vloss": f"{S['C7']['vloss_final']:.2f}",
    "own_lo": pct(min(s["acc"] for s in own3)), "own_hi": pct(max(s["acc"] for s in own3)),
    "own_spread": f"{100 * (max(s['acc'] for s in own3) - min(s['acc'] for s in own3)):.1f}",
    # pretrained
    "pre_rows": pre_table(),
    "p1f_acc": stat(S["P1-frozen"]), "p2f_acc": stat(S["P2-frozen"]), "p1f_train": pct(S["P1-frozen"]["train_final"], 0),
    "p1_acc": stat(p1), "p2_acc": stat(p2), "p3_acc": stat(p3), "p3_nj": stat_nj(p3),
    "p1_ft": tri(COMP["p1_ft"]), "p2_ft": tri(COMP["p2_ft"]), "p1_mlp": tri(COMP["p1_mlp"]),
    "p1_vs_w32": tri(COMP["p1"]), "p2_vs_w32": tri(COMP["p2"]), "p3_vs_w32": tri(COMP["p3"]), "p3_vs_p2": tri(COMP["p3p2"]),
    "p1_total": num(p1["total"]), "p2_total": num(p2["total"]), "p3_total": num(p3["total"]),
    "p3_params_x": f"{p3['total'] / w32['total']:.0f}", "p3_cpu": secs(p3["cpu"]), "p3_cpu_x": f"{p3['cpu'] / w32['cpu']:.0f}",
    "p2_cpu": secs(p2["cpu"]), "p1_cpu": secs(p1["cpu"]), "p3_macs_m": f"{p3['macs'] / 1e6:,.0f} M",
    "p2_macs_m": f"{p2['macs'] / 1e6:.0f} M",
    "pre_vloss_ep": f"{np.median([S[c]['vloss_min_ep'] for c in ('P1', 'P2', 'P3')]):.0f}",
    "p3_seeds_pos": str(sum(1 for d in COMP["p3"]["diffs"] if d > 0)),
    "p3b_acc": pct(p3b["acc"]), "p3b_nj": pct(p3b["nj"]), "p3b_cpu": secs(p3b["cpu"]),
    "p3b_vs96": pts(COMP["r224"]["mean"]), "p3b_correct": pts(correct_total("P3-224", "P3"), 0),
    "p3b_train_min": f"{p3b['train_min']:.0f}", "p3_train_min": f"{p3['train_min']:.0f}",
    "p3_range": f"{100 * min(p3['per_seed'].values()):.2f}–{100 * max(p3['per_seed'].values()):.2f}%",
    "p3_s19": pct(ACC_OF["P3"][19]),
    "p3b_macs": f"{p3b['macs'] / 1e9:.2f} G", "p3b_macs_x": f"{p3b['macs'] / p3['macs']:.2f}", "p3b_ls_acc": pct(S["P3-224+LS"]["acc"]), "p3b_ls_nj": pct(S["P3-224+LS"]["nj"]),
    "p2_jump": f"{100 * (FTC['P2']['val'][20] - FTC['P2']['val'][19]):.0f}",
    "p2_frozen_final": pct(FTC["P2-frozen"]["val"][-1], 1),
    # refinements
    "ref_rows": ref_table(),
    "ls_own": tri(COMP["ls_own"]), "ls_own_n": str(COMP["ls_own"]["n"]), "ls_pre": tri(COMP["ls_pre"]),
    "ls_pos": str(ls_pos), "ls_all": str(ls_all), "w32ls_acc": stat(w32ls), "w32ls_nj": stat_nj(w32ls),
    "w32ls_vloss": f"{w32ls['vloss_final']:.2f}",
    "ls_w32": tri(COMP["ls:C2-w32+LS"]), "ls_p3": tri(COMP["ls:P3+LS"]),
    "w40_eff": tri(COMP["w40"]), "center_eff": tri(COMP["center"]), "rings_eff": tri(COMP["rings"]),
    "f1_acc": stat(f1), "f1ls_acc": stat(f1ls), "f1_extra": num(f1["params"] - w32["params"]),
    "f1_cpu": f"{f1['cpu']:.0f} ms", "f2_acc": stat(f2), "f2_extra": num(f2["params"] - w32["params"]),
    "ring_n": str(RING_N), "ring_fixed": num(T2ARCH["F2+LS"]["fixed"]),
    "f1_fk": f"{f1['fk']:.0f}", "w32_fk_run": f"{w32['fk']:.0f}", "f1ls_fk": f"{f1ls['fk']:.0f}",
    "w32ls_fk": f"{w32ls['fk']:.0f}", "f2_fk": f"{f2['fk']:.0f}",
    "f2_rf": pct(f2["recall"]["f"], 1), "f2_rk": pct(f2["recall"]["k"], 1),
    "w32ls_rf": pct(w32ls["recall"]["f"], 1), "w32ls_rk": pct(w32ls["recall"]["k"], 1),
    "t1_acc": pct(S["T1"]["acc"]), "t1ls_acc": pct(S["T1+LS"]["acc"]), "t1_d": pts(COMP["supcon"]["mean"]),
    "t1_correct": pts(correct_total("T1", "C2-w32"), 0),
    "t2_acc": pct(SIDE["T2"]["acc"]), "t2_d": pts(COMP["gamma"]["mean"]), "t2_correct": pts(correct_total("T2", "C2-w32+LS"), 0),
    "t2_n": num(GAMMA["n_transformed"]), "t2_lo": str(GAMMA["policy"].split("[")[1].split(",")[0]),
    "t2_hi": str(GAMMA["policy"].split(",")[-1].rstrip("]")),
    "t3_acc": pct(SIDE["T3"]["acc"]), "t3_d": pts(COMP["supg"]["mean"]), "t3_correct": pts(correct_total("T3", "C2-w32+LS"), 0),
    "t3_temp": str(SUPG["temperature"]), "w32ls_s19": pct(ACC_OF["C2-w32+LS"][19]), "w32_s19": pct(ACC_OF["C2-w32"][19]),
    # cost
    "off_chart": ", ".join(f"{s['id']} ({pct(s['acc'], 1)})" for s in OFF_CHART),
    # errors
    "fk_rows": fk_table(), "fk_w16_40": prange(fk_w16_40), "fk_w8": prange(fk_w8),
    "fk_min": f"{min(s['fk'] for s in fk_own):.0f}", "fk_max": f"{max(s['fk'] for s in fk_own):.0f}",
    "w32_errs": f"{w32['errs']:.0f}", "w8_errs": f"{w8['errs']:.0f}", "w32_fk": f"{w32['fk']:.0f}", "w8_fk": f"{w8['fk']:.0f}",
    "p3_fk": f"{p3['fk']:.0f}", "p3b_fk": f"{p3b['fk']:.0f}", "n_f": num(n_f), "n_k": num(n_k),
    # training
    "steps_per_epoch": str(math.ceil(N_TRAIN / 128)), "total_steps": num(100 * math.ceil(N_TRAIN / 128)),
    "es_w32_kept": pct(w32_es_first["kept"], 1), "es_w32_best": pct(w32_es_first["best"], 1),
    "es_w32_restored": str(w32_es_first["restored"]), "es_w32_stopped": str(w32_es_first["stopped"]),
    "es_w32_cos": pct(CURVES["cos"][-1], 1), "max_lost": f"{FIRST[0]['lost']:.1f}",
    "pilot_rows": pilot_table(),
    "pilot_gain": f"{min(100 * (b['acc'] - a['acc']) for a, b in zip(PILOT[0::2], PILOT[1::2])):.2f}–"
                  f"{max(100 * (b['acc'] - a['acc']) for a, b in zip(PILOT[0::2], PILOT[1::2])):.2f}",
    "p60_t1": eff_str(P60["t1"]), "p60_t1_n": str(P60["t1"]["n"]), "p60_t2": eff_str(P60["t2"]), "p60_t2_n": str(P60["t2"]["n"]),
    "c1_train_final": pct(CURVES["c1_train"][-1], 2), "w32_train_final": pct(CURVES["cos_train"][-1], 2),
    # measures
    "cpu_name": ENV["cpu"], "tf": ENV["tensorflow"], "keras": ENV["keras"],
    "sym_err": f"{sym_err:.0e}",
    # tables
    "index_rows": index_table(), "c1_rows": c1_table(), "width_rows": width_table(),
    "factorial_rows": factorial_table(), "first_rows": first_table(),
    "rf_rows": rf_table(), "mlp_rows": mlp_table(),
    "img_a": IMG["a"], "img_f": IMG["f"], "img_k": IMG["k"],
}

DATA = {
    "arch": ARCH, "c1fixed": {k: S["C1"][k] for k in ("acc", "cpu")}, "ceiling": CEIL,
    "eff": EFF, "comp": COMP, "sweep": SWEEP, "curves": CURVES, "points": POINTS, "front": FRONT, "rf": RF,
    "img_a": IMG["a"], "ftc": FTC, "w32": {"acc": w32["acc"]},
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
print("check:", {k: T[k] for k in ("lead_id", "lead_acc", "c1_acc", "gap_d", "gap_lo", "gap_hi", "half_d", "w8_d",
                                    "sep_eff", "dil_eff", "rn20_eff", "xcp_eff", "p3_vs_w32", "ls_own", "center_eff",
                                    "p60_t1", "p60_t2", "fk_min", "fk_max")})
print("front params:", FRONT["params"])
print("front cpu:", FRONT["cpu"])
