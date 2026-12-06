"""Figures for Section 6 of the report (experiments and results). Each figure is one call.

Accuracies are read from results/runs.jsonl: a configuration is the set of settings that define a run, and a
difference is paired by seed between two configurations, with a 95% t-interval over the pairs. D2 and F6.4 read
the cached reconstructions of p1.phase (cache/, never recomputed) and the dataset, so they need the folder that
holds student_dataset.npz as `root`. Style follows the Section 2 figures (report_figures.py).
"""

import functools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy import stats

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893"  # categorical slots 1-3; GREY for context
MINUS = "−"

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 8.5,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2,
}

# The source-domain setting chosen in Section 6.3 (notebook 05 §3).
SOURCE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
ROTATE = {"rotate": 10}
# A configuration: every setting not given here takes this value.
BASE = {"model": "cnn_base", "args": {}, "epochs": 100, "ls": 0.0, "aug": {}, "wd": 1e-4, "junk": 0.5,
        "supcon": False, "distill": False, "fine_tune": None}


def _save(fig, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=STYLE["savefig.dpi"], bbox_inches="tight", facecolor="white")
    return fig


def _num(x, digits=2, sign=True):
    """Number with a true minus sign, as in the report text."""
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace("-", MINUS)


# ---------------------------------------------------------------- run log

def load_runs(path="results/runs.jsonl"):
    """Fixed-budget runs (cosine schedule, final weights kept) from the run log; early-stopping runs are left out."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("schedule") == "cosine"]


def _config(r):
    return {"model": r["model"], "args": dict(r.get("model_args") or {}), "epochs": r["epochs"],
            "ls": r.get("label_smoothing") or 0.0, "aug": dict(r.get("augment") or {}), "wd": r.get("weight_decay"),
            "junk": r.get("junk_threshold"), "supcon": bool(r.get("supcon_epochs")),
            "distill": bool(r.get("distill_from")), "fine_tune": r.get("fine_tune")}


def by_seed(runs, **settings):
    """{seed: run} for one configuration; a later rerun of the same seed replaces the earlier one."""
    want = dict(BASE, **settings)
    return {r["seed"]: r for r in runs if _config(r) == want}


def acc(run):
    return 100 * run["val"]["acc_all"]


def summary(runs, **settings):
    """Mean and sd of validation accuracy (points), trainable parameters, CPU ms (median over seeds), seeds."""
    seeds = by_seed(runs, **settings)
    if not seeds:
        raise ValueError(f"no runs for {settings}")
    a = np.array([acc(r) for r in seeds.values()])
    cpu = [r["timing_cpu"]["total_ms_median"] for r in seeds.values() if r.get("timing_cpu")]
    return {"acc": a.mean(), "sd": a.std(ddof=1) if len(a) > 1 else 0.0, "n": len(a),
            "params": next(iter(seeds.values()))["params_trainable"], "cpu_ms": np.median(cpu) if cpu else np.nan}


def paired(runs, comparisons):
    """Mean difference A − B in points over seed pairs, pooled over (A, B) configuration pairs, with a 95% t-interval."""
    d = []
    for a, b in comparisons:
        A, B = by_seed(runs, **a), by_seed(runs, **b)
        d += [acc(A[s]) - acc(B[s]) for s in sorted(set(A) & set(B))]
    d = np.array(d)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": d.mean(), "lo": d.mean() - half, "hi": d.mean() + half, "n": len(d)}


# ---------------------------------------------------------------- F6.1

FAMILIES = [  # (label, settings, group)
    ("w8", {"args": {"width": 8}}, "reference"),
    ("w16", {"args": {}}, "reference"),
    ("w24", {"args": {"width": 24}}, "reference"),
    ("w32", {"args": {"width": 32}}, "reference"),
    ("separable w16", {"model": "cnn_sep"}, "own"),
    ("separable w32", {"model": "cnn_sep", "args": {"width": 32}}, "own"),
    ("dilated", {"model": "cnn_dilated"}, "own"),
    ("ResNet-14", {"model": "resnet_small"}, "own"),
    ("ResNet-20", {"model": "resnet_small", "args": {"blocks_per_stage": [3, 3, 3]}}, "own"),
    ("mini-Xception", {"model": "mini_xception"}, "own"),
    ("MobileNetV3-Small", {"model": "mobilenetv3s", "fine_tune": {"after": 20, "learning_rate": 1e-4}}, "pretrained"),
    ("EfficientNet-B0", {"model": "efficientnetb0", "fine_tune": {"after": 20, "learning_rate": 1e-4}}, "pretrained"),
    ("ResNet50", {"model": "resnet50", "fine_tune": {"after": 20, "learning_rate": 1e-4}}, "pretrained"),
]
GROUPS = {"reference": (BLUE, "o", "reference CNN, width w"), "own": (ORANGE, "s", "other architectures"),
          "pretrained": (GREEN, "D", "ImageNet backbones, fine-tuned")}
# label offsets in points (dx, dy, ha) per panel, placed by hand after rendering
F61_OFFSETS = {
    "params": {"w8": (0, -10, "center"), "w16": (-7, 6, "right"), "w24": (-6, 7, "right"),
               "w32": (0, 8, "center"), "separable w16": (-6, 4, "right"), "separable w32": (0, 22, "center"),
               "dilated": (-7, -6, "right"), "ResNet-14": (0, -10, "center"), "ResNet-20": (7, 0, "left"),
               "mini-Xception": (7, 0, "left"), "MobileNetV3-Small": (0, 9, "center"),
               "EfficientNet-B0": (0, -10, "center"), "ResNet50": (-7, 0, "right")},
    "cpu_ms": {"w8": (0, -10, "center"), "w16": (-7, 6, "right"), "w24": (-6, 7, "right"),
               "w32": (0, 8, "center"), "separable w16": (0, -10, "center"), "separable w32": (-7, 2, "right"),
               "dilated": (7, -3, "left"), "ResNet-14": (0, -11, "center"), "ResNet-20": (0, 8, "center"),
               "mini-Xception": (7, 0, "left"), "MobileNetV3-Small": (0, 9, "center"),
               "EfficientNet-B0": (0, -10, "center"), "ResNet50": (-7, 0, "right")},
}
F61_FLOOR = 82.9  # y-axis floor; a model below it is drawn as a triangle on the floor, with its accuracy


def accuracy_vs_cost(runs, path=None):
    """F6.1: validation accuracy against trainable parameters and CPU time; spectrum classifiers, no augmentation."""
    rows = [(label, summary(runs, **s), group) for label, s, group in FAMILIES]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
        for ax, col, xlabel, title in [
            (axes[0], "params", "trainable parameters (log scale)", "(a) Accuracy against size"),
            (axes[1], "cpu_ms", "CPU time for 4,500 images, ms (log scale)", "(b) Accuracy against CPU time"),
        ]:
            ref = [r for r in rows if r[2] == "reference"]
            ax.plot([r[1][col] for r in ref], [r[1]["acc"] for r in ref], color=BLUE, lw=1.5, zorder=2)
            for label, s, group in rows:
                colour, marker, _ = GROUPS[group]
                y, text = s["acc"], label
                if y < F61_FLOOR:  # off the scale: a triangle on the floor, labelled with its accuracy
                    y, text = F61_FLOOR + 0.06, f"{label}, {s['acc']:.2f}% (below the axis)"
                    ax.plot(s[col], y, "v", color=colour, ms=6, mec="white", mew=0.8, zorder=3)
                else:
                    ax.errorbar(s[col], y, yerr=s["sd"], fmt=marker, color=colour, ms=5.5, mec="white", mew=0.8,
                                elinewidth=1, capsize=0, zorder=3)
                dx, dy, ha = F61_OFFSETS[col][label]
                if col == "params" and label == "separable w16":
                    text = "separable\nw16"  # two lines, so it stays inside the axes
                ax.annotate(text, (s[col], y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            va="center", fontsize=7, color=INK_2)
            ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title(title)
        axes[0].set_ylabel("validation accuracy (%)")
        axes[0].set_ylim(F61_FLOOR, 86.2)
        axes[0].set_xlim(2e3, 6e7)
        axes[1].set_xlim(70, 3e4)
        handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=5.5, label=l) for c, m, l in GROUPS.values()]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, path), rows


# ---------------------------------------------------------------- F6.2

def _cells():
    """The 2 × 2 × 2 design of notebook 02: input (full / half), head (Flatten / GAP), width (16 / 8)."""
    out = []
    for model in ("cnn_base", "cnn_half"):
        for head in (None, "gap"):
            for width in (None, 8):
                args = {}
                if head:
                    args["head"] = head
                if width:
                    args["width"] = width
                out.append({"model": model, "args": args})
    return out


def _with(cfg, **kw):
    out = dict(cfg)
    for k, v in kw.items():
        out[k] = dict(out.get(k, {}), **v) if k == "args" else v
    return out


def ablation_sets():
    """The comparisons of Figure F6.2 as {panel: [(label, [(A, B), ...]), ...]}; every difference is A − B."""
    cells = _cells()
    flatten = [c for c in cells if "head" not in c["args"]]
    full = [c for c in cells if c["model"] == "cnn_base"]
    w16 = [c for c in cells if "width" not in c["args"]]
    tier1 = cells + [{"model": "mlp", "args": {}}, {"args": {"width": 24}}, {"args": {"width": 32}}]
    own = [{"args": {"width": 24}}, {"args": {"width": 32}}, {"args": {"width": 40}},
           {"model": "cnn_center", "args": {"width": 32}}]
    ls32 = {"args": {"width": 32}, "ls": 0.05}
    rot = dict(ls32, aug=ROTATE)
    final = dict(ls32, aug=SOURCE)
    return {
        "(a) Without augmentation": [
            ("GAP head instead of Flatten", [(_with(c, args={"head": "gap"}), c) for c in flatten]),
            ("Half-plane input (17 rows)", [(dict(c, model="cnn_half"), c) for c in full]),
            ("Width 8 instead of 16", [(_with(c, args={"width": 8}), c) for c in w16]),
            ("Label smoothing, ε = 0.05", [(dict(c, ls=0.05), c) for c in own]),
            ("100 instead of 60 epochs", [(dict(c, epochs=100), dict(c, epochs=60)) for c in tier1]),
            ("5 × 5 kernels (width 16)", [({"args": {"kernel_size": 5}}, {"args": {}})]),
            ("Width 40 instead of 32", [({"args": {"width": 40}}, {"args": {"width": 32}})]),
        ],
        "(b) Augmentation in spectrum space, width 32 with label smoothing": [
            ("Rotation ±10°", [(rot, ls32)]),
            ("Mixup 0.2", [(dict(ls32, aug={"mixup": 0.2}), ls32)]),
            ("Mixup on top of rotation", [(dict(ls32, aug={"rotate": 10, "mixup": 0.2}), rot)]),
            ("±15° instead of ±10°", [(dict(ls32, aug={"rotate": 15}), rot)]),
            ("Dropout 0.5, with rotation", [(_with(rot, args={"dropout": 0.5}), rot)]),
            ("Weight decay 1e-2, with rotation", [(dict(rot, wd=0.01), rot)]),
            ("Weight decay 5e-2, with rotation", [(dict(rot, wd=0.05), rot)]),
        ],
        "(c) On the reference CNN with source-domain augmentation": [
            ("No junk cleaning", [(dict(final, junk=None), final)]),
            ("No label smoothing", [(dict(final, ls=0.0), final)]),
            ("No weight decay", [(dict(final, wd=0.0), final)]),
            ("No dropout", [(_with(final, args={"dropout": 0.0}), final)]),
            ("ELU instead of ReLU", [(_with(final, args={"activation": "elu"}), final)]),
            ("SELU instead of ReLU", [(_with(final, args={"activation": "selu"}), final)]),
            ("200 instead of 100 epochs", [(dict(final, epochs=200), final)]),
        ],
    }


def ablations(runs, path=None):
    """F6.2: paired differences with 95% intervals, the value of each printed beside it."""
    sets = ablation_sets()
    results = {panel: [(label, paired(runs, comps)) for label, comps in items] for panel, items in sets.items()}
    sizes = [len(v) for v in results.values()]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(sizes), 1, figsize=(7.2, 0.22 * sum(sizes) + 1.1), sharex=True,
                                 gridspec_kw={"height_ratios": sizes, "hspace": 0.45})
        for ax, (panel, items) in zip(axes, results.items()):
            y = np.arange(len(items))[::-1]
            for yi, (label, r) in zip(y, items):
                clear = r["lo"] > 0 or r["hi"] < 0
                ax.plot([r["lo"], r["hi"]], [yi, yi], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot(r["mean"], yi, "o", ms=5, color=BLUE, mfc=BLUE if clear else "white", mew=1.4, zorder=3)
                text = f"{_num(r['mean'])} [{_num(r['lo'])}, {_num(r['hi'])}]   n = {r['n']}"
                ax.annotate(text, (1.01, yi), xycoords=("axes fraction", "data"), va="center", fontsize=7.2,
                            color=INK, family="DejaVu Sans")
            ax.axvline(0, color=INK_2, lw=0.9, zorder=1)
            ax.set_yticks(y, [label for label, _ in items])
            ax.set_ylim(-0.6, len(items) - 0.4)
            ax.grid(axis="y", visible=False)
            ax.set_title(panel, fontsize=8.5)
        axes[-1].set_xlabel("difference in validation accuracy, points (filled: interval excludes zero)")
        axes[-1].set_xlim(-1.9, 1.9)
        axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _num(v, 1) if v else "0"))
        fig.subplots_adjust(right=0.74)
    return _save(fig, path), results


# ---------------------------------------------------------------- F6.7

def width_with_source(runs, path=None):
    """F6.7: accuracy against parameters by width, with source-domain augmentation and without augmentation."""
    src = [(f"w{w}", summary(runs, args={"width": w}, ls=0.05, aug=SOURCE))
           for w in (16, 20, 24, 32, 48)]
    narrow = summary(runs, args={"width": 32, "stage_filters": [32, 64, 64]}, ls=0.05, aug=SOURCE)
    none = [(f"w{w}", summary(runs, args={"width": w} if w != 16 else {})) for w in (8, 16, 24, 32)]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 2.9))
        for series, colour, name in [(none, GREY, "no augmentation, no label smoothing"),
                                     (src, BLUE, "source-domain augmentation, label smoothing")]:
            xs = [s["params"] for _, s in series]
            ax.plot(xs, [s["acc"] for _, s in series], color=colour, lw=1.5, zorder=2, label=name)
            for label, s in series:
                ax.errorbar(s["params"], s["acc"], yerr=s["sd"], fmt="o", color=colour, ms=5, mec="white", mew=0.8,
                            elinewidth=1, capsize=0, zorder=3)
                ax.annotate(label, (s["params"], s["acc"]), xytext=(0, 8 if colour == BLUE else -13),
                            textcoords="offset points", ha="center", fontsize=7, color=INK_2)
        ax.errorbar(narrow["params"], narrow["acc"], yerr=narrow["sd"], fmt="s", color=BLUE, mfc="white", ms=5,
                    mew=1.3, elinewidth=1, capsize=0, zorder=3)
        ax.annotate("w32 with 64 filters in stage 3", (narrow["params"], narrow["acc"]), xytext=(4, -12),
                    textcoords="offset points", ha="left", fontsize=7, color=INK_2)
        ax.set_xscale("log")
        ticks = [1e4, 2e4, 5e4, 1e5, 2e5, 4e5]
        ax.set_xticks(ticks, [f"{t / 1e3:,.0f}k" for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("trainable parameters (log scale)")
        ax.set_ylabel("validation accuracy (%)")
        ax.set_ylim(82.8, 88.2)
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)
        fig.tight_layout()
    return _save(fig, path), {"source": src, "stage3_64": narrow, "none": none}


# ---------------------------------------------------------------- D2 and F6.4 (need the dataset and cache/)

@functools.lru_cache(maxsize=2)
def _sources(root):
    import os
    import sys

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    cwd = Path.cwd()
    os.chdir(root)  # p1.config.find_root() starts from the working directory
    try:
        from p1.config import CLASSES, JUNK_THRESHOLD
        from p1.phase import sources_for_part
        from p1.runner import prepare_data

        data = prepare_data()
        found = sources_for_part(data.X, data.split, "train")  # reads cache/, recomputes nothing
        clean = data.junk["train"] <= JUNK_THRESHOLD
    finally:
        os.chdir(cwd)
    train = data.split.train
    return {"x": data.X[train], "y": np.array(list(CLASSES))[data.y[train]], "src": found["sources"],
            "error": found["error"], "clean": clean, "classes": CLASSES}


def _image(ax, img, cmap, title=None):
    ax.imshow(img, cmap=cmap, vmin=0, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(True), side.set_color(GRID)
    if title:
        ax.set_title(title, fontsize=7.5, fontweight="normal", loc="center", color=INK)


def method_strip(root, path=None, cls="e", pick=0, seed=19):
    """D2: phase retrieval and source-domain augmentation on one training image, as a row of panels."""
    import tensorflow as tf

    from p1.augment import redraw
    from p1.phase import MAX_ROUND_TRIP, spectrum

    d = _sources(root)
    ok = np.flatnonzero((d["y"] == cls) & d["clean"] & (d["error"] <= MAX_ROUND_TRIP))
    i = int(ok[pick])
    digit = tf.constant(d["src"][i:i + 1])
    variant = redraw(digit, tf.random.experimental.stateless_split([seed, 1], num=7), SOURCE)
    panels = [(d["x"][i], "gray", "given spectrum"), (d["src"][i], "gray_r", "recovered digit"),
              (variant.numpy()[0], "gray_r", "changed digit"), (spectrum(variant).numpy()[0], "gray", "its exact spectrum")]
    steps = [f"HIO in a 22 × 22 box,\n12 log ranges × 8 starts\n(fit error {d['error'][i]:.4f})",
             "turn, shear, scale,\nelastic field;\nredraw at 3×",
             "forward model:\nminmax(log(1 + |F|))"]
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.2, 1.75))
        size, left = 0.11, 0.015
        gap = (1 - 2 * left - 4 * size) / 3
        for k, (img, cmap, title) in enumerate(panels):
            x0 = left + k * (size + gap) * 1.0
            ax = fig.add_axes((x0, 0.08, size, 0.72))
            _image(ax, img, cmap, title)
            if k < 3:
                fig.patches.append(FancyArrowPatch(
                    (x0 + size + 0.008, 0.44), (x0 + size + gap - 0.008, 0.44), transform=fig.transFigure,
                    arrowstyle="-|>", mutation_scale=9, color=INK_2, lw=1))
                fig.text(x0 + size + gap / 2, 0.52, steps[k], ha="center", va="bottom", fontsize=6.6, color=INK_2)
        fig.text(left + 0.5 * (size + gap) + size / 2, 0.97, "phase retrieval (Section 6.4)", ha="center", va="top",
                 fontsize=7.5, color=INK, fontweight="bold")
        fig.text(left + 2 * (size + gap) + size / 2, 0.97, "source-domain augmentation (Section 6.3)",
                 ha="center", va="top", fontsize=7.5, color=INK, fontweight="bold")
    return _save(fig, path), {"index_in_train_part": i, "class": cls, "fit_error": float(d["error"][i])}


DIGITS = {"a": "0", "b": "2", "c": "3", "d": "4", "e": "5", "f": "6", "g": "7", "h": "8", "k": "9", "junk": "1"}


def recovered_digits(root, path=None, per_class=4, seed=19):
    """F6.4: recovered digits by class, one column per class, junk-flagged images in the last column."""
    d = _sources(root)
    rng = np.random.default_rng(seed)
    groups = [(c, np.flatnonzero((d["y"] == c) & d["clean"])) for c in d["classes"]]
    groups.append(("junk", np.flatnonzero(~d["clean"])))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(per_class, len(groups), figsize=(7.2, 0.66 * per_class + 0.35))
        for c, (name, idx) in enumerate(groups):
            for r, i in enumerate(rng.choice(idx, per_class, replace=False)):
                _image(axes[r, c], d["src"][i], "gray_r")
                for side in axes[r, c].spines.values():
                    side.set_visible(False)
            axes[0, c].set_title(f"{name} = {DIGITS[name]}", fontsize=8, fontweight="bold", loc="center", color=INK)
        fig.subplots_adjust(wspace=0.08, hspace=0.08, left=0.01, right=0.99, top=0.9, bottom=0.01)
    return _save(fig, path)


HISTORY = Path("results/report/history")
EPOCH_PILOT = {  # seed 19, no augmentation, no label smoothing (notebook 02 §6); runs.jsonl rows 17-20
    "width 16": {60: "20261116-150117_cnn_base_6d2228b3", 100: "20261116-145814_cnn_base_f9fd0f13"},
    "width 32": {60: "20261116-150154_cnn_base_b0f5410e", 100: "20261116-145814_cnn_base_88ccac96"},
}
REGIMES = {  # width 32, label smoothing 0.05, seeds 19-21 (results/report/README.md)
    "no augmentation": ["20261118-102329_cnn_base_1a1719fc", "20261118-103119_cnn_base_27329ef1",
                        "20261118-103911_cnn_base_30a29d1c"],
    "spectrum rotation \u00b110\u00b0": ["20261119-075715_cnn_base_24742d0d", "20261119-100421_cnn_base_94c91c2b",
                                   "20261119-100421_cnn_base_1d863d35"],
    "source-domain augmentation": ["20261120-172448_cnn_base_7abc102c", "20261120-172956_cnn_base_7921e7e5",
                                   "20261120-172956_cnn_base_3b2c2f83"],
}
REGIME_COLOURS = [GREY, ORANGE, BLUE]


def _history(run_id, folder=HISTORY):
    return json.loads((Path(folder) / f"{run_id}.json").read_text())


def epoch_pilot(path=None, folder=HISTORY, floor=0.70):
    """F5.1: validation accuracy per epoch at 60 and 100 epochs (cosine schedule), seed 19, widths 16 and 32."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
        for ax, (name, runs) in zip(axes, EPOCH_PILOT.items()):
            for (epochs, run_id), colour in zip(sorted(runs.items()), (ORANGE, BLUE)):
                va = np.array(_history(run_id, folder)["val_accuracy"])
                ax.plot(np.arange(1, len(va) + 1), 100 * va, color=colour, lw=1.5, label=f"{epochs} epochs")
                ax.annotate(f"{100 * va[-1]:.2f}%", (len(va), 100 * va[-1]),
                            xytext=(3, 0) if epochs == 100 else (0, 8), ha="left" if epochs == 100 else "center",
                            textcoords="offset points", fontsize=7, color=INK_2, va="center")
            ax.set_title(f"Reference CNN, {name}")
            ax.set_xlabel("epoch")
            ax.set_xlim(0, 112)
        axes[0].set_ylabel("validation accuracy (%)")
        axes[0].set_ylim(100 * floor, 88)
        axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
        fig.tight_layout()
    return _save(fig, path)


def learning_curves(path=None, folder=HISTORY):
    """F6.6: training accuracy, validation accuracy and validation loss per epoch, mean of three seeds per regime."""
    keys = [("accuracy", "(a) Training accuracy (%)", 100), ("val_accuracy", "(b) Validation accuracy (%)", 100),
            ("val_loss", "(c) Validation loss", 1)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
        for (key, title, scale), ax in zip(keys, axes):
            for (name, run_ids), colour in zip(REGIMES.items(), REGIME_COLOURS):
                curves = np.array([_history(r, folder)[key] for r in run_ids]) * scale
                ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(axis=0), color=colour, lw=1.4, label=name)
            ax.set_title(title)
            ax.set_xlabel("epoch")
        axes[0].set_ylim(70, 101)
        axes[1].set_ylim(70, 89)
        axes[2].set_ylim(0.4, 1.6)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, path)


B2_CURVES = "results/b2-learning-curves"


def b2_learning_curves(path=None, folder=B2_CURVES):
    """F5.1: B2's learning curves, from a logged re-run of seed 19 (scripts/research/b2_stages_logged.py and
    b2_finetune_logged.py); the original runs kept no per-epoch history. Validation part only."""
    stages = json.loads((Path(folder) / "stages_s19.json").read_text())
    tune = json.loads((Path(folder) / "finetune_s19.json").read_text())["log"]
    s1 = [e for e in stages["stage1"] if "fit_err_val" in e]
    s2 = stages["stage2"]
    series = {"train": (GREY, "training"), "val": (BLUE, "validation"), "nj": (GREEN, "validation, non-junk"),
              "noisy": (ORANGE, "noisy validation digits (σ = 0.05)")}

    def line(ax, x, y, key):
        colour, name = series[key]
        ax.plot(x, y, color=colour, lw=1.4, label=name)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5))
        ax = axes[0]
        x = [e["epoch"] for e in s1]
        line(ax, x, [1000 * e["fit_err_train"] for e in s1], "train")
        line(ax, x, [1000 * e["fit_err_val"] for e in s1], "val")
        ax.set_title("(a) Guesser\nfit error (×10⁻³)")
        ax.set_xlabel("epoch, stage 1")
        ax = axes[1]
        x = [e["epoch"] for e in s2]
        line(ax, x, [100 * e["train_acc"] for e in s2], "train")
        line(ax, x, [100 * e["val_acc"] for e in s2], "val")
        line(ax, x, [100 * e["val_acc_nj"] for e in s2], "nj")
        ax.set_ylim(84, 100.5)
        ax.set_title("(b) Reader\naccuracy (%)")
        ax.set_xlabel("epoch, stage 2")
        ax = axes[2]
        line(ax, x, [e["train_ce"] for e in s2], "train")
        line(ax, x, [e["val_ce"] for e in s2], "val")
        line(ax, x, [e["val_ce_nj"] for e in s2], "nj")
        best = min(s2, key=lambda e: e["val_ce"])
        ax.plot(best["epoch"], best["val_ce"], "o", ms=4, color=BLUE, mfc="white", mew=1.2, zorder=3)
        ax.set_ylim(0, 0.6)
        ax.set_title("(c) Reader\nloss (cross-entropy)")
        ax.set_xlabel("epoch, stage 2")
        ax = axes[3]
        x = [e["epoch"] for e in tune]
        line(ax, x, [100 * e["val_acc"] for e in tune], "val")
        line(ax, x, [100 * e["noisy_acc"] for e in tune], "noisy")
        ax.set_ylim(75, 90)
        ax.set_xticks([0, 4, 8, 12])
        ax.set_title("(d) Fine-tune\naccuracy (%)")
        ax.set_xlabel("epoch, fine-tune")
        handles = [plt.Line2D([], [], color=c, lw=1.4) for c, _ in series.values()]
        fig.legend(handles, [n for _, n in series.values()], loc="lower center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
    numbers = {"fit_error_last": (s1[-1]["fit_err_train"], s1[-1]["fit_err_val"]),
               "reader_last": {k: s2[-1][k] for k in ("train_acc", "val_acc", "val_acc_nj", "train_ce", "val_ce")},
               "reader_best_val_loss": (best["epoch"], best["val_ce"]),
               "finetune_val_correct": (round(tune[0]["val_acc"] * 4500), round(tune[-1]["val_acc"] * 4500)),
               "finetune_noisy_acc": (tune[0]["noisy_acc"], tune[-1]["noisy_acc"])}
    return _save(fig, path), numbers


def rotation_grid(root, path=None, degrees=10):
    """F6.3: one training spectrum per class, as given and turned by -10 and +10 degrees about pixel (16, 16)."""
    import math

    import tensorflow as tf

    from p1.augment import rotate, settle

    d = _sources(root)
    picks = [int(np.flatnonzero((d["y"] == c) & d["clean"])[0]) for c in d["classes"]]
    x = tf.constant(d["x"][picks])
    rows = {"given": x.numpy()}
    for sign in (-1, 1):
        angle = tf.fill([len(picks)], math.radians(sign * degrees))
        rows[f"{MINUS if sign < 0 else '+'}{degrees}\u00b0"] = settle(rotate(x, angle)).numpy()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), len(picks), figsize=(7.2, 0.8 * len(rows) + 0.3))
        for r, (name, imgs) in enumerate(rows.items()):
            for c in range(len(picks)):
                _image(axes[r, c], imgs[c], "gray")
                if r == 0:
                    axes[r, c].set_title(d["classes"][c], fontsize=8, fontweight="bold", loc="center", color=INK)
            axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7.5, color=INK_2)
        fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0.07, right=0.995, top=0.9, bottom=0.01)
    return _save(fig, path)


def augmentation_grid(root, path=None, variants=2, seed=19):
    """F6.5: one training image per class: its spectrum, recovered digit, and redrawn variants with their spectra."""
    import tensorflow as tf

    from p1.augment import redraw
    from p1.phase import MAX_ROUND_TRIP, spectrum

    d = _sources(root)
    picks = [int(np.flatnonzero((d["y"] == c) & d["clean"] & (d["error"] <= MAX_ROUND_TRIP))[1]) for c in d["classes"]]
    digits = tf.constant(d["src"][picks])
    rows = [("given\nspectrum", d["x"][picks], "gray"), ("recovered\ndigit", d["src"][picks], "gray_r")]
    for k in range(variants):
        v = redraw(digits, tf.random.experimental.stateless_split([seed, 10 + k], num=7), SOURCE)
        rows += [(f"variant {k + 1}", v.numpy(), "gray_r"), ("its\nspectrum", spectrum(v).numpy(), "gray")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), len(picks), figsize=(7.2, 0.78 * len(rows) + 0.3))
        for r, (name, imgs, cmap) in enumerate(rows):
            for c in range(len(picks)):
                _image(axes[r, c], imgs[c], cmap)
                if r == 0:
                    axes[r, c].set_title(d["classes"][c], fontsize=8, fontweight="bold", loc="center", color=INK)
            axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7.5, color=INK_2)
        fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0.08, right=0.995, top=0.94, bottom=0.01)
    return _save(fig, path)


B2_PAGE_DATA = Path("personal/pages/neurohio-b2-explained/src_data/page_data.json")


def fit_error_bands(path=None, page_data=B2_PAGE_DATA):
    """F6.8: accuracy on non-junk validation images by B2's fit error e, B2 against the spectrum CNN.

    The bands come from personal/pages/neurohio-b2-explained/extract.py, run on the submitted B2 file
    (3,963 of 4,500 correct) and the width-32 spectrum CNN, seed 19 (3,936).
    """
    data = json.loads(Path(page_data).read_text())
    bands = [b for b in data["buckets"] if b["n"]]
    labels = [f"{b['lo']:g}\u2013{b['hi']:g}" for b in bands]
    y = np.arange(len(bands))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 2.5))
        for b, yi in zip(bands, y):
            ax.plot([100 * b["cnn"], 100 * b["b2"]], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.plot([100 * b["cnn"] for b in bands], y, "o", color=GREY, ms=6, label="spectrum CNN, width 32", zorder=2)
        ax.plot([100 * b["b2"] for b in bands], y, "o", color=BLUE, ms=6, label="B2", zorder=3)
        for b, yi in zip(bands, y):
            ax.annotate(f"n = {b['n']:,}", (1.01, yi), xycoords=("axes fraction", "data"), va="center", fontsize=7,
                        color=INK_2)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_ylabel("fit error e")
        ax.set_xlabel("accuracy on non-junk validation images (%)")
        ax.set_xlim(86, 99)
        ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5)
        fig.tight_layout(rect=(0, 0, 0.9, 1))
    return _save(fig, path), bands


def make_all(out="report/figures", root=None, runs_path="results/runs.jsonl", repo="."):
    """Write every Section 6 figure to `out`. D2, F6.3, F6.4 and F6.5 need `root`, the folder with the dataset."""
    out, repo = Path(out), Path(repo)
    runs = load_runs(runs_path)
    made = {"F6.1": accuracy_vs_cost(runs, out / "F6.1_accuracy_vs_cost.png")[1],
            "F6.2": ablations(runs, out / "F6.2_ablations.png")[1],
            "F6.7": width_with_source(runs, out / "F6.7_width_with_source_augmentation.png")[1],
            "F6.8": fit_error_bands(out / "F6.8_fit_error_bands.png", repo / B2_PAGE_DATA)[1]}
    made["F5.1"] = b2_learning_curves(out / "F5.1_b2_learning_curves.png", repo / B2_CURVES)[1]
    epoch_pilot(out / "epoch_pilot.png", repo / HISTORY)  # not in the report
    learning_curves(out / "F6.6_learning_curves.png", repo / HISTORY)
    if root is not None:
        made["D2"] = method_strip(root, out / "D2_phase_retrieval_and_augmentation.png")[1]
        recovered_digits(root, out / "F6.4_recovered_digits.png")
        rotation_grid(root, out / "F6.3_spectrum_rotation.png")
        augmentation_grid(root, out / "F6.5_source_augmentation.png")
    plt.close("all")
    return made
