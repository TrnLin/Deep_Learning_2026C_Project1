"""Figures for Section 7 of the report (evaluation and error analysis of NeuroHIO B2). Each figure is one call.

All three figures use the validation part only; the hold-out test part is never read.
* F7.1 and F7.2 read results/b2-validation-eval.json (scripts/evaluate_b2_validation.py: the submitted file, seed 19,
  GPU, batch 1,024). F7.1 and F7.2 also mark the hidden 1s, the non-junk validation images whose offline-recovered
  digit is a single stroke (Section 6.5); that needs the cached reconstructions in <root>/cache/ (never recomputed).
* F7.3 reads results/b2-finetune-shift-robustness.json.
Style follows the Section 6 figures (report_figures_s6.py).
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .report_figures_s6 import BLUE, GREY, GRID, INK, INK_2, MINUS, ORANGE, STYLE, _image, _save

CLASSES = "abcdefghk"
EVAL = "results/b2-validation-eval.json"
SHIFT = "results/b2-finetune-shift-robustness.json"
THIN_STROKE_PX = 1.3  # thin-axis spread below which a recovered digit is a single stroke (notebook 05, Section 6.5)


def load_eval(path=EVAL, root=None):
    """Per-image validation results of the submitted file on the GPU, plus hidden-1 flags if `root` is given."""
    d = json.loads(Path(path).read_text())
    g = d["gpu"]
    s = g["seeds"]["19"]
    out = {"y": np.array([CLASSES.index(c) for c in g["labels"]]),
           "p": np.array([CLASSES.index(c) for c in s["predictions"]]),
           "junk": np.array([c == "1" for c in g["junk_flags"]]),
           "e": np.array(s["fit_error"]), "p_top": np.array(s["prob_top"]),
           "digits": {int(k): np.array(v) for k, v in s["rebuilt_digits_wrong_nonjunk"].items()},
           "device": g["device"]}
    out["hidden"] = hidden_ones(root, out["junk"]) if root is not None else np.zeros_like(out["junk"])
    return out


def hidden_ones(root, junk):
    """Non-junk validation images whose offline-recovered digit is a single stroke (thin-axis spread < 1.3 px)."""
    cached = sorted((Path(root) / "cache").glob("sources_val_ce1ae4ceb3b1_*.npz"))
    if len(cached) != 1:
        raise FileNotFoundError(f"expected one cached validation reconstruction in {root}/cache, found {len(cached)}")
    with np.load(cached[0]) as z:
        s = z["sources"].astype(np.float64)
    w = s.reshape(len(s), -1)
    w = w / w.sum(axis=1, keepdims=True)
    r, c = (g.ravel() for g in np.mgrid[0:32, 0:32])
    mr, mc = w @ r, w @ c
    vrr, vcc, vrc = w @ r ** 2 - mr ** 2, w @ c ** 2 - mc ** 2, w @ (r * c) - mr * mc
    thin = np.sqrt(np.maximum((vrr + vcc) / 2 - np.sqrt(((vrr - vcc) / 2) ** 2 + vrc ** 2), 0))
    return ~junk & (thin < THIN_STROKE_PX)


def error_groups(ev):
    """Masks of the non-junk errors: f<->k swaps, hidden 1s, and the rest."""
    f, k = CLASSES.index("f"), CLASSES.index("k")
    err = ~ev["junk"] & (ev["y"] != ev["p"])
    fk = err & (((ev["y"] == f) & (ev["p"] == k)) | ((ev["y"] == k) & (ev["p"] == f)))
    hidden = err & ev["hidden"] & ~fk
    return {"f↔k swaps": fk, "hidden 1s": hidden, "other": err & ~fk & ~hidden}


# ---------------------------------------------------------------- F7.1

def confusion_and_recall(ev, path=None):
    """F7.1: (a) confusion of the non-junk validation images, errors coloured by count; (b) recall per class."""
    nj = ~ev["junk"]
    cm = np.zeros((9, 9), int)
    np.add.at(cm, (ev["y"][nj], ev["p"][nj]), 1)
    recall = 100 * cm.diagonal() / cm.sum(axis=1)
    overall = 100 * cm.trace() / cm.sum()
    off = cm.astype(float)
    np.fill_diagonal(off, np.nan)
    cmap = LinearSegmentedColormap.from_list("errors", ["#ffffff", "#cfe0f7", "#7aa9e6", BLUE, "#14427a"])
    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.15, 1]})
        ax.imshow(np.where(np.isnan(off), 0, off), cmap=cmap, vmin=0, vmax=off[~np.isnan(off)].max(),
                  interpolation="nearest")
        for i in range(9):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color="#f0efec", zorder=2))
            for j in range(9):
                v = cm[i, j]
                if v == 0:
                    continue
                dark = i != j and v >= 0.55 * off[~np.isnan(off)].max()
                ax.text(j, i, f"{v}", ha="center", va="center", fontsize=6.8 if i == j else 7.2, zorder=3,
                        color="white" if dark else (INK_2 if i == j else INK),
                        fontweight="normal" if i == j else "bold")
        ax.set_xticks(range(9), list(CLASSES)), ax.set_yticks(range(9), list(CLASSES))
        ax.tick_params(length=0)
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("predicted class"), ax.set_ylabel("true class")
        ax.set_title("(a) confusion, non-junk images", pad=6)

        y = np.arange(9)
        hard = np.isin(np.array(list(CLASSES)), ["f", "k"])
        bx.hlines(y, 85, recall, color=GRID, lw=1.5, zorder=1)
        bx.plot(recall[~hard], y[~hard], "o", color=GREY, ms=6, zorder=2)
        bx.plot(recall[hard], y[hard], "o", color=ORANGE, ms=6, zorder=3)
        for r, yi in zip(recall, y):
            bx.text(r + 0.45, yi, f"{r:.1f}", ha="left", va="center", fontsize=7, color=INK_2)
        bx.axvline(overall, color=INK_2, lw=0.9, ls=(0, (3, 2)), zorder=0)
        bx.text(overall - 0.3, 4.5, f"all non-junk\n{overall:.2f}%", fontsize=7, color=INK_2, ha="right",
                va="center")
        bx.set_yticks(y, list(CLASSES))
        bx.invert_yaxis()
        bx.set_ylim(8.6, -0.6)
        bx.set_xlim(85, 101)
        bx.set_xticks([85, 90, 95, 100])
        bx.grid(axis="y", visible=False)
        bx.set_xlabel("recall (%)")
        bx.set_title("(b) recall per class", pad=6)
        fig.tight_layout(w_pad=2.5)
    return _save(fig, path), {"confusion_nonjunk": cm, "recall": dict(zip(CLASSES, recall)), "overall": overall}


# ---------------------------------------------------------------- F7.2

def pick_examples(ev, per_group=(4, 2, 4)):
    """The rule stated in the caption: within each error group, the errors with the highest probability for their
    wrong label; ties broken by validation order."""
    out = []
    for (name, mask), n in zip(error_groups(ev).items(), per_group):
        idx = np.flatnonzero(mask)
        order = idx[np.lexsort((idx, -ev["p_top"][idx]))]
        out += [(name, int(i)) for i in order[:n]]
    return out


def misclassified_examples(ev, path=None, data="student_dataset.npz", per_group=(4, 2, 4)):
    """F7.2: chosen non-junk errors by rule; top row the given spectrum, bottom row the Fixer's rebuilt digit."""
    from .data import load_data, make_split  # spectra of the validation part only

    picks = pick_examples(ev, per_group)
    X, y = load_data(data)
    split = make_split(y)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    spectra = X[split.val]
    n = len(picks)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(7.2, 2.55))
        left, right, top = 0.065, 0.005, 0.80
        w = (1 - left - right) / n
        size = w * 0.9
        h = size * 7.2 / 2.55
        groups = {}
        for c, (group, i) in enumerate(picks):
            x0 = left + c * w + (w - size) / 2
            ax = fig.add_axes((x0, top - h, size, h))
            bx = fig.add_axes((x0, top - 2 * h - 0.03, size, h))
            t, p = CLASSES[ev["y"][i]], CLASSES[ev["p"][i]]
            _image(ax, spectra[i], "gray")
            _image(bx, ev["digits"][i], "gray_r")
            ax.set_title(f"{t} → {p}", fontsize=7.5, color=INK, pad=2)
            bx.set_xlabel(f"p {ev['p_top'][i]:.2f}\ne {ev['e'][i]:.4f}", fontsize=6.5, color=INK_2, labelpad=2)
            groups.setdefault(group, []).append(x0)
        for group, xs in groups.items():
            x_a, x_b = xs[0], xs[-1] + size
            fig.lines.append(plt.Line2D([x_a, x_b], [0.935, 0.935], transform=fig.transFigure, color=INK_2, lw=0.8))
            fig.text((x_a + x_b) / 2, 0.95, group, ha="center", va="bottom", fontsize=7.5, color=INK,
                     fontweight="bold")
        fig.text(0.005, top - h / 2, "spectrum", rotation=90, ha="left", va="center", fontsize=7, color=INK_2)
        fig.text(0.005, top - 1.5 * h - 0.03, "rebuilt digit", rotation=90, ha="left", va="center", fontsize=7,
                 color=INK_2)
    return _save(fig, path), [{"group": g, "val_index": i, "true": CLASSES[ev["y"][i]],
                               "predicted": CLASSES[ev["p"][i]], "p": float(ev["p_top"][i]),
                               "e": float(ev["e"][i])} for g, i in picks]


# ---------------------------------------------------------------- F7.3

def robustness(path=None, results=SHIFT):
    """F7.3: non-junk validation accuracy of B2 on redrawn digits, (a) stronger handwriting changes, (b) other changes.

    Lines: the submitted file (Reader fine-tuned) and the same model before the fine-tune.
    """
    d = json.loads(Path(results).read_text())
    cond = {c["name"]: c for c in d["conditions"]}
    models = [("b2_153k100", "B2 before the Reader fine-tune", GREY, "s"),
              ("b2_finetuned", "B2, submitted", BLUE, "o")]
    geo = [("redrawn, unchanged", 0), ("geometry x0.5", 0.5), ("geometry x1", 1), ("geometry x1.5", 1.5),
           ("geometry x2", 2), ("geometry x3", 3)]
    other = [("given spectra", "given spectra"), ("stroke +-0.1", "stroke ±0.1"), ("stroke +-0.2", "stroke ±0.2"), ("ink x0.5", "ink ×0.5"),
             ("ink x2", "ink ×2"), ("noise sigma 0.02", "noise σ 0.02"),
             ("noise sigma 0.05", "noise σ 0.05")]
    with plt.rc_context(STYLE):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.1]})
        xs = [s for _, s in geo]
        for m, label, color, marker in models:
            ys = [100 * cond[n]["accuracy"][m] for n, _ in geo]
            ax.plot(xs, ys, marker=marker, color=color, lw=2, ms=6, label=label, zorder=3 if color == BLUE else 2,
                    markeredgecolor="white", markeredgewidth=1)
        for n, s in geo[2:5]:
            v = 100 * cond[n]["accuracy"]["b2_finetuned"]
            ax.annotate(f"{v:.1f}", (s, v), xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK)
        ax.axvline(1, color=INK_2, lw=0.9, ls=(0, (3, 2)), zorder=0)
        ax.text(1.06, 74, "training\nstrength", fontsize=6.8, color=INK_2, va="bottom")
        ax.set_xticks(xs, ["0", "0.5", "1", "1.5", "2", "3"])
        ax.set_xlabel("strength of the geometric changes (× training)")
        ax.set_ylabel("accuracy, non-junk (%)")
        ax.set_ylim(60, 100)
        ax.set_title("(a) stronger handwriting changes", pad=6)
        ax.legend(frameon=False, loc="lower left", fontsize=7.2)

        y = np.arange(len(other))
        for m, label, color, marker in models:
            vals = [100 * cond[n]["accuracy"][m] for n, _ in other]
            bx.plot(vals, y, marker, color=color, ms=6, zorder=3 if color == BLUE else 2, markeredgecolor="white",
                    markeredgewidth=1, linestyle="none")
        for yi, (n, _) in enumerate(other):
            a, b = (100 * cond[n]["accuracy"][m] for m in ("b2_153k100", "b2_finetuned"))
            bx.hlines(yi, min(a, b), max(a, b), color=GRID, lw=3, zorder=1)
            bx.text(max(a, b) + 0.7, yi, f"{b:.1f}", ha="left", va="center", fontsize=7, color=INK)
        bx.axhline(0.5, color=GRID, lw=0.8, zorder=0)
        bx.set_yticks(y, [lab for _, lab in other])
        bx.invert_yaxis()
        bx.set_xlim(75, 100.5)
        bx.grid(axis="y", visible=False)
        bx.set_xlabel("accuracy, non-junk (%)")
        bx.set_title("(b) changes not seen in training", pad=6)
        fig.tight_layout(w_pad=2.0)
    table = {n: {m: 100 * cond[n]["accuracy"][m] for m, *_ in models} for n in
             [n for n, _ in other[:1]] + [n for n, _ in geo] + [n for n, _ in other[1:]]}
    return _save(fig, path), {"n_images": d["n_images"], "accuracy": table}


def make_all(out="report/figures", root=None, repo="."):
    """Write every Section 7 figure to `out`. `root` holds student_dataset.npz and cache/ (for the hidden 1s)."""
    out, repo = Path(out), Path(repo)
    data = Path(root or repo) / "student_dataset.npz"
    ev = load_eval(repo / EVAL, root)
    made = {"F7.1": confusion_and_recall(ev, out / "F7.1_confusion_and_recall.png")[1],
            "groups": {k: int(v.sum()) for k, v in error_groups(ev).items()},
            "hidden_total": int(ev["hidden"].sum()),
            "hidden_correct": int((ev["hidden"] & (ev["y"] == ev["p"])).sum()),
            "F7.2": misclassified_examples(ev, out / "F7.2_misclassified_examples.png", data)[1],
            "F7.3": robustness(out / "F7.3_robustness.png", repo / SHIFT)[1]}
    plt.close("all")
    return made
