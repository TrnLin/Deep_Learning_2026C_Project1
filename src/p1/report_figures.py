"""Figures for the report notebook. Each figure is one call, so the exported PDF stays short.

Numbers behind the figures are the ones printed in notebooks/01_eda.ipynb; the code mirrors its cells.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .config import CLASSES

INK, INK_2, GRID, SERIES, JUNK_COLOUR = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834"
EDA_SEED = 19  # the seed notebook 01 uses

STYLE = {
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2,
}


def _save(fig, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # dpi passed explicitly: _save runs after the rc_context(STYLE) block, so savefig.dpi would fall back to 110
        fig.savefig(path, dpi=STYLE["savefig.dpi"], bbox_inches="tight", facecolor="white")
    return fig


def eda_junk(X, y, seed=EDA_SEED):
    """The junk detector of 01 §6.1 and §6.3 on the whole file.

    PCA-50, k-means with 30 clusters, clusters with label evenness >= 0.97 are junk, then a logistic
    regression on the PCA components scores each image out of fold (3,126 images score > 0.5).
    Returns a dict with the components `Z`, the per-cluster `evenness` and the `score` of every image.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .junk import label_evenness

    flat = X.reshape(len(X), -1)
    # fit() then transform(), as 01 does: fit_transform() differs in float rounding, and k-means then
    # finds 6 junk clusters instead of 7.
    Z = PCA(n_components=50, random_state=seed).fit(flat).transform(flat)
    clusters = KMeans(n_clusters=30, n_init=4, random_state=seed).fit_predict(Z)
    evenness = np.array([label_evenness(y[clusters == k]) for k in range(30)])
    seed_junk = np.isin(clusters, np.flatnonzero(evenness >= 0.97)).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    score = cross_val_predict(model, Z, seed_junk, cv=cv, method="predict_proba")[:, 1]
    return {"Z": Z, "evenness": evenness, "score": score}


def eda_junk_scores(X, y, seed=EDA_SEED):
    """Junk score for every image (01 §6.3); see `eda_junk`."""
    return eda_junk(X, y, seed)["score"]


def junk_evidence(y, junk, seed=EDA_SEED, path=None):
    """F2.4: (a) label evenness of the 30 clusters; (b) PCA-50 logistic accuracy on all / not flagged / flagged images.

    `junk` is the dict returned by `eda_junk`.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    flagged = junk["score"] > 0.5
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    pred = cross_val_predict(model, junk["Z"], y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    acc = [(pred == y).mean(), (pred[~flagged] == y[~flagged]).mean(), (pred[flagged] == y[flagged]).mean()]

    ev = np.sort(junk["evenness"])[::-1]
    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
        ax_a.bar(np.arange(1, 31), ev, width=0.75, color=np.where(ev >= 0.97, JUNK_COLOUR, SERIES))
        ax_a.axhline(0.97, color=INK_2, lw=1, ls="--")
        ax_a.set_ylim(0, 1.05)
        ax_a.set_xlim(0.3, 30.7)
        ax_a.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax_a.set_xlabel("cluster, sorted by evenness")
        ax_a.set_ylabel("label evenness")
        ax_a.set_title("(a) Label evenness of 30 clusters", loc="left")
        ax_a.grid(axis="x", visible=False)

        names = ["all", "not flagged", "flagged\nas junk"]
        ax_b.bar(names, acc, width=0.6, color=[SERIES, SERIES, JUNK_COLOUR])
        ax_b.axhline(1 / 9, color=INK_2, lw=1, ls="--")
        for i, a in enumerate(acc):
            ax_b.annotate(f"{a:.1%}", (i, a), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK_2)
        ax_b.set_ylim(0, 0.75)
        ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax_b.set_ylabel("label accuracy")
        ax_b.set_title("(b) Accuracy of a simple classifier", loc="left")
        ax_b.grid(axis="x", visible=False)
        fig.tight_layout(w_pad=2)
    return _save(fig, path)


def values_and_classes(X, y, path=None):
    """F2.1: (a) images per class with an equal-share line; (b) histogram of all pixel values."""
    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})

        counts = np.array([(y == c).sum() for c in CLASSES])
        ax_a.bar(CLASSES, counts, width=0.7, color=SERIES)
        ax_a.axhline(len(y) / len(CLASSES), color=INK_2, lw=1, ls="--")
        for i, n in enumerate(counts):
            ax_a.annotate(f"{n:,}", (i, n), xytext=(0, 2), textcoords="offset points",
                          ha="center", fontsize=6.5, color=INK_2)
        ax_a.set_ylim(0, counts.max() * 1.13)
        ax_a.set_xlabel("class")
        ax_a.set_ylabel("images")
        ax_a.set_title("(a) Images per class", loc="left")
        ax_a.grid(axis="x", visible=False)

        values = X.ravel()
        ax_b.hist(values, bins=np.linspace(0, 1, 101), color=SERIES, log=True)
        median, p95 = np.quantile(values, [0.5, 0.95])
        for v, name in [(median, "median"), (p95, "95th pct")]:
            ax_b.axvline(v, color=INK_2, lw=1, ls="--")
            ax_b.annotate(f"{name} {v:.2f}", (v, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                          textcoords="offset points", fontsize=6.5, color=INK_2)
        ax_b.set_xlim(0, 1.0)
        ax_b.set_xlabel("pixel value")
        ax_b.set_ylabel("pixels (log scale)")
        ax_b.set_title("(b) All pixel values", loc="left")
        ax_b.grid(axis="x", visible=False)

        fig.tight_layout(w_pad=2)
    return _save(fig, path)


def class_gallery(X, y, junk_score, per_class=8, seed=EDA_SEED, path=None):
    """F2.2: random images per class (one row each); images with junk score > 0.5 get an orange outline."""
    rng = np.random.default_rng(seed)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(per_class * 0.78, len(CLASSES) * 0.8))
        for r, c in enumerate(CLASSES):
            picks = rng.choice(np.flatnonzero(y == c), per_class, replace=False)
            for k, i in enumerate(picks):
                ax = axes[r, k]
                ax.imshow(X[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if junk_score[i] > 0.5:
                    ax.add_patch(Rectangle((-0.5, -0.5), 32, 32, fill=False, ec=JUNK_COLOUR, lw=2.2))
            axes[r, 0].set_ylabel(c, rotation=0, fontsize=10, fontweight="bold", color=INK,
                                  labelpad=10, va="center")
        fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0.05, right=0.99, top=0.99, bottom=0.01)
    return _save(fig, path)


def point_reflect(a):
    """Reflect through pixel (16, 16): out[..., i, j] = a[..., (-i) % 32, (-j) % 32]."""
    n = a.shape[-1]
    neg = (-np.arange(n)) % n
    return a[..., neg, :][..., :, neg]


def dc_and_symmetry(X, index, path=None):
    """F2.3: (a) mean image with (16, 16) marked; (b) one image; (c) |x - point reflection|; (d) |x - rot90(x, 2)|."""
    x = X[index]
    panels = [
        (X.mean(axis=0), "(a) mean of all\nimages", 1, True),
        (x, "(b) one image x\n", 1, True),
        (np.abs(x - point_reflect(x)), f"(c) |x − R(x)|\nmax {np.abs(x - point_reflect(x)).max():.2g}", 0.5, False),
        (np.abs(x - np.rot90(x, 2)), f"(d) |x − rot90(x, 2)|\nmax {np.abs(x - np.rot90(x, 2)).max():.2f}", 0.5, False),
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.4), layout="constrained")
        for ax, (img, title, vmax, cross) in zip(axes, panels):
            im = ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(title, fontsize=7.5, fontweight="normal", loc="left")
            ax.set_xticks([0, 16, 31])
            ax.set_yticks([0, 16, 31])
            ax.tick_params(labelsize=6.5, length=2)
            ax.grid(False)
            if cross:
                ax.plot(16, 16, marker="+", color=JUNK_COLOUR, ms=9, mew=1.6)
        fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04).ax.tick_params(labelsize=6.5)
    return _save(fig, path)


def architecture_rows(model):
    """T4.1 rows: one per Conv-BN-ReLU block, pooling step and head layer, with stage headings.

    Each row is a dict: layer, shape, conv (kernel weights), bn (BatchNorm scale + shift), frozen (BatchNorm
    running mean + variance), dense (kernel + bias), macs; heading rows carry only `layer` and `heading=True`.
    MACs follow `p1.measure.count_macs`: output positions x kernel size, for convolutions and the dense layer.
    """
    import keras

    def shape(layer):
        dims = layer.output.shape[1:]
        return f"{dims[0]:,}" if len(dims) == 1 else "×".join(str(d) for d in dims)

    rows, stage = [], 0
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        if isinstance(layer, keras.layers.Reshape):
            rows.append({"layer": "Input → reshape", "shape": shape(layer)})
        elif isinstance(layer, keras.layers.Conv2D):
            if not rows[-1]["layer"].startswith("Conv"):  # first block of a stage
                stage += 1
                rows.append({"layer": f"Stage {stage} · {layer.filters} filters", "heading": True})
            positions = int(np.prod(layer.output.shape[1:-1]))
            kernel = int(np.prod(layer.kernel.shape))
            rows.append({"layer": f"Conv {'×'.join(map(str, layer.kernel_size))} → BN → ReLU", "shape": shape(layer),
                         "conv": kernel, "macs": positions * kernel})
        elif isinstance(layer, keras.layers.BatchNormalization):
            rows[-1]["bn"] = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
            rows[-1]["frozen"] = sum(int(np.prod(w.shape)) for w in layer.non_trainable_weights)
        elif isinstance(layer, keras.layers.MaxPooling2D):
            rows.append({"layer": f"Max pool {'×'.join(map(str, layer.pool_size))}", "shape": shape(layer)})
        elif isinstance(layer, keras.layers.Flatten):
            rows.append({"layer": "Head", "heading": True})
            rows.append({"layer": "Flatten", "shape": shape(layer)})
        elif isinstance(layer, keras.layers.Dropout):
            rows[-1]["layer"] += f" → Dropout {layer.rate:g}"
        elif isinstance(layer, keras.layers.Dense):
            kernel = int(np.prod(layer.kernel.shape))
            rows.append({"layer": f"Dense, {layer.activation.__name__}", "shape": shape(layer),
                         "dense": layer.count_params(), "macs": kernel})
        elif not isinstance(layer, keras.layers.ReLU):
            raise ValueError(f"no T4.1 row for layer {layer.name} ({type(layer).__name__})")
    return rows


def architecture_table(model_path, manifest_path):
    """T4.1: the submitted model's layers, parameters and MACs, read from the file itself.

    The file's sha256 must match the export manifest, and the table's totals must match both the loaded model
    and the manifest. The model is only loaded (compile=False); nothing is predicted. Returns a pandas Styler.
    """
    import hashlib
    import json

    import keras
    import pandas as pd

    manifest = json.loads(Path(manifest_path).read_text())
    data = Path(model_path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError(f"{model_path} does not match {manifest_path}: sha256 {digest[:12]}…")
    model = keras.models.load_model(model_path, compile=False)
    rows = architecture_rows(model)

    trainable = sum(r.get("conv", 0) + r.get("bn", 0) + r.get("dense", 0) for r in rows)
    frozen = sum(r.get("frozen", 0) for r in rows)
    macs = sum(r.get("macs", 0) for r in rows)
    counted = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    assert trainable == counted == manifest["params_trainable"], (trainable, counted, manifest["params_trainable"])
    assert trainable + frozen == model.count_params() == manifest["params_total"]
    assert macs == manifest["macs"], (macs, manifest["macs"])

    def number(n):
        return f"{n:,}" if n else "–"

    table = pd.DataFrame([{
        "Layer": r["layer"],
        "Output shape": r.get("shape", ""),
        "Trainable": "" if r.get("heading") else (
            f"{r['conv']:,} + {r['bn']:,}" if "conv" in r else number(r.get("dense", 0))),
        "Non-trainable": "" if r.get("heading") else number(r.get("frozen", 0)),
        "MACs": "" if r.get("heading") else number(r.get("macs", 0)),
    } for r in rows] + [{"Layer": f"Total {trainable + frozen:,}", "Output shape": "", "Trainable": f"{trainable:,}",
                         "Non-trainable": f"{frozen:,}", "MACs": f"{macs:,}"}])
    headings = [i for i, r in enumerate(rows) if r.get("heading")]
    total = len(table) - 1
    print(f"{Path(model_path).name}: sha256 {digest[:12]}… matches {Path(manifest_path).name}; "
          f"{len(data) / 1e6:.2f} MB; totals match the loaded model and the manifest")

    def row_style(row):
        if row.name in headings:
            return [f"font-style: italic; color: {INK_2}; background: #f5f5f3; padding-top: 5px"] * len(row)
        if row.name == total:
            return [f"font-weight: bold; border-top: 1.5px solid {INK}"] * len(row)
        return [""] * len(row)

    return (table.style.hide(axis="index").apply(row_style, axis=1)
            .set_properties(subset=["Trainable", "Non-trainable", "MACs"], **{"text-align": "right"})
            .set_properties(subset=["Layer", "Output shape"], **{"text-align": "left"})
            .set_table_styles([
                {"selector": "", "props": f"border-collapse: collapse; font-size: 9pt; color: {INK}; "
                                          "font-variant-numeric: tabular-nums"},
                {"selector": "th", "props": f"border-bottom: 1.5px solid {INK}; padding: 3px 10px; font-weight: bold"},
                {"selector": "th.col_heading", "props": "text-align: right"},
                {"selector": "th.col0, th.col1", "props": "text-align: left"},
                {"selector": "td", "props": f"border-bottom: 1px solid {GRID}; padding: 3px 10px"},
            ]))
