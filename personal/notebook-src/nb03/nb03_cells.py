"""Cells of notebooks/03_tier2.ipynb, section by section. build_nb03.py turns them into the notebook."""

INTRO = r'''# 03 — Modelling, tier 2: architecture families

Working notebook for Project 1 (COSC3007), continuing `02_modelling.ipynb`. It covers tier 2 of
`docs/experiment_plan.md`: other ways to build a CNN for these spectra (separable, dilated and residual
convolutions), then pretrained ImageNet backbones. One section per model, added as each one is run.

**Protocol.** The same for every model (`decision/ADR-fixed-budget-100-epochs.md`, `p1.runner.PROTOCOL`):
100 epochs, AdamW with the learning rate decaying from 1e-3 to 0 along a cosine, final weights kept, no early
stopping; seeds 19, 20 and 21, reported as mean ± sd. The validation images only measure; they steer nothing.
Same split (`ce1ae4ceb3b1`), same junk flags, same measurement code as tier 1. Every model in §1–§3 was first run
under the previous 60-epoch budget, and §4 compares the two budgets; C7 (§5) was added after the switch.

**Comparing with tier 1.** Each tier-2 model is set against the tier-1 models of notebook 02, re-run at the same
100-epoch budget (the table in §0). When a tier-1 model differs from it in one design choice only, the two are
compared **paired by seed** (same seed, same initialisation stream, same batch order), which removes most of the
seed-to-seed noise from the difference.

CPU time is `predict_fn` on the 4,500 validation images in a separate process with no GPU (median of 20
calls). The junk-implied ceiling on all validation images is 90.7%.'''

SETUP = r'''import sys
from pathlib import Path

# Repository root = the folder holding the dataset; the package lives in src/.
ROOT = Path.cwd().resolve()
while not (ROOT / "student_dataset.npz").exists():
    if ROOT.parent == ROOT:
        raise FileNotFoundError("student_dataset.npz not found in this folder or any parent")
    ROOT = ROOT.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

%load_ext autoreload
%autoreload 2

from p1.config import CLASSES, select_gpu
# This notebook only reads results and builds models to inspect them, so it keeps off the GPUs;
# run_parallel() starts its own worker process per GPU for anything not yet logged.
select_gpu(None)

import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from p1.measure import count_macs, count_params, environment_info
from p1.models import build_model
from p1.parallel import run_parallel
from p1.runner import PROTOCOL, PROTOCOL_SEEDS, ExperimentConfig, load_results, prepare_data, run_once

INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK_2,
})
pd.set_option("display.precision", 4)
print(json.dumps(environment_info(), indent=1))'''

HELPERS_MD = r'''## 0. Shared helpers and tier-1 references

`fixed_runs()` loads every fixed-protocol run on this split from `results/runs.jsonl` (tier 1 included), and
`summarise()` gives mean ± sd per configuration. The table at the end lists the tier-1 references. `paired()` takes the differences, seed by seed, between two
configurations, in percentage points, with a 95% t-interval. With 3 seeds the interval is wide; where several
conditions share one design change, their pairs are pooled, as for the factor effects in notebook 02 §9.'''

HELPERS = r'''data = prepare_data()
CEILING = 1 - data.val_junk_flags().mean() * 8 / 9
F, K = CLASSES.index("f"), CLASSES.index("k")


def config_name(model, args, fine_tune=None):
    a = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
    name = model + (f" ({a})" if a else "")
    return name + (f" [fine-tune after {fine_tune['after']}, lr {fine_tune['learning_rate']:g}]" if fine_tune else "")


def fine_tune_of(res):
    """The fine_tune setting per row (None when absent); load_results() flattens it into dotted columns."""
    after, lr = (res[c] if c in res else pd.Series(np.nan, index=res.index) for c in ("fine_tune.after", "fine_tune.learning_rate"))
    return [{"after": int(a), "learning_rate": float(l)} if pd.notna(a) else None for a, l in zip(after, lr)]


def fixed_runs(epochs=PROTOCOL["epochs"]):
    """Every neural run under a fixed-budget cosine protocol on this split (default: the one in force)."""
    res = load_results()
    res = res[(res["split"] == data.split.fingerprint()) & res["params_trainable"].notna()].copy()
    res = res[(res["schedule"] == "cosine") & (res["epochs"] == epochs)].copy()
    res["config"] = [config_name(m, a, ft) for m, a, ft in zip(res["model"], res["model_args"], fine_tune_of(res))]
    res["cpu_ms"] = res["timing_cpu.total_ms_median"]
    conf = res["val.confusion_nonjunk"].map(np.array)
    res["fk_errors"] = conf.map(lambda c: int(c[F, K] + c[K, F]))
    res["nonjunk_errors"] = conf.map(lambda c: int(c.sum() - c.trace()))
    return res


def summarise(res, configs):
    """Mean ± sd over seeds per configuration, in the order given; requires all three protocol seeds."""
    part = res[res["config"].isin(configs)]
    s = (part.groupby("config")
         .agg(seeds=("seed", "nunique"), acc=("val.acc_all", "mean"), sd=("val.acc_all", "std"),
              nonjunk=("val.acc_nonjunk", "mean"), params=("params_trainable", "first"), macs=("macs", "first"),
              cpu_ms=("cpu_ms", "median"), fk=("fk_errors", "mean"), errors=("nonjunk_errors", "mean"))
         .reindex(configs))
    assert (s["seeds"] == len(PROTOCOL_SEEDS)).all(), f"every configuration needs 3 seeds:\n{s['seeds']}"
    return s


def paired(res, a, b):
    """Accuracy of configuration a minus b, per seed, in points."""
    acc = res.pivot_table(index="seed", columns="config", values="val.acc_all")
    return 100 * (acc[a] - acc[b]).dropna()


def t_interval(d):
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    return d.mean(), lo, hi


FMT = {"acc": "{:.2%}", "sd": "{:.2%}", "nonjunk": "{:.2%}", "params": "{:,.0f}", "macs": "{:,.0f}",
       "cpu_ms": "{:,.0f}", "fk": "{:.0f}", "errors": "{:.0f}"}
print(f"split {data.split.fingerprint()}, ceiling {CEILING:.1%}, protocol: cosine {PROTOCOL['epochs']} epochs, "
      f"{len(fixed_runs())} runs logged under it")

TIER1 = ["cnn_base (width=32)", "cnn_base (width=24)", "cnn_base (head=gap)", "cnn_base", "cnn_base (width=8)", "mlp"]
ref = summarise(fixed_runs(), TIER1)
display(ref[["acc", "sd", "nonjunk", "params", "cpu_ms"]].style.format(FMT)
        .set_caption(f"Tier-1 references at the {PROTOCOL['epochs']}-epoch protocol (notebook 02)"))'''

C5_MD = r'''## 1. C5 `cnn_sep`: the C1 layout with depthwise-separable convolutions

**How it works.** A regular 3×3 convolution with $c_{in}$ input and $c_{out}$ output channels learns one
3×3×$c_{in}$ kernel per output channel: $9\,c_{in}c_{out}$ weights. A **depthwise-separable** convolution
splits that into two steps (Chollet & Watson, ch. 9):

1. *depthwise*: each input channel is filtered by its own 3×3 kernel, with no mixing across channels
   ($9\,c_{in}$ weights);
2. *pointwise*: a 1×1 convolution mixes the filtered channels into $c_{out}$ outputs ($c_{in}c_{out}$ weights).

That is $9c_{in} + c_{in}c_{out}$ instead of $9c_{in}c_{out}$, about 8× fewer once $c_{out} \ge 16$, and
the multiply-accumulates (MACs) shrink by the same factor. The assumption is that *where* a pattern sits
(spatial) and *which* channels combine (cross-channel) can be learned separately. Xception and MobileNet are
built on it.

**What changes from C1.** Only the convolution type. `cnn_sep` keeps C1's stages (16-16 / 32-32 / 64), the
BatchNorm → ReLU after each convolution, the 2×2 pooling after each stage, the Flatten head and the dropout.
The first convolution stays a regular `Conv2D`. Its input has one channel, so a separable layer there would
have a single 3×3 depthwise kernel, and its 16 outputs would all be scaled copies of that one filtered map.
Xception keeps regular convolutions at its entry for the same reason.

**Why try it here.** The tier-1 width sweep found that accuracy rises with width from 16 to 32 filters,
but each step roughly doubles parameters and CPU time. If separable layers keep most of the accuracy, a wider
separable network could buy width-32 accuracy for far fewer parameters. Three configurations, each with an
exact tier-1 counterpart that differs only in the convolution type:

| Configuration | Tier-1 counterpart | Question |
|---|---|---|
| `cnn_sep` (width 16, Flatten) | C1 | what does separable cost at the same layout? |
| `cnn_sep` GAP head | `cnn_base` GAP | the smallest version: the Flatten head is 64% of `cnn_sep`'s parameters |
| `cnn_sep` width 32 | `cnn_base` width 32 | can width-32 separable match width-32 regular for a quarter of the parameters? |'''

C5_PARAMS = r'''def breakdown(model):
    """Trainable parameters by layer type, and MACs per image."""
    out = {"conv (regular)": 0, "conv (separable)": 0, "BatchNorm γ/β": 0, "dense head": 0}
    for layer in model.layers:
        n = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        kind = type(layer).__name__
        key = {"Conv2D": "conv (regular)", "SeparableConv2D": "conv (separable)",
               "BatchNormalization": "BatchNorm γ/β", "Dense": "dense head"}.get(kind)
        if key:
            out[key] += n
    out["total trainable"] = count_params(model)["params_trainable"]
    out["MACs per image"] = count_macs(model)
    return out

C5_PAIRS = [  # (tier-2 config args, tier-1 counterpart args)
    ({}, {}),
    ({"head": "gap"}, {"head": "gap"}),
    ({"width": 32}, {"width": 32}),
]
table = {}
for sep_args, base_args in C5_PAIRS:
    table[config_name("cnn_base", base_args)] = breakdown(build_model("cnn_base", **base_args))
    table[config_name("cnn_sep", sep_args)] = breakdown(build_model("cnn_sep", **sep_args))
display(pd.DataFrame(table).style.format("{:,.0f}").set_caption("Trainable parameters by layer type, regular vs separable"))
build_model("cnn_sep").summary()'''

C5_PARAMS_MD = r'''The convolutions shrink from 34,704 to 4,848 weights (×0.14) and the MACs from 7.2 M to 1.2 M per image
(×0.17). The Flatten head is unchanged at 9,225, so it is now most of the model: `cnn_sep` has 14,393 trainable
parameters (×0.33 of C1), and with the GAP head only 5,753. At width 32 the separable model (36,457) is smaller
than C1 at width 16.'''

C5_RUN = r'''C5_GRID = [  # (model, model_args, tag)
    ("cnn_sep", {}, "C5"),
    ("cnn_sep", {"head": "gap"}, "C5+C3"),
    ("cnn_sep", {"width": 32}, "C5+C2"),
]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, a, t in C5_GRID for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]'''

C5_RESULTS_MD = r'''### Results next to tier 1

Mean ± sd over seeds 19–21. `fk` is the mean number of `f`↔`k` confusions on non-junk validation images, and
`errors` the mean number of all non-junk errors (notebook 02 §12 found the `f`↔`k` pair resists width).'''

C5_RESULTS = r'''res = fixed_runs()
C5_ORDER = ["cnn_base (width=32)", "cnn_base (width=24)", "cnn_base (head=gap)", "cnn_base", "cnn_base (width=8)",
            "cnn_base (head=gap, width=8)",
            "cnn_sep (width=32)", "cnn_sep", "cnn_sep (head=gap)"]
c5 = summarise(res, C5_ORDER)
c1 = c5.loc["cnn_base"]
c5["params × C1"] = c5["params"] / c1["params"]
c5["CPU × C1"] = c5["cpu_ms"] / c1["cpu_ms"]
display(c5.drop(columns="seeds").style.format({**FMT, "params × C1": "{:.2f}", "CPU × C1": "{:.2f}"})
        .set_caption("Separable (bottom three) next to the tier-1 width sweep and GAP head"))'''

C5_PAIRED_MD = r'''### Paired by seed: separable minus regular

Each `cnn_sep` configuration against the `cnn_base` configuration with the same width, head and seed. The
last row pools the 9 pairs: the average effect of swapping regular for separable convolutions over these
three layouts.'''

C5_PAIRED = r'''rows = []
pooled = []
for sep_args, base_args in C5_PAIRS:
    a, b = config_name("cnn_sep", sep_args), config_name("cnn_base", base_args)
    d = paired(res, a, b)
    pooled.append(d)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  vs  {b}", **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "params ×": c5.loc[a, "params"] / c5.loc[b, "params"],
                 "CPU ×": c5.loc[a, "cpu_ms"] / c5.loc[b, "cpu_ms"]})
d = pd.concat(pooled)
mean, lo, hi = t_interval(d)
rows.append({"comparison": f"pooled ({len(d)} pairs)", "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]"})
sep_effect = pd.DataFrame(rows).set_index("comparison")
display(sep_effect.style.format({c: "{:+.2f}" for c in sep_effect.columns if c.startswith("seed") or c == "mean"}
                                | {"params ×": "{:.2f}", "CPU ×": "{:.2f}"}, na_rep="")
        .set_caption("Accuracy difference in points (separable minus regular), paired by seed"))

# The width-32 question: the separable model against regular models of similar size.
for a, b in [("cnn_sep (width=32)", "cnn_base"), ("cnn_sep (width=32)", "cnn_base (head=gap)"),
             ("cnn_sep", "cnn_base (width=8)"), ("cnn_sep (head=gap)", "cnn_base (head=gap, width=8)")]:
    m, lo, hi = t_interval(paired(res, a, b))
    print(f"{a:20s} − {b:20s}: {m:+.2f} points [{lo:+.2f}, {hi:+.2f}], "
          f"params {c5.loc[a, 'params']:,.0f} vs {c5.loc[b, 'params']:,.0f}, CPU {c5.loc[a, 'cpu_ms']:.0f} vs {c5.loc[b, 'cpu_ms']:.0f} ms")'''

C5_PLOT_MD = r'''### Accuracy against cost

Configuration means with ±1 sd bars. Blue: tier-1 regular CNNs (full input, Flatten unless marked GAP);
orange: separable. A thin grey line joins each separable model to its regular counterpart (same width and
head).'''

C5_PLOT = r'''short = lambda c: (c.replace("cnn_base", "regular").replace("cnn_sep", "separable").replace(" (", " ")
                   .replace(")", "").replace("head=gap", "GAP").replace("width=", "w").replace(",", ""))
# label offsets in points (dx, dy, ha), per panel, placed by hand so that no two labels collide
OFFSETS = {"params": {"regular w8": (6, -8, "left"), "regular GAP w8": (-7, 0, "right"), "separable": (7, 5, "left"),
                      "separable GAP": (0, -10, "center")},
           "cpu_ms": {"regular w8": (7, 5, "left"), "regular GAP w8": (7, -5, "left")}}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, col, xlabel in [(axes[0], "params", "trainable parameters (log)"),
                        (axes[1], "cpu_ms", "CPU ms for 4,500 images (log)")]:
    for sep_args, base_args in C5_PAIRS:
        a, b = config_name("cnn_sep", sep_args), config_name("cnn_base", base_args)
        ax.plot([c5.loc[b, col], c5.loc[a, col]], [c5.loc[b, "acc"], c5.loc[a, "acc"]], color=GRID, lw=1.2, zorder=1)
    for cfg, r in c5.iterrows():
        colour = S2 if cfg.startswith("cnn_sep") else S1
        ax.errorbar(r[col], r["acc"], yerr=r["sd"], fmt="o", color=colour, ms=6, mec="white", mew=1,
                    elinewidth=1.2, capsize=0, zorder=3)
        dx, dy, ha = OFFSETS[col].get(short(cfg), (7, 0, "left"))
        ax.annotate(short(cfg), (r[col], r["acc"]), textcoords="offset points", xytext=(dx, dy), ha=ha,
                    va="center", fontsize=7.5, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].set_xticks([5e3, 1e4, 2e4, 5e4, 1e5, 2e5])
axes[0].set_xlim(4e3, 4e5)
axes[1].set_xticks([50, 100, 200, 500, 1000])
axes[1].set_xlim(c5["cpu_ms"].min() / 1.5, c5["cpu_ms"].max() * 2)
axes[0].set_ylabel("validation accuracy, all images")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
fig.suptitle("Separable vs regular convolutions (fixed protocol, mean ± sd of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()'''

C5_FIT_MD = r'''### Does separable overfit less or fit less?

The training accuracy on the last epoch (as logged during training, with dropout active) shows whether a
model's lower validation score comes from fitting the training data less (too little capacity) or from
generalising worse. The histories sit in `runs/<run_id>/` of whichever checkout trained them, so the
helper looks in every git worktree of this repository.'''

C5_FIT = r'''import subprocess

def checkouts():
    out = subprocess.run(["git", "-C", str(ROOT), "worktree", "list", "--porcelain"], capture_output=True, text=True).stdout
    return [ROOT] + [Path(l.split(" ", 1)[1]) for l in out.splitlines() if l.startswith("worktree ")]

def history(run_id):
    for root in checkouts():
        path = root / "runs" / run_id / "history.json"
        if path.exists():
            return json.loads(path.read_text())
    return None

fit = res[res["config"].isin(C5_ORDER)].copy()
hists = fit["run_id"].map(history)
fit["train acc (last epoch)"] = hists.map(lambda h: h["accuracy"][-1] if h else np.nan)
fit["train loss"] = hists.map(lambda h: h["loss"][-1] if h else np.nan)
fit["val loss"] = hists.map(lambda h: h["val_loss"][-1] if h else np.nan)
print(f"histories found for {hists.notna().sum()} of {len(fit)} runs")
fit_table = (fit.groupby("config")[["train acc (last epoch)", "val.acc_all", "train loss", "val loss"]].mean()
             .reindex(C5_ORDER).rename(columns={"val.acc_all": "val acc"}))
display(fit_table.style.format({"train acc (last epoch)": "{:.2%}", "val acc": "{:.2%}", "train loss": "{:.3f}", "val loss": "{:.3f}"})
        .set_caption("End of training, mean over 3 seeds"))'''

C5_CPU_MD = r'''### Why `cnn_sep` is slower on CPU despite 6× fewer MACs

MACs count arithmetic, but at these sizes a convolution on CPU is limited by moving its activations
through memory, not by multiplying. A separable layer reads and writes the activations twice (depthwise,
then pointwise) and keeps an extra intermediate tensor, so it can be slower than the regular layer it
replaces. The cell times one regular and one separable layer at each stage's shape, on this machine's CPU,
for one batch of the size `predict_fn` uses (1,024 images). These timings are indicative; the CPU times in
the results table are the measurement of record.'''

C5_CPU = r'''import time

import keras
import tensorflow as tf
from p1.predict import PREDICT_BATCH_SIZE

def layer_ms(layer, shape, repeats=15):
    x = np.random.default_rng(0).random((PREDICT_BATCH_SIZE, *shape), dtype=np.float32)
    model = keras.Sequential([keras.Input(shape), layer])
    f = tf.function(model, autograph=False)
    f(x); f(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter(); f(x).numpy(); times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))

bench = []
for (h, c_in, c_out) in [(32, 16, 16), (16, 16, 32), (16, 32, 32), (8, 32, 64)]:
    reg = keras.layers.Conv2D(c_out, 3, padding="same", use_bias=False)
    sep = keras.layers.SeparableConv2D(c_out, 3, padding="same", use_bias=False)
    t_reg, t_sep = layer_ms(reg, (h, h, c_in)), layer_ms(sep, (h, h, c_in))
    bench.append({"stage shape": f"{h}×{h}, {c_in}→{c_out}", "MACs ratio (sep / reg)": (9 * c_in + c_in * c_out) / (9 * c_in * c_out),
                  "regular ms": t_reg, "separable ms": t_sep, "time ratio (sep / reg)": t_sep / t_reg})
display(pd.DataFrame(bench).set_index("stage shape").style.format("{:.2f}")
        .set_caption(f"One layer, batch of {PREDICT_BATCH_SIZE}, CPU (median of 15 calls)"))'''

C5_FINDINGS = r'''### Findings: C5

__C5_FINDINGS__'''

C8_MD = r'''## 2. C8 `cnn_dilated`: dilated convolutions instead of the late pooling

**How it works.** A dilated (atrous) 3×3 convolution with rate $r$ places its 9 taps $r$ pixels apart: it
covers a $(2r+1)\times(2r+1)$ window with the same 9 weights. Stacking convolutions with growing rates grows
the receptive field quickly *without* pooling, so the feature maps keep their resolution. It is the standard
tool in segmentation (DeepLab) and audio (WaveNet), where every output position matters.

**Why try it here.** In C1, pooling halves the maps after each stage (32 → 16 → 8 → 4), and that is what lets
the last layers see most of the image. But in a centred spectrum, position *is* the information: the
distance from DC at (16, 16) is the spatial frequency, the angle is the orientation (EDA §2.6). Pooling merges
neighbouring frequencies before the network has combined them. `cnn_dilated` asks whether keeping the
16×16 resolution to the end, and reaching the whole image by dilation instead, helps.

**Design.**
* Stage 1 is C1's: two 3×3 convolutions at 32×32, then the one pooling, to 16×16. The fine rings near DC are
  resolved before it, as in C1.
* Stages 2 and 3 stay at 16×16 with rates **1, 2** and **4**. Their offsets (0/±1, 0/±2, 0/±4) add up to every
  offset from −7 to +7, so each output sees a gap-free block. With only even rates (2, 2, 4) every offset would
  be even, and each output would see only a quarter of the pooled pixels (the "gridding" problem).
* Same filter counts as C1 (16-16 / 32-32 / 64), so the convolutions have exactly C1's 34,704 weights. Two
  heads give exact parameter twins: **Flatten** (max-pool 16×16 → 4×4 first, the same grid as C1's head)
  matches C1 at 44,249; **GAP** matches `cnn_base` GAP at 35,609. Each comparison therefore changes only
  where the resolution is lost, not the number of parameters.
* The price is arithmetic: stage 3 now runs at 16×16 instead of 8×8.'''

C8_RF = r'''def receptive_field(model):
    # Receptive field (input pixels) and stride after each convolution and pooling layer.
    rf, jump, rows = 1, 1, []
    for layer in model.layers:
        kind = type(layer).__name__
        if kind == "Conv2D":
            k, d = layer.kernel_size[0], layer.dilation_rate[0]
            rf += (k - 1) * d * jump
            rows.append((kind + (f" rate {d}" if d > 1 else ""), tuple(layer.output.shape[1:]), rf, jump))
        elif kind == "MaxPooling2D":
            rf += (layer.pool_size[0] - 1) * jump
            jump *= layer.strides[0]
            rows.append((kind, tuple(layer.output.shape[1:]), rf, jump))
    return pd.DataFrame(rows, columns=["layer", "output", "receptive field (px)", "stride (px)"])

for name, kw in [("cnn_base", {}), ("cnn_dilated", {})]:
    m = build_model(name, **kw)
    display(receptive_field(m).style.hide(axis="index").set_caption(
        f"{m.name}: {count_params(m)['params_trainable']:,} trainable parameters, {count_macs(m) / 1e6:.2f} M MACs per image"))
print(f"GAP heads: cnn_base {count_params(build_model('cnn_base', head='gap'))['params_trainable']:,}, "
      f"cnn_dilated {count_params(build_model('cnn_dilated', head='gap'))['params_trainable']:,} trainable parameters")'''

C8_RF_MD = r'''C1's last convolution sees 24 px and works on an 8×8 grid; `cnn_dilated`'s sees 34 px, more than the
32-px image, and works on a 16×16 grid. The parameters are identical; the MACs rise from 7.2 M to 10.8 M
per image (×1.49).'''

C8_RUN = r'''C8_GRID = [  # (model, model_args, tag)
    ("cnn_dilated", {}, "C8"),
    ("cnn_dilated", {"head": "gap"}, "C8+C3"),
]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, a, t in C8_GRID for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]'''

C8_RESULTS_MD = r'''### Results next to tier 1

Mean ± sd over seeds 19–21, with the tier-1 width sweep and GAP head for context. `fk` and `errors` as in §1.'''

C8_RESULTS = r'''res = fixed_runs()
C8_ORDER = ["cnn_base (width=32)", "cnn_base (width=24)", "cnn_base (head=gap)", "cnn_base",
            "cnn_dilated", "cnn_dilated (head=gap)"]
c8 = summarise(res, C8_ORDER)
c8["MACs × C1"] = c8["macs"] / c8.loc["cnn_base", "macs"]
c8["CPU × C1"] = c8["cpu_ms"] / c8.loc["cnn_base", "cpu_ms"]
display(c8.drop(columns="seeds").style.format({**FMT, "MACs × C1": "{:.2f}", "CPU × C1": "{:.2f}"})
        .set_caption("Dilated (bottom two) next to tier 1"))'''

C8_PAIRED_MD = r'''### Paired by seed: dilated minus pooled

Each `cnn_dilated` configuration against the `cnn_base` configuration with the same head, parameter count
and seed. The last row pools the 6 pairs.'''

C8_PAIRED = r'''C8_PAIRS = [({}, {}), ({"head": "gap"}, {"head": "gap"})]
rows, pooled = [], []
for dil_args, base_args in C8_PAIRS:
    a, b = config_name("cnn_dilated", dil_args), config_name("cnn_base", base_args)
    d = paired(res, a, b)
    pooled.append(d)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  vs  {b}", **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "params ×": c8.loc[a, "params"] / c8.loc[b, "params"], "CPU ×": c8.loc[a, "cpu_ms"] / c8.loc[b, "cpu_ms"]})
d = pd.concat(pooled)
mean, lo, hi = t_interval(d)
rows.append({"comparison": f"pooled ({len(d)} pairs)", "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]"})
dil_effect = pd.DataFrame(rows).set_index("comparison")
display(dil_effect.style.format({c: "{:+.2f}" for c in dil_effect.columns if c.startswith("seed") or c == "mean"}
                                | {"params ×": "{:.2f}", "CPU ×": "{:.2f}"}, na_rep="")
        .set_caption("Accuracy difference in points (dilated minus pooled), paired by seed"))
for a, b in [("cnn_dilated", "cnn_base (width=24)"), ("cnn_dilated", "cnn_base (width=32)"),
             ("cnn_dilated (head=gap)", "cnn_base (width=24)")]:
    m, lo, hi = t_interval(paired(res, a, b))
    print(f"{a:24s} − {b:20s}: {m:+.2f} points [{lo:+.2f}, {hi:+.2f}], "
          f"params {c8.loc[a, 'params']:,.0f} vs {c8.loc[b, 'params']:,.0f}, CPU {c8.loc[a, 'cpu_ms']:.0f} vs {c8.loc[b, 'cpu_ms']:.0f} ms")'''

C8_CLASS_MD = r'''### Per class: does keeping the resolution help `f` and `k`?

The hope behind C8 was that finer position information would separate classes that differ in orientation,
above all `f` and `k`. Recall per class on non-junk images, mean over seeds, dilated minus its pooled twin.'''

C8_CLASS = r'''def recall_by_config(res, config):
    part = res[res["config"] == config]
    return pd.DataFrame(list(part["val.recall_nonjunk"])).mean()

rec = pd.DataFrame({c: recall_by_config(res, c) for c in ["cnn_base", "cnn_dilated", "cnn_base (head=gap)", "cnn_dilated (head=gap)"]})
rec["Δ Flatten (points)"] = 100 * (rec["cnn_dilated"] - rec["cnn_base"])
rec["Δ GAP (points)"] = 100 * (rec["cnn_dilated (head=gap)"] - rec["cnn_base (head=gap)"])
display(rec.style.format({c: "{:.1%}" for c in rec.columns[:4]} | {c: "{:+.1f}" for c in rec.columns[4:]})
        .set_caption("Non-junk recall per class, mean of 3 seeds"))
fk = res[res["config"].isin(["cnn_base", "cnn_dilated", "cnn_base (head=gap)", "cnn_dilated (head=gap)"])]
display(fk.pivot_table(index="seed", columns="config", values="fk_errors").style.format("{:.0f}")
        .set_caption("f↔k confusions per run (non-junk)"))'''

C8_FIT = r'''fit = res[res["config"].isin(C8_ORDER)].copy()
hists = fit["run_id"].map(history)
fit["train acc (last epoch)"] = hists.map(lambda h: h["accuracy"][-1] if h else np.nan)
fit["train loss"] = hists.map(lambda h: h["loss"][-1] if h else np.nan)
fit["val loss"] = hists.map(lambda h: h["val_loss"][-1] if h else np.nan)
print(f"histories found for {hists.notna().sum()} of {len(fit)} runs")
display(fit.groupby("config")[["train acc (last epoch)", "val.acc_all", "train loss", "val loss"]].mean()
        .reindex(C8_ORDER).rename(columns={"val.acc_all": "val acc"})
        .style.format({"train acc (last epoch)": "{:.2%}", "val acc": "{:.2%}", "train loss": "{:.3f}", "val loss": "{:.3f}"})
        .set_caption("End of training, mean over 3 seeds"))'''

C8_FIT_MD = r'''### Training fit

As in §1: training accuracy on the last epoch (dropout active) against validation accuracy.'''

C8_CPU_MD = r'''### Why `cnn_dilated` costs far more CPU time than its MACs suggest

The MACs rise ×1.49, but the CPU time rises much more. TensorFlow builds a dilated convolution from three
ops: it rearranges the input into $r^2$ interleaved sub-images (`SpaceToBatchND`), runs an ordinary
convolution on them, and reassembles the result (`BatchToSpaceND`); the graph of one `cnn_dilated` layer
contains exactly these ops. That is two extra passes over memory per layer, and §1 showed that memory
traffic, not arithmetic, sets the CPU time of these small layers. The cell times each stage-2/3 layer of `cnn_dilated` with its dilation and
the same layer with rate 1 (same shape, same MACs), as in §1: one batch of `predict_fn`'s size, this
machine's CPU, indicative only. It also reports the GPU timing logged with every run (`predict_fn` on the
4,500 validation images, median).'''

C8_CPU = r'''bench = []
for (h, c_in, c_out, rate) in [(16, 16, 32, 1), (16, 32, 32, 2), (16, 32, 64, 4)]:
    t1 = layer_ms(keras.layers.Conv2D(c_out, 3, padding="same", use_bias=False), (h, h, c_in))
    tr = layer_ms(keras.layers.Conv2D(c_out, 3, padding="same", use_bias=False, dilation_rate=rate), (h, h, c_in))
    bench.append({"layer": f"{h}×{h}, {c_in}→{c_out}, rate {rate}", "rate 1 ms": t1, "dilated ms": tr, "time ratio": tr / t1})
display(pd.DataFrame(bench).set_index("layer").style.format("{:.2f}")
        .set_caption(f"One layer, batch of {PREDICT_BATCH_SIZE}, CPU (median of 15 calls); same MACs in both columns"))
gpu = res[res["config"].isin(C8_ORDER)].groupby("config")["timing_gpu.total_ms_median"].median().reindex(C8_ORDER)
display(pd.DataFrame({"GPU ms": gpu, "CPU ms": c8["cpu_ms"]}).style.format("{:.0f}")
        .set_caption("Median inference time for 4,500 images"))'''

C8_FINDINGS = r'''### Findings: C8

__C8_FINDINGS__'''

C6_MD = r'''## 3. C6 `resnet_small`: residual stages with BatchNorm

**How it works.** A residual block computes $y = \mathrm{ReLU}(F(x) + x)$: two convolutions $F$ learn a
*correction* to their input, and the input itself is carried past them unchanged on a shortcut. If a block
has nothing useful to add, $F$ can stay near zero and the block passes $x$ through, so adding blocks does not
make the network worse to optimise. The shortcut also gives the gradient a direct path to early layers. This
is what lets ResNets go deep where plain stacks stop improving (He et al., 2016; Chollet & Watson, ch. 9).
Where a block halves the resolution and doubles the filters, the shortcut becomes a strided 1×1 convolution
(the *projection*) so that the two paths can be added.

**Design** (the CIFAR ResNet of He et al., adjusted with what tiers 1–2 showed):
* stem: one 3×3 convolution at full 32×32 resolution, **no early pooling**, so the rings near DC are
  resolved first (as in C1);
* three stages of 16 / 32 / 64 filters; stages 2 and 3 start with a stride-2 block (32 → 16 → 8);
* basic block: Conv-BN-ReLU → Conv-BN, plus shortcut, then ReLU; BatchNorm after every convolution;
* GAP head (no loss against Flatten in tier 1) and the same dropout 0.3 as every other model.

**Why try it here.** The plan calls C6 the *accuracy upper bound* for our own models. Tier 1 found that width
helps, with diminishing returns; depth is the other axis, and residual
connections are the standard way to use it. Two depths: **ResNet-14** (2 blocks per stage, 174,905 parameters)
is close in size and MACs to `cnn_base` width 32 (157,609), so it compares *deep and residual* against
*wide and plain* at about equal cost; **ResNet-20** (3 blocks per stage, 272,121) shows whether more depth
still pays. Neither has an exact tier-1 twin, so the paired comparisons below are against the closest models,
not one-factor ablations.'''

C6_SIZE = r'''C6_CONFIGS = [("resnet_small", {}), ("resnet_small", {"blocks_per_stage": [3, 3, 3]})]
size = {}
for name, kw in [("cnn_base", {"width": 32}), ("cnn_dilated", {"head": "gap"})] + C6_CONFIGS:
    m = build_model(name, **kw)
    convs = [l for l in m.layers if type(l).__name__ == "Conv2D"]
    size[config_name(name, kw)] = {"model": m.name, "3×3 conv layers": sum(l.kernel_size == (3, 3) for l in convs),
                                   "trainable params": count_params(m)["params_trainable"],
                                   "MACs per image (M)": count_macs(m) / 1e6,
                                   "final map": "×".join(map(str, [l for l in m.layers if type(l).__name__ in ("ReLU", "MaxPooling2D")][-1].output.shape[1:3]))}
display(pd.DataFrame(size).T.style.format({"trainable params": "{:,.0f}", "MACs per image (M)": "{:.1f}"})
        .set_caption("C6 next to the nearest earlier models"))'''

C6_RUN = r'''C6_GRID = [  # (model, model_args, tag)
    ("resnet_small", {}, "C6"),
    ("resnet_small", {"blocks_per_stage": [3, 3, 3]}, "C6"),
]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, a, t in C6_GRID for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]'''

C6_RESULTS_MD = r'''### Results next to the best earlier models

Mean ± sd over seeds 19–21. `fk` and `errors` as in §1.'''

C6_RESULTS = r'''res = fixed_runs()
R14, R20 = "resnet_small", "resnet_small (blocks_per_stage=[3, 3, 3])"
C6_ORDER = [R20, R14, "cnn_base (width=32)", "cnn_base (width=24)", "cnn_dilated (head=gap)", "cnn_base (head=gap)", "cnn_base"]
c6 = summarise(res, C6_ORDER)
c6["params × w32"] = c6["params"] / c6.loc["cnn_base (width=32)", "params"]
c6["CPU × w32"] = c6["cpu_ms"] / c6.loc["cnn_base (width=32)", "cpu_ms"]
display(c6.drop(columns="seeds").style.format({**FMT, "params × w32": "{:.2f}", "CPU × w32": "{:.2f}"})
        .set_caption("Residual networks (top two) next to the best earlier models"))'''

C6_PAIRED_MD = r'''### Paired by seed

Not one-factor ablations: ResNet-14 against width 32 changes depth, shortcuts and the head at about the same
size; ResNet-20 against ResNet-14 changes depth only (one more block per stage).'''

C6_PAIRED = r'''rows = []
for a, b, what in [(R14, "cnn_base (width=32)", "deep residual vs wide plain, similar size"),
                   (R20, "cnn_base (width=32)", "deeper residual vs wide plain"),
                   (R20, R14, "depth: 3 vs 2 blocks per stage"),
                   (R14, "cnn_base (head=gap)", "residual vs C1-layout GAP"),
                   (R14, "cnn_dilated (head=gap)", "residual vs best per-parameter model")]:
    d = paired(res, a, b)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  −  {b}", "what changes": what, **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "params ×": c6.loc[a, "params"] / c6.loc[b, "params"], "CPU ×": c6.loc[a, "cpu_ms"] / c6.loc[b, "cpu_ms"]})
c6_pairs = pd.DataFrame(rows).set_index("comparison")
display(c6_pairs.style.format({c: "{:+.2f}" for c in c6_pairs.columns if c.startswith("seed") or c == "mean"}
                              | {"params ×": "{:.2f}", "CPU ×": "{:.2f}"})
        .set_caption("Accuracy difference in points, paired by seed"))'''

C6_FIT_MD = r'''### Training fit and per-class recall

Training accuracy on the last epoch (dropout active), validation loss, and non-junk recall per class
(mean of 3 seeds) for the residual networks and the strongest earlier models.'''

C6_FIT = r'''fit = res[res["config"].isin(C6_ORDER)].copy()
hists = fit["run_id"].map(history)
fit["train acc (last epoch)"] = hists.map(lambda h: h["accuracy"][-1] if h else np.nan)
fit["val loss"] = hists.map(lambda h: h["val_loss"][-1] if h else np.nan)
print(f"histories found for {hists.notna().sum()} of {len(fit)} runs")
display(fit.groupby("config")[["train acc (last epoch)", "val.acc_all", "val loss"]].mean().reindex(C6_ORDER)
        .rename(columns={"val.acc_all": "val acc"})
        .style.format({"train acc (last epoch)": "{:.2%}", "val acc": "{:.2%}", "val loss": "{:.3f}"})
        .set_caption("End of training, mean over 3 seeds"))
rec = pd.DataFrame({c: recall_by_config(res, c) for c in [R20, R14, "cnn_base (width=32)", "cnn_dilated (head=gap)"]})
display(rec.T.style.format("{:.1%}").set_caption("Non-junk recall per class, mean of 3 seeds"))'''

C6_PLOT_MD = r'''### All own CNNs so far: accuracy against cost

Every own-CNN configuration under the fixed protocol (tiers 1 and 2), mean ± sd of 3 seeds, coloured by
family. The grey line is the frontier: configurations that no other one beats on both accuracy and cost.'''

C6_PLOT = r'''FAMILY = {"cnn_base": ("plain", S1), "cnn_half": ("plain", S1), "cnn_sep": ("separable", "#6250d6"),
          "cnn_dilated": ("dilated", "#eda100"), "resnet_small": ("residual", "#e87ba4")}
own = summarise(res, sorted(c for c in res["config"].unique() if c.split(" ")[0] in FAMILY))
own["family"] = [FAMILY[c.split(" ")[0]][0] for c in own.index]

def frontier(df, col):
    pts = df.sort_values([col, "acc"], ascending=[True, False])
    keep, best = [], -1
    for cfg, r in pts.iterrows():
        if r["acc"] > best:
            keep.append(cfg); best = r["acc"]
    return df.loc[keep].sort_values(col)

FRONT_OFFSETS = {
    "params": {"sep GAP": (0, -10, "center"), "base GAP w8": (-6, 8, "right"), "base w8": (4, -10, "left"),
               "sep": (6, 7, "left"), "dilated GAP": (-8, 0, "right"), "base w24": (-7, 7, "right"), "base w32": (-7, 0, "right")},
    "cpu_ms": {"half w8": (-7, 0, "right"), "half GAP w8": (6, 8, "left"), "base GAP w8": (7, -8, "left"),
               "half": (-8, -3, "right"), "half GAP": (8, 7, "left"), "base GAP": (-8, 4, "right"),
               "base w24": (8, -8, "left"), "base w32": (8, 0, "left")},
}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, col, xlabel in [(axes[0], "params", "trainable parameters (log)"), (axes[1], "cpu_ms", "CPU ms for 4,500 images (log)")]:
    fr = frontier(own, col)
    ax.plot(fr[col], fr["acc"], color=INK_2, lw=1, alpha=0.5, zorder=1, drawstyle="steps-post")
    for fam, colour in dict(FAMILY.values()).items():
        part = own[own["family"] == fam]
        ax.errorbar(part[col], part["acc"], yerr=part["sd"], fmt="o", color=colour, ms=5.5, mec="white", mew=1,
                    elinewidth=1, capsize=0, zorder=3, label=fam)
    for k, cfg in enumerate(fr.index):
        r = own.loc[cfg]
        label = (cfg.replace("cnn_", "").replace("resnet_small", "resnet14").replace(" (blocks_per_stage=[3, 3, 3])", "→20")
                 .replace("resnet14→20", "resnet20").replace("head=gap", "GAP").replace("width=", "w").replace(" (", " ")
                 .replace(")", "").replace(",", ""))
        # placed by hand so that no two labels collide; alternate sides for anything not listed
        dx, dy, ha = FRONT_OFFSETS[col].get(label, (8, 6, "left") if k % 2 else (-8, -6, "right"))
        ax.annotate(label, (r[col], r["acc"]), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=7, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].set_ylabel("validation accuracy, all images")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Own CNNs, tiers 1–2 (fixed protocol, mean ± sd of 3 seeds); labels on the frontier", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()
for col in ("params", "cpu_ms"):
    fr = frontier(own, col)
    print(f"frontier by {col}: " + " → ".join(f"{c} ({r['acc']:.2%}, {r[col]:,.0f})" for c, r in fr.iterrows()))'''

C6_FINDINGS = r'''### Findings: C6

__C6_FINDINGS__'''

BUDGET_MD = r'''## 4. 60 vs 100 epochs for the tier-2 models

Every tier-2 configuration was first run at the previous 60-epoch budget, with the same seeds. Each 100-epoch run
pairs with the 60-epoch run that started from the same initial weights; the two part ways from the first step,
because the cosine schedule stretches over the longer budget. Tier 1's version of this table is in notebook 02 §13.'''

BUDGET = r'''TIER2 = [c for c in fixed_runs()["config"].unique() if c.split(" ")[0] in ("cnn_sep", "cnn_dilated", "resnet_small")]
acc = {e: fixed_runs(e).pivot_table(index="config", columns="seed", values="val.acc_all").reindex(TIER2) for e in (60, PROTOCOL["epochs"])}
diff = 100 * (acc[PROTOCOL["epochs"]] - acc[60])
budget = pd.DataFrame({"60 epochs": acc[60].mean(axis=1), f"{PROTOCOL['epochs']} epochs": acc[PROTOCOL["epochs"]].mean(axis=1),
                       "gain (points)": diff.mean(axis=1), "sd of gain": diff.std(axis=1),
                       "seeds gaining": (diff > 0).sum(axis=1).astype(str) + " / 3"}).sort_values(f"{PROTOCOL['epochs']} epochs", ascending=False)
display(budget.style.format({"60 epochs": "{:.2%}", f"{PROTOCOL['epochs']} epochs": "{:.2%}", "gain (points)": "{:+.2f}", "sd of gain": "{:.2f}"})
        .set_caption("Tier-2 models: mean validation accuracy at both budgets, and the paired gain"))
d = diff.stack()
m, lo, hi = t_interval(d)
print(f"all {len(d)} tier-2 pairs: {m:+.2f} points [{lo:+.2f}, {hi:+.2f}], {int((d > 0).sum())} of {len(d)} positive")'''

BUDGET_FINDINGS = r'''__BUDGET_FINDINGS__'''

C7_MD = r'''## 5. C7 `mini_xception`: residual blocks of separable convolutions

C7 was added after the budget switch, so it ran at 100 epochs only and has no row in §4.

**How it works.** Xception (Chollet, 2017) builds a whole network from the two ideas tested separately in §1
and §3: depthwise-separable convolutions for the features, and residual shortcuts around every block. Chollet &
Watson (ch. 9) shrink it to a *mini-Xception* for small datasets. Each of its blocks is

$$x \;\to\; \underbrace{\text{BN} \to \text{ReLU} \to \text{SepConv}_{3\times3} \to \text{BN} \to \text{ReLU} \to \text{SepConv}_{3\times3} \to \text{MaxPool}_{3\times3,\ \text{stride } 2}}_{\text{main path}} \;+\; \underbrace{\text{Conv}_{1\times1,\ \text{stride } 2}(x)}_{\text{shortcut}}$$

Two differences from the residual blocks of §3: BatchNorm and ReLU come *before* each convolution
("pre-activation", He et al. 2016b), so the shortcut path carries the sum unchanged from block to block; and every
block halves the resolution and widens, so every shortcut is a strided 1×1 projection, never the identity.

**Design: the book's model, scaled down.** The book's version is for 180×180 colour photos.

| | Chollet & Watson ch. 9 | `mini_xception` here | Why |
|---|---|---|---|
| input layers | augmentation, `Rescaling(1/255)` | none | the protocol has no augmentation; inputs are already in [0, 1] |
| stem | `Conv2D` 5×5, 32 filters, `valid` | `Conv2D` 3×3, `width` filters, `same` | as every other own CNN here. A separable stem on one channel would be a single 3×3 filter; a 5×5 `valid` stem drops the outer two pixels (the highest frequencies) and shifts DC off the centre of the map |
| blocks | 5 (32 … 512 filters) | 3 (`width`, 2×, 4×) | 32 → 16 → 8 → 4 px, as C1; the first two separable convolutions run at full 32×32, so the rings near DC are resolved before any pooling |
| block | as above | as above, unchanged | |
| head | GAP, dropout 0.5 | GAP, dropout 0.3 | the dropout of every other model |

**Why try it here, and which sizes.** The plan asks for accuracy per parameter. §1 found that separable convolutions
cost 1.35 points against regular ones; §3 found that residual depth bought nothing over plain width. C7 asks
whether the combination, the book's reference design, does better than either. Two widths, each placed next to
the models of the same size so that they can be compared paired by seed:

| Configuration | Trainable params | Closest separable | Closest regular |
|---|---|---|---|
| `mini_xception` (width 32) | 49,353 | `cnn_sep` width 32 (36,457; the same widths 32 / 64 / 128) | C1 (44,249), `cnn_base` GAP (35,609) |
| `mini_xception` width 16 | 13,673 | `cnn_sep` (14,393) | `cnn_base` width 8 (13,489) |

Width 32 is the plan's size (50–100k): 1.3% below its lower end, kept because it uses the book's first three
widths and exactly the widths of `cnn_sep` width 32, which makes that comparison as close to "add the residual
blocks" as two different layouts allow. Width 40 (75k) would sit inside the range but match no earlier model.
Width 16 tests the small end, the only place where separable models reached a frontier (§1). No larger width:
from 35k to 270k parameters every own CNN so far lands within 0.8 points (§3).'''

C7_SIZE = r'''def breakdown_x(model):
    """Trainable parameters by role, MACs per image and layer counts."""
    out = {"stem / regular 3×3": 0, "separable": 0, "1×1 shortcuts": 0, "BatchNorm γ/β": 0, "dense head": 0}
    for layer in model.layers:
        n = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        kind = type(layer).__name__
        if kind == "Conv2D":
            out["1×1 shortcuts" if layer.kernel_size == (1, 1) else "stem / regular 3×3"] += n
        elif kind == "SeparableConv2D":
            out["separable"] += n
        elif kind == "BatchNormalization":
            out["BatchNorm γ/β"] += n
        elif kind == "Dense":
            out["dense head"] += n
    out["total trainable"] = count_params(model)["params_trainable"]
    out["MACs per image"] = count_macs(model)
    out["3×3 conv layers"] = sum(type(l).__name__ in ("Conv2D", "SeparableConv2D") and l.kernel_size == (3, 3) for l in model.layers)
    return out

MX32, MX16 = "mini_xception", "mini_xception (width=16)"
C7_CONFIGS = [("mini_xception", {}), ("mini_xception", {"width": 16})]
size = {config_name(n, kw): breakdown_x(build_model(n, **kw)) for n, kw in
        C7_CONFIGS + [("cnn_sep", {"width": 32}), ("cnn_base", {}), ("cnn_base", {"head": "gap"}), ("cnn_sep", {}), ("cnn_base", {"width": 8})]}
display(pd.DataFrame(size).style.format("{:,.0f}").set_caption("C7 next to the models of similar size: trainable parameters by role"))
build_model("mini_xception").summary()'''

C7_SIZE_MD = r'''At width 32 the separable convolutions hold 73% of the weights and the 1×1 shortcuts another 23%; the head is
small (GAP). Against `cnn_sep` width 32, which has the same block widths, C7 has six separable convolutions against
four, the three shortcuts and a GAP head instead of Flatten (1,161 against 18,441 weights).
Its MACs are close to C1's (6.98 M against 7.23 M), not to `cnn_sep`'s, because two 32-filter separable
convolutions and the stem all run at the full 32×32 resolution.'''

C7_RUN = r'''C7_GRID = [  # (model, model_args, tag)
    ("mini_xception", {}, "C7"),
    ("mini_xception", {"width": 16}, "C7"),
]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, a, t in C7_GRID for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]
c7_runs = pd.DataFrame([{"config": config_name(r["model"], r["model_args"]), "seed": r["seed"], "commit": r["git_commit"],
                         "dirty": r["git_dirty"], "reload_ok": r["reload_ok"], "epochs run": r["epochs_run"],
                         "val acc": r["val"]["acc_all"]} for r in rows])
display(c7_runs.style.format({"val acc": "{:.2%}"}).hide(axis="index").set_caption("C7 runs: provenance and checks"))'''

C7_RESULTS_MD = r'''### Results next to tier 1 and the other tier-2 models

Mean ± sd over seeds 19–21. `fk` and `errors` as in §1. The upper block holds the models of about 35–175k
parameters, the lower block those of about 5–15k.'''

C7_RESULTS = r'''res = fixed_runs()
C7_ORDER = [MX32, "cnn_base (width=32)", "cnn_base (width=24)", R14, "cnn_base (head=gap)", "cnn_base", "cnn_sep (width=32)",
            MX16, "cnn_sep", "cnn_base (width=8)", "cnn_sep (head=gap)"]
c7 = summarise(res, C7_ORDER)
c7["params × C1"] = c7["params"] / c7.loc["cnn_base", "params"]
c7["MACs × C1"] = c7["macs"] / c7.loc["cnn_base", "macs"]
c7["CPU × C1"] = c7["cpu_ms"] / c7.loc["cnn_base", "cpu_ms"]
c7["gpu_ms"] = res.groupby("config")["timing_gpu.total_ms_median"].median().reindex(C7_ORDER)
display(c7.drop(columns="seeds").style.format({**FMT, "params × C1": "{:.2f}", "MACs × C1": "{:.2f}", "CPU × C1": "{:.2f}", "gpu_ms": "{:.0f}"})
        .set_caption("mini-Xception (first row of each block) next to earlier models"))'''

C7_PAIRED_MD = r'''### Paired by seed

None of these is a one-factor ablation: each pits C7 against the closest earlier model in parameters and
convolution type. The separable rows ask whether adding the residual blocks wins back what separable
convolutions lost in §1; the regular rows whether C7 beats plain convolutions at the same size.'''

C7_PAIRED = r'''C7_PAIRS = [
    (MX32, "cnn_sep (width=32)", "closest separable: same widths 32/64/128"),
    (MX32, "cnn_base (head=gap)", "closest regular, same GAP head (35.6k)"),
    (MX32, "cnn_base", "closest regular in size: C1 (44k)"),
    (MX32, "cnn_base (width=32)", "best own model (158k)"),
    (MX16, "cnn_sep", "closest separable (14.4k)"),
    (MX16, "cnn_base (width=8)", "closest regular (13.5k)"),
    (MX32, MX16, "width 32 vs 16"),
]
rows = []
for a, b, what in C7_PAIRS:
    d = paired(res, a, b)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  −  {b}", "what": what, **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "params ×": c7.loc[a, "params"] / c7.loc[b, "params"], "CPU ×": c7.loc[a, "cpu_ms"] / c7.loc[b, "cpu_ms"]})
c7_pairs = pd.DataFrame(rows).set_index("comparison")
display(c7_pairs.style.format({c: "{:+.2f}" for c in c7_pairs.columns if c.startswith("seed") or c == "mean"}
                              | {"params ×": "{:.2f}", "CPU ×": "{:.2f}"})
        .set_caption("Accuracy difference in points, paired by seed"))
d = pd.concat([paired(res, MX32, "cnn_sep (width=32)"), paired(res, MX16, "cnn_sep")])
m, lo, hi = t_interval(d)
print(f"mini-Xception minus the closest separable model, both widths pooled ({len(d)} pairs): {m:+.2f} points [{lo:+.2f}, {hi:+.2f}]")
d = pd.concat([paired(res, MX32, "cnn_base (head=gap)"), paired(res, MX16, "cnn_base (width=8)")])
m, lo, hi = t_interval(d)
print(f"mini-Xception minus the closest regular model (GAP 35.6k, width 8), pooled ({len(d)} pairs): {m:+.2f} points [{lo:+.2f}, {hi:+.2f}]")'''

C7_FIT_MD = r'''### Training fit and per-class recall

As in §1 and §3: training accuracy on the last epoch (dropout active), losses at the end of training, and
non-junk recall per class, mean of 3 seeds.'''

C7_FIT = r'''C7_FIT_ORDER = [MX32, "cnn_sep (width=32)", "cnn_base (head=gap)", "cnn_base", "cnn_base (width=32)", MX16, "cnn_sep", "cnn_base (width=8)"]
fit = res[res["config"].isin(C7_FIT_ORDER)].copy()
hists = fit["run_id"].map(history)
fit["train acc (last epoch)"] = hists.map(lambda h: h["accuracy"][-1] if h else np.nan)
fit["train loss"] = hists.map(lambda h: h["loss"][-1] if h else np.nan)
fit["val loss"] = hists.map(lambda h: h["val_loss"][-1] if h else np.nan)
print(f"histories found for {hists.notna().sum()} of {len(fit)} runs")
display(fit.groupby("config")[["train acc (last epoch)", "val.acc_all", "train loss", "val loss"]].mean().reindex(C7_FIT_ORDER)
        .rename(columns={"val.acc_all": "val acc"})
        .style.format({"train acc (last epoch)": "{:.2%}", "val acc": "{:.2%}", "train loss": "{:.3f}", "val loss": "{:.3f}"})
        .set_caption("End of training, mean over 3 seeds"))
rec = pd.DataFrame({c: recall_by_config(res, c) for c in C7_FIT_ORDER}).T
rec["f↔k errors"] = c7["fk"].reindex(C7_FIT_ORDER)
display(rec.style.format({c: "{:.1%}" for c in CLASSES} | {"f↔k errors": "{:.0f}"}).set_caption("Non-junk recall per class, mean of 3 seeds"))'''

C7_CPU_MD = r'''### Where the CPU time goes

C7 has C1's MACs but more than three times its CPU time. The cell cuts each model after each stage (after the
`Add` for C7, after the pooling for the others) and times the truncated model on one batch of `predict_fn`'s
size, on this machine's CPU, as in §1: indicative only; the results table holds the measurement of record.
Stage 1 works at 32×32 in every model; it ends at 16×16 with 32 channels in C7 and `cnn_sep` width 32, 16 in C1.'''

C7_CPU = r'''def stage_ms(name, kw):
    m = build_model(name, **kw)
    ends = [l for l in m.layers if type(l).__name__ == ("Add" if name == "mini_xception" else "MaxPooling2D")]
    x = np.random.default_rng(0).random((PREDICT_BATCH_SIZE, 32, 32), dtype=np.float32)
    def ms(model, repeats=15):
        f = tf.function(model, autograph=False)
        f(x); f(x)
        t = []
        for _ in range(repeats):
            t0 = time.perf_counter(); f(x).numpy(); t.append(time.perf_counter() - t0)
        return 1000 * float(np.median(t))
    cum = [ms(keras.Model(m.input, l.output)) for l in ends]
    full = ms(m)
    return {f"to end of stage {i + 1}": c for i, c in enumerate(cum)} | {"full model": full, "stage 1 share": cum[0] / full}

cpu_stages = pd.DataFrame({config_name(n, kw): stage_ms(n, kw) for n, kw in
                           [("mini_xception", {}), ("cnn_sep", {"width": 32}), ("cnn_base", {})]}).T
display(cpu_stages.style.format({c: "{:.0f}" for c in cpu_stages.columns} | {"stage 1 share": "{:.0%}"})
        .set_caption(f"CPU ms up to the end of each stage, batch of {PREDICT_BATCH_SIZE} (median of 15 calls)"))'''

C7_PLOT_MD = r'''### The accuracy–cost frontier with C7

The §3 plot with the mini-Xception added (green). Labels on the frontier, and on both C7 points wherever they land.'''

C7_PLOT = r'''FAMILY_X = {**FAMILY, "mini_xception": ("mini-Xception", "#008300")}
own = summarise(res, sorted(c for c in res["config"].unique() if c.split(" ")[0] in FAMILY_X))
own["family"] = [FAMILY_X[c.split(" ")[0]][0] for c in own.index]

def short_label(cfg):
    return (cfg.replace("mini_xception (width=16)", "mini-Xc w16").replace("mini_xception", "mini-Xc w32")
            .replace("cnn_", "").replace("resnet_small", "resnet14").replace(" (blocks_per_stage=[3, 3, 3])", "→20")
            .replace("resnet14→20", "resnet20").replace("head=gap", "GAP").replace("width=", "w").replace(" (", " ")
            .replace(")", "").replace(",", ""))

C7_OFFSETS = {
    "params": {"sep GAP": (0, -10, "center"), "base GAP w8": (-6, 8, "right"), "base w8": (4, -10, "left"),
               "sep": (6, 7, "left"), "dilated GAP": (-8, 0, "right"), "base w24": (-7, 7, "right"), "base w32": (-7, 0, "right"),
               "mini-Xc w32": (8, -6, "left"), "mini-Xc w16": (8, -6, "left")},
    "cpu_ms": {"half w8": (-7, 0, "right"), "half GAP w8": (6, 8, "left"), "base GAP w8": (7, -8, "left"),
               "half": (-8, -3, "right"), "half GAP": (8, 7, "left"), "base GAP": (-8, 4, "right"),
               "base w24": (8, -8, "left"), "base w32": (8, 0, "left"),
               "mini-Xc w32": (8, -6, "left"), "mini-Xc w16": (8, -6, "left")},
}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, col, xlabel in [(axes[0], "params", "trainable parameters (log)"), (axes[1], "cpu_ms", "CPU ms for 4,500 images (log)")]:
    fr = frontier(own, col)
    ax.plot(fr[col], fr["acc"], color=INK_2, lw=1, alpha=0.5, zorder=1, drawstyle="steps-post")
    for fam, colour in dict(FAMILY_X.values()).items():
        part = own[own["family"] == fam]
        big = fam == "mini-Xception"
        ax.errorbar(part[col], part["acc"], yerr=part["sd"], fmt="D" if big else "o", color=colour, ms=7 if big else 5.5,
                    mec="white", mew=1, elinewidth=1, capsize=0, zorder=4 if big else 3, label=fam)
    labelled = list(dict.fromkeys(list(fr.index) + [MX32, MX16]))
    for k, cfg in enumerate(labelled):
        r, label = own.loc[cfg], short_label(cfg)
        dx, dy, ha = C7_OFFSETS[col].get(label, (8, 6, "left") if k % 2 else (-8, -6, "right"))
        ax.annotate(label, (r[col], r["acc"]), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=7,
                    color="#008300" if cfg.startswith("mini_xception") else INK_2,
                    fontweight="bold" if cfg.startswith("mini_xception") else "normal")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].set_ylabel("validation accuracy, all images")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=1))
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Own CNNs with the mini-Xception (fixed protocol, mean ± sd of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()
for col in ("params", "cpu_ms"):
    fr = frontier(own, col)
    print(f"frontier by {col}: " + " → ".join(f"{c} ({r['acc']:.2%}, {r[col]:,.0f})" for c, r in fr.iterrows()))
    print(f"   C7 on it: {[c for c in fr.index if c.startswith('mini_xception')]}")'''

C7_FINDINGS = r'''### Findings: C7

__C7_FINDINGS__'''

SECTIONS = [
    ("markdown", INTRO), ("code", SETUP), ("markdown", HELPERS_MD), ("code", HELPERS),
    ("markdown", C5_MD), ("code", C5_PARAMS), ("markdown", C5_PARAMS_MD), ("code", C5_RUN),
    ("markdown", C5_RESULTS_MD), ("code", C5_RESULTS), ("markdown", C5_PAIRED_MD), ("code", C5_PAIRED),
    ("markdown", C5_PLOT_MD), ("code", C5_PLOT), ("markdown", C5_FIT_MD), ("code", C5_FIT), ("markdown", C5_CPU_MD), ("code", C5_CPU),
    ("markdown", C5_FINDINGS),
    ("markdown", C8_MD), ("code", C8_RF), ("markdown", C8_RF_MD), ("code", C8_RUN),
    ("markdown", C8_RESULTS_MD), ("code", C8_RESULTS), ("markdown", C8_PAIRED_MD), ("code", C8_PAIRED),
    ("markdown", C8_CLASS_MD), ("code", C8_CLASS), ("markdown", C8_FIT_MD), ("code", C8_FIT),
    ("markdown", C8_CPU_MD), ("code", C8_CPU), ("markdown", C8_FINDINGS),
    ("markdown", C6_MD), ("code", C6_SIZE), ("code", C6_RUN),
    ("markdown", C6_RESULTS_MD), ("code", C6_RESULTS), ("markdown", C6_PAIRED_MD), ("code", C6_PAIRED),
    ("markdown", C6_FIT_MD), ("code", C6_FIT), ("markdown", C6_PLOT_MD), ("code", C6_PLOT),
    ("markdown", C6_FINDINGS),
    ("markdown", BUDGET_MD), ("code", BUDGET), ("markdown", BUDGET_FINDINGS),
    ("markdown", C7_MD), ("code", C7_SIZE), ("markdown", C7_SIZE_MD), ("code", C7_RUN),
    ("markdown", C7_RESULTS_MD), ("code", C7_RESULTS), ("markdown", C7_PAIRED_MD), ("code", C7_PAIRED),
    ("markdown", C7_FIT_MD), ("code", C7_FIT), ("markdown", C7_CPU_MD), ("code", C7_CPU), ("markdown", C7_PLOT_MD), ("code", C7_PLOT),
    ("markdown", C7_FINDINGS),
]

P1_MD = r'''## 6. P1 `mobilenetv3s`: an ImageNet backbone, frozen and fine-tuned

**How it works.** Transfer learning reuses a network trained on a large dataset (ImageNet: 1.3 M photos, 1,000
classes) as a feature extractor for a new task (Chollet & Watson, ch. 8). The convolutional *backbone* is kept,
its classifier is replaced by a new head for our 9 classes, and then either
* **feature extraction**: the backbone stays *frozen* and only the head is trained, or
* **fine-tuning**: after the head has been trained on the frozen features, the backbone is unfrozen and the
  whole network is trained further with a small learning rate, so that the pretrained features adapt without
  being wiped out by the large gradients of a random head.

**Design.** MobileNetV3-Small (Howard et al., 2019), the efficiency-oriented backbone of the plan, built from
inverted residual blocks with depthwise convolutions, squeeze-and-excitation and hard-swish. Inside the model,
with built-in layers only:
* bilinear `Resizing` 32 → 96: the backbone halves the resolution five times, so a 32×32 input would end at
  1×1; 96 leaves 3×3;
* the grey spectrum repeated into 3 identical channels, and `Rescaling` [0, 1] → [−1, 1], the range the
  backbone was trained on;
* backbone with global average pooling (576 features), dropout 0.3, `Dense` 9 softmax.

BatchNorm stays frozen throughout, also when fine-tuning: its ImageNet statistics are kept (the Keras
transfer-learning recipe). In Keras 3, calling the backbone with `training=False` did not keep the statistics
fixed once it was unfrozen (measured while building `p1.train.unfreeze`), so the BatchNorm layers are frozen
explicitly.

**Two variants, the same 100-epoch budget and seeds.**

| Variant | Training | Question |
|---|---|---|
| frozen | 100 epochs, head only, cosine from 1e-3 (the standard protocol) | are ImageNet features useful for these spectra as they are? |
| fine-tuned | 20 epochs head only (cosine from 1e-3), then 80 epochs all layers but BatchNorm (cosine from 1e-4) | does adapting the pretrained features beat our own CNNs? |

20 epochs are enough for a linear head on 576 features to settle (the frozen run's training accuracy is flat
from about epoch 20 on). The fine-tuning rate 1e-4 is ten times the Keras guide's 1e-5, because spectra are far
from photographs and the features have to move further.

**Which parameter count.** The rubric counts *trainable* parameters. The frozen model trains 5,193 of its 944,313
parameters, but it stores and runs all of them, and its inference time is that of the full network. For pretrained
models the total is the honest size, so this section reports both and compares on the total.'''

P1_SIZE = r'''P1 = "mobilenetv3s"
P1_FT = config_name("mobilenetv3s", {}, {"after": 20, "learning_rate": 1e-4})
m = build_model("mobilenetv3s")
backbone = next(l for l in m.layers if isinstance(l, keras.Model))
frozen = count_params(m)
from p1.train import unfreeze
unfreeze(m)
tuned = count_params(m)
p1_size = pd.DataFrame({
    "frozen (head only)": frozen, "fine-tuning (all but BatchNorm)": tuned,
}).T
p1_size["MACs per image (M)"] = count_macs(m) / 1e6
p1_size["layers in backbone"] = len(backbone.layers)
display(p1_size.style.format({c: "{:,.0f}" for c in p1_size.columns} | {"MACs per image (M)": "{:.1f}"})
        .set_caption("MobileNetV3-Small at 96×96: parameters in each phase"))
print(f"backbone output {backbone.output.shape}, {sum(type(l).__name__ == 'DepthwiseConv2D' for l in backbone.layers)} depthwise convolutions; "
      f"for comparison C1 has 44,249 parameters and 7.2 M MACs")'''

P1_RUN = r'''FT = {"after": 20, "learning_rate": 1e-4}
configs = [ExperimentConfig("mobilenetv3s", {}, seed=s, fine_tune=ft, tags=["P1", "protocol:v3", "tier2"], **PROTOCOL)
           for ft in (None, FT) for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]
p1_runs = pd.DataFrame([{"config": config_name(r["model"], r["model_args"], r.get("fine_tune")), "seed": r["seed"],
                         "commit": r["git_commit"], "dirty": r["git_dirty"], "reload_ok": r["reload_ok"],
                         "epochs run": r["epochs_run"], "trainable": r["params_trainable"], "val acc": r["val"]["acc_all"]} for r in rows])
display(p1_runs.style.format({"val acc": "{:.2%}", "trainable": "{:,}"}).hide(axis="index").set_caption("P1 runs: provenance and checks"))'''

P1_RESULTS_MD = r'''### Results next to the own models

Mean ± sd over seeds 19–21. `params` is the trainable count at the end of training, `params total` everything the
model stores. `fk` and `errors` as in §1. The classical baseline R3 (PCA-100 + RBF-SVM, one deterministic run,
notebook 02 §2) scored 78.4% on this split.'''

P1_RESULTS = r'''res = fixed_runs()
P1_ORDER = ["cnn_base (width=32)", "cnn_base (head=gap)", "cnn_base", "cnn_base (width=8)", MX32, P1_FT, P1, "mlp"]
p1 = summarise(res, P1_ORDER)
p1.insert(5, "params total", res.groupby("config")["params_total"].first().reindex(P1_ORDER))
p1["gpu_ms"] = res.groupby("config")["timing_gpu.total_ms_median"].median().reindex(P1_ORDER)
p1["CPU × C1"] = p1["cpu_ms"] / p1.loc["cnn_base", "cpu_ms"]
display(p1.drop(columns="seeds").style.format({**FMT, "params total": "{:,.0f}", "gpu_ms": "{:.0f}", "CPU × C1": "{:.2f}"})
        .set_caption("MobileNetV3-Small (fine-tuned, frozen) next to the own models"))'''

P1_PAIRED_MD = r'''### Paired by seed

Fine-tuned minus frozen is a one-factor comparison (same model, seed and budget; only whether the backbone is
unfrozen after epoch 20). The others set P1 against the best own CNN, the reference CNN, and, for the frozen
variant, the other small classifier on fixed inputs: the MLP on raw pixels.'''

P1_PAIRED = r'''rows = []
for a, b, what in [(P1_FT, P1, "fine-tuning vs frozen backbone"),
                   (P1_FT, "cnn_base (width=32)", "fine-tuned vs best own CNN"),
                   (P1_FT, "cnn_base", "fine-tuned vs C1"),
                   (P1_FT, "cnn_base (width=8)", "fine-tuned vs smallest plain CNN"),
                   (P1, "mlp", "frozen ImageNet features vs MLP on pixels")]:
    d = paired(res, a, b)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  −  {b}", "what": what, **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "total params ×": p1.loc[a, "params total"] / p1.loc[b, "params total"], "CPU ×": p1.loc[a, "cpu_ms"] / p1.loc[b, "cpu_ms"]})
p1_pairs = pd.DataFrame(rows).set_index("comparison")
display(p1_pairs.style.format({c: "{:+.2f}" for c in p1_pairs.columns if c.startswith("seed") or c == "mean"}
                              | {"total params ×": "{:.1f}", "CPU ×": "{:.2f}"})
        .set_caption("Accuracy difference in points, paired by seed"))'''

P1_CURVES_MD = r'''### Training curves

Mean over the 3 seeds, per epoch: training accuracy (as logged, dropout active) and validation accuracy and loss,
with plain width 32 for reference. The dotted line marks the unfreezing after epoch 20.'''

P1_CURVES = r'''def mean_history(config, key):
    hs = [history(r) for r in res.loc[res["config"] == config, "run_id"]]
    return np.mean([h[key] for h in hs if h], axis=0)

CURVES = [(P1_FT, "fine-tuned", S2), (P1, "frozen", "#6250d6"), ("cnn_base (width=32)", "plain width 32", S1)]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
ep = np.arange(1, PROTOCOL["epochs"] + 1)
for cfg, label, colour in CURVES:
    axes[0].plot(ep, mean_history(cfg, "accuracy"), color=colour, lw=1.2, ls="--", alpha=0.8)
    axes[0].plot(ep, mean_history(cfg, "val_accuracy"), color=colour, lw=1.8, label=label)
    axes[1].plot(ep, mean_history(cfg, "val_loss"), color=colour, lw=1.8, label=label)
for ax in axes:
    ax.axvline(20, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("epoch")
axes[0].set_ylabel("accuracy (solid: validation, dashed: training)")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axes[0].set_ylim(0.3, 1.01)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
axes[1].set_ylabel("validation loss")
axes[1].text(21, axes[1].get_ylim()[1] * 0.97, "unfreeze", fontsize=7.5, color=INK_2, va="top")
fig.suptitle("MobileNetV3-Small: frozen vs fine-tuned (mean of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()
for cfg, label, _ in CURVES:
    vl = mean_history(cfg, "val_loss")
    print(f"{label:15s}: train acc {mean_history(cfg, 'accuracy')[-1]:.2%} (epoch 20: {mean_history(cfg, 'accuracy')[19]:.2%}), "
          f"val acc epoch 20 {mean_history(cfg, 'val_accuracy')[19]:.2%} → 21 {mean_history(cfg, 'val_accuracy')[20]:.2%} → 100 {mean_history(cfg, 'val_accuracy')[-1]:.2%}; "
          f"val loss min {vl.min():.3f} at epoch {vl.argmin() + 1}, final {vl[-1]:.3f}")'''

P1_CLASS_MD = r'''### Per class

Non-junk recall per class, mean of 3 seeds.'''

P1_CLASS = r'''rec = pd.DataFrame({c: recall_by_config(res, c) for c in [P1_FT, P1, "cnn_base (width=32)", "cnn_base"]}).T
rec["f↔k errors"] = p1["fk"].reindex(rec.index)
display(rec.style.format({c: "{:.1%}" for c in CLASSES} | {"f↔k errors": "{:.0f}"}).set_caption("Non-junk recall per class, mean of 3 seeds"))'''

P1_PLOT_MD = r'''### Accuracy against cost, all neural models

Every neural configuration under the fixed protocol, mean ± sd of 3 seeds. Parameters are the **total** stored
parameters (for the own models the same as the trainable count, up to BatchNorm statistics).'''

P1_PLOT = r'''LATER = ("efficientnetb0", "resnet50")  # §7's backbones; this section shows the picture with P1 only
allnn = summarise(res, sorted(c for c in res["config"].unique() if not c.startswith(LATER)))
allnn["params total"] = res.groupby("config")["params_total"].first().reindex(allnn.index)
def kind(c):
    return "pretrained" if c.startswith("mobilenetv3s") else "MLP" if c == "mlp" else "own CNNs"
allnn["kind"] = [kind(c) for c in allnn.index]
KIND_STYLE = {"own CNNs": (S1, "o", 5), "MLP": (S3, "s", 6), "pretrained": (S2, "D", 7)}
LABELS = {P1_FT: "MobileNetV3-S fine-tuned", P1: "MobileNetV3-S frozen", "mlp": "MLP", "cnn_base (width=32)": "plain w32",
          "cnn_base": "C1"}
P1_OFFSETS = {"params total": {"MobileNetV3-S fine-tuned": (-9, 0, "right"), "MobileNetV3-S frozen": (-9, 0, "right"),
                               "MLP": (8, 0, "left"), "plain w32": (8, 4, "left"), "C1": (8, -8, "left")},
              "cpu_ms": {"MobileNetV3-S fine-tuned": (-9, 0, "right"), "MobileNetV3-S frozen": (-9, 0, "right"),
                         "MLP": (8, 0, "left"), "plain w32": (8, 4, "left"), "C1": (8, -6, "left")}}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
for ax, col, xlabel in [(axes[0], "params total", "total parameters (log)"), (axes[1], "cpu_ms", "CPU ms for 4,500 images (log)")]:
    for k, (colour, marker, ms) in KIND_STYLE.items():
        part = allnn[allnn["kind"] == k]
        ax.errorbar(part[col], part["acc"], yerr=part["sd"], fmt=marker, color=colour, ms=ms, mec="white", mew=1,
                    elinewidth=1, capsize=0, zorder=3, label=k, alpha=0.9)
    for cfg, label in LABELS.items():
        r = allnn.loc[cfg]
        dx, dy, ha = P1_OFFSETS[col][label]
        ax.annotate(label, (r[col], r["acc"]), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=7.5, color=INK_2)
    ax.axhline(0.784, color=INK_2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].text(axes[0].get_xlim()[0] * 1.1, 0.784, "SVM baseline 78.4%", fontsize=7.5, color=INK_2, va="bottom")
axes[0].set_ylabel("validation accuracy, all images")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axes[0].legend(frameon=False, fontsize=8, loc="center left")
fig.suptitle("All neural models (fixed protocol, mean ± sd of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()'''

P1_FINDINGS = r'''### Findings: P1

__P1_FINDINGS__'''

SECTIONS += [
    ("markdown", P1_MD), ("code", P1_SIZE), ("code", P1_RUN),
    ("markdown", P1_RESULTS_MD), ("code", P1_RESULTS), ("markdown", P1_PAIRED_MD), ("code", P1_PAIRED),
    ("markdown", P1_CURVES_MD), ("code", P1_CURVES), ("markdown", P1_CLASS_MD), ("code", P1_CLASS),
    ("markdown", P1_PLOT_MD), ("code", P1_PLOT), ("markdown", P1_FINDINGS),
]


P23_MD = r'''## 7. P2 `efficientnetb0` and P3 `resnet50`: larger ImageNet backbones

§6 found that MobileNetV3-Small, fine-tuned, stays 2–4 points below the own CNNs. The plan's two larger backbones
test whether that is a matter of backbone capacity: **EfficientNet-B0** (Tan & Le, 2019; the accuracy-oriented
choice, compound-scaled inverted residual blocks with squeeze-and-excitation) and **ResNet50** (He et al., 2016;
the "big model" reference, bottleneck residual blocks). Same input adaptation, head, recipe, budget and seeds as
P1 (`ADR-pretrained-fine-tuning`); only the input range differs per backbone:
* EfficientNet-B0 carries its own rescaling and ImageNet normalisation and takes [0, 255]: the model multiplies by 255;
* ResNet50 expects "caffe" input: [0, 255] in BGR order with the ImageNet channel means subtracted. The three
  channels are the same grey image, so `Rescaling(255)` and a fixed `Normalization` by the BGR means reproduce
  `preprocess_input` exactly (checked: maximum difference 0).

As in the plan, EfficientNet-B0 is run frozen and fine-tuned, ResNet50 fine-tuned only (§6 showed what frozen
ImageNet features are worth here).'''

P23_SIZE = r'''size = {}
for name in ("mobilenetv3s", "efficientnetb0", "resnet50"):
    m = build_model(name)
    fz = count_params(m)
    unfreeze(m)
    size[name] = {"params total": fz["params_total"], "trainable, frozen": fz["params_trainable"],
                  "trainable, fine-tuning": count_params(m)["params_trainable"], "MACs per image (M)": count_macs(m) / 1e6,
                  "layers in backbone": len(next(l for l in m.layers if isinstance(l, keras.Model)).layers)}
size["cnn_base (width=32)"] = {"params total": 158249, "trainable, frozen": np.nan, "trainable, fine-tuning": 157609,
                               "MACs per image (M)": count_macs(build_model("cnn_base", width=32)) / 1e6, "layers in backbone": np.nan}
display(pd.DataFrame(size).T.style.format({"params total": "{:,.0f}", "trainable, frozen": "{:,.0f}", "trainable, fine-tuning": "{:,.0f}",
                                           "MACs per image (M)": "{:,.1f}", "layers in backbone": "{:.0f}"}, na_rep="")
        .set_caption("The three ImageNet backbones at 96×96, with plain width 32 for scale"))'''

P23_RUN = r'''P2, P2_FT = "efficientnetb0", config_name("efficientnetb0", {}, FT)
P3_FT = config_name("resnet50", {}, FT)
P23_GRID = [("resnet50", FT, "P3"), ("efficientnetb0", FT, "P2"), ("efficientnetb0", None, "P2")]
configs = [ExperimentConfig(m, {}, seed=s, fine_tune=ft, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, ft, t in P23_GRID for s in PROTOCOL_SEEDS]
run_parallel(configs, gpus=(0, 1))  # trains only what is not logged yet
rows = [run_once(cfg, data) for cfg in configs]
p23_runs = pd.DataFrame([{"config": config_name(r["model"], r["model_args"], r.get("fine_tune")), "seed": r["seed"],
                          "commit": r["git_commit"], "dirty": r["git_dirty"], "reload_ok": r["reload_ok"],
                          "epochs run": r["epochs_run"], "trainable": r["params_trainable"], "val acc": r["val"]["acc_all"],
                          "train min": r["train_seconds"] / 60} for r in rows])
display(p23_runs.style.format({"val acc": "{:.2%}", "trainable": "{:,}", "train min": "{:.0f}"}).hide(axis="index")
        .set_caption("P2 and P3 runs: provenance and checks"))'''

P23_RESULTS_MD = r'''### Results: all three backbones next to the own models

Mean ± sd over seeds 19–21; columns as in §6.'''

P23_RESULTS = r'''res = fixed_runs()
P23_ORDER = ["cnn_base (width=32)", "cnn_base", "cnn_base (width=8)", P3_FT, P2_FT, P1_FT, P2, P1, "mlp"]
p23 = summarise(res, P23_ORDER)
p23.insert(5, "params total", res.groupby("config")["params_total"].first().reindex(P23_ORDER))
p23["gpu_ms"] = res.groupby("config")["timing_gpu.total_ms_median"].median().reindex(P23_ORDER)
p23["CPU × C1"] = p23["cpu_ms"] / p23.loc["cnn_base", "cpu_ms"]
display(p23.drop(columns="seeds").style.format({**FMT, "params total": "{:,.0f}", "gpu_ms": "{:.0f}", "CPU × C1": "{:.1f}"})
        .set_caption("Pretrained backbones (middle) next to the own models"))'''

P23_PAIRED_MD = r'''### Paired by seed

Fine-tuned minus frozen for EfficientNet-B0 (one factor, as for P1); the backbones against each other (same
recipe, different backbone); the best of them against plain width 32.'''

P23_PAIRED = r'''rows = []
for a, b, what in [(P2_FT, P2, "EfficientNet-B0: fine-tuning vs frozen"),
                   (P2, P1, "frozen features: EfficientNet-B0 vs MobileNetV3-S"),
                   (P2_FT, P1_FT, "fine-tuned: EfficientNet-B0 vs MobileNetV3-S"),
                   (P3_FT, P1_FT, "fine-tuned: ResNet50 vs MobileNetV3-S"),
                   (P3_FT, P2_FT, "fine-tuned: ResNet50 vs EfficientNet-B0"),
                   (P2_FT, "cnn_base (width=32)", "EfficientNet-B0 fine-tuned vs best own CNN"),
                   (P3_FT, "cnn_base (width=32)", "ResNet50 fine-tuned vs best own CNN")]:
    d = paired(res, a, b)
    mean, lo, hi = t_interval(d)
    rows.append({"comparison": f"{a}  −  {b}", "what": what, **{f"seed {s}": d[s] for s in d.index},
                 "mean": mean, "95% CI": f"[{lo:+.2f}, {hi:+.2f}]",
                 "total params ×": p23.loc[a, "params total"] / p23.loc[b, "params total"], "CPU ×": p23.loc[a, "cpu_ms"] / p23.loc[b, "cpu_ms"]})
p23_pairs = pd.DataFrame(rows).set_index("comparison")
display(p23_pairs.style.format({c: "{:+.2f}" for c in p23_pairs.columns if c.startswith("seed") or c == "mean"}
                               | {"total params ×": "{:.1f}", "CPU ×": "{:.2f}"})
        .set_caption("Accuracy difference in points, paired by seed"))'''

P23_CURVES_MD = r'''### Training curves and per-class recall

Mean over 3 seeds per epoch, as in §6 (solid: validation, dashed: training; dotted line: unfreezing).'''

P23_CURVES = r'''CURVES = [(P3_FT, "ResNet50 fine-tuned", "#e87ba4"), (P2_FT, "EfficientNet-B0 fine-tuned", "#eda100"),
          (P1_FT, "MobileNetV3-S fine-tuned", S2), (P2, "EfficientNet-B0 frozen", "#6250d6"), ("cnn_base (width=32)", "plain width 32", S1)]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for cfg, label, colour in CURVES:
    axes[0].plot(ep, mean_history(cfg, "accuracy"), color=colour, lw=1.1, ls="--", alpha=0.7)
    axes[0].plot(ep, mean_history(cfg, "val_accuracy"), color=colour, lw=1.7, label=label)
    axes[1].plot(ep, mean_history(cfg, "val_loss"), color=colour, lw=1.7, label=label)
for ax in axes:
    ax.axvline(20, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("epoch")
axes[0].set_ylabel("accuracy (solid: validation, dashed: training)")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axes[0].set_ylim(0.3, 1.01)
axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
axes[1].set_ylabel("validation loss")
fig.suptitle("Pretrained backbones (mean of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()
for cfg, label, _ in CURVES:
    vl = mean_history(cfg, "val_loss")
    print(f"{label:27s}: train acc {mean_history(cfg, 'accuracy')[-1]:.2%}, val acc epoch 20 {mean_history(cfg, 'val_accuracy')[19]:.2%} "
          f"→ 21 {mean_history(cfg, 'val_accuracy')[20]:.2%} → 100 {mean_history(cfg, 'val_accuracy')[-1]:.2%}; "
          f"val loss min {vl.min():.3f} at epoch {vl.argmin() + 1}, final {vl[-1]:.3f}")
rec = pd.DataFrame({c: recall_by_config(res, c) for c in [P3_FT, P2_FT, P1_FT, P2, "cnn_base (width=32)"]}).T
rec["f↔k errors"] = p23["fk"].reindex(rec.index)
display(rec.style.format({c: "{:.1%}" for c in CLASSES} | {"f↔k errors": "{:.0f}"}).set_caption("Non-junk recall per class, mean of 3 seeds"))'''

P23_PLOT_MD = r'''### Accuracy against cost, all neural models

As in §6, with all three backbones; parameters are the total stored.'''

P23_PLOT = r'''allnn = summarise(res, sorted(res["config"].unique()))
allnn["params total"] = res.groupby("config")["params_total"].first().reindex(allnn.index)
PRE = ("mobilenetv3s", "efficientnetb0", "resnet50")
allnn["kind"] = ["pretrained" if c.startswith(PRE) else "MLP" if c == "mlp" else "own CNNs" for c in allnn.index]
LABELS = {P3_FT: "ResNet50 ft", P2_FT: "EfficientNet-B0 ft", P1_FT: "MobileNetV3-S ft", P2: "EfficientNet-B0 frozen",
          P1: "MobileNetV3-S frozen", "mlp": "MLP", "cnn_base (width=32)": "plain w32", "cnn_base": "C1"}
P23_OFFSETS = {"params total": {"plain w32": (8, 4, "left"), "C1": (8, -8, "left"), "MLP": (8, 0, "left")},
               "cpu_ms": {"plain w32": (8, 4, "left"), "C1": (8, -6, "left"), "MLP": (8, 0, "left")}}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, col, xlabel in [(axes[0], "params total", "total parameters (log)"), (axes[1], "cpu_ms", "CPU ms for 4,500 images (log)")]:
    for k, (colour, marker, ms) in KIND_STYLE.items():
        part = allnn[allnn["kind"] == k]
        ax.errorbar(part[col], part["acc"], yerr=part["sd"], fmt=marker, color=colour, ms=ms, mec="white", mew=1,
                    elinewidth=1, capsize=0, zorder=3, label=k, alpha=0.9)
    for cfg, label in LABELS.items():
        r = allnn.loc[cfg]
        dx, dy, ha = P23_OFFSETS[col].get(label, (-9, 0, "right"))
        ax.annotate(label, (r[col], r["acc"]), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center", fontsize=7.5, color=INK_2)
    ax.axhline(0.784, color=INK_2, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[0].text(axes[0].get_xlim()[0] * 1.1, 0.784, "SVM baseline 78.4%", fontsize=7.5, color=INK_2, va="bottom")
axes[0].set_ylabel("validation accuracy, all images")
axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axes[0].legend(frameon=False, fontsize=8, loc="center left")
fig.suptitle("All neural models with the three ImageNet backbones (mean ± sd of 3 seeds)", fontsize=11, fontweight="bold")
fig.tight_layout()
plt.show()'''

P23_FINDINGS = r'''### Findings: P2 and P3

__P23_FINDINGS__'''

SECTIONS += [
    ("markdown", P23_MD), ("code", P23_SIZE), ("code", P23_RUN),
    ("markdown", P23_RESULTS_MD), ("code", P23_RESULTS), ("markdown", P23_PAIRED_MD), ("code", P23_PAIRED),
    ("markdown", P23_CURVES_MD), ("code", P23_CURVES), ("markdown", P23_PLOT_MD), ("code", P23_PLOT),
    ("markdown", P23_FINDINGS),
]
