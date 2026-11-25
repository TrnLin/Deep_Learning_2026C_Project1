"""Build proposed_vs_current_model.html: the current final model next to the proposed one, layer by layer.

    cd personal/pages/proposed-vs-current-model && ../../../.venv/bin/python3 build.py

Layers, parameters, MACs and receptive fields come from the Keras models themselves (p1.models, built on the CPU).
Accuracy and timings come from results/runs.jsonl (project pipeline, deterministic, seeds 19-24); cross-validation
and research-run numbers come from the cached data of the overnight-search page. Everything collected is written
to src_data/page_data.json, which is used as a fallback when TensorFlow or the results are not available.
The overfitting section reads src_data/overfit.json, written by overfit.py (needs the run folders and a GPU).
Validation and cross-validation only: no number here comes from the hold-out test part.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

here = Path(__file__).resolve().parent
repo = here.parents[2]
cache = here / "src_data" / "page_data.json"
SRC = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
MODELS = {"current": (2, 2, 1), "proposed": (2, 1, 1)}


def interval(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": float(d.mean()), "lo": float(d.mean() - h), "hi": float(d.mean() + h), "pairs": len(d)}


def describe(cps):
    """Blocks of cnn_base width 32 with these convolutions per stage, with shapes, parameters, MACs, receptive field."""
    from keras import layers
    from p1.models import build_model
    m = build_model("cnn_base", width=32, convs_per_stage=cps)
    blocks, stage, idx, rf, jump = [], 1, 0, 1, 1
    L = m.layers
    for i, l in enumerate(L):
        shape = [int(v) for v in l.output.shape[1:]]
        if isinstance(l, layers.Conv2D):
            bn = L[i + 1]
            rf += 2 * jump
            trainable = int(np.prod(l.kernel.shape)) + 2 * shape[-1]
            blocks.append({"kind": "conv", "key": f"s{stage}c{idx}", "stage": stage, "filters": shape[-1], "shape": shape,
                           "weights": int(np.prod(l.kernel.shape)), "bn": 2 * shape[-1], "params": trainable,
                           "macs": shape[0] * shape[1] * int(np.prod(l.kernel.shape)), "rf": rf,
                           "in_channels": int(l.kernel.shape[2]), "bn_stats": bn.count_params() - 2 * shape[-1]})
            idx += 1
        elif isinstance(l, layers.MaxPooling2D):
            rf += jump
            jump *= 2
            blocks.append({"kind": "pool", "key": f"s{stage}p", "stage": stage, "shape": shape, "rf": rf})
            stage, idx = stage + 1, 0
        elif isinstance(l, layers.Flatten):
            blocks.append({"kind": "flatten", "key": "flatten", "shape": shape})
        elif isinstance(l, layers.Dropout):
            blocks.append({"kind": "dropout", "key": "dropout", "shape": shape, "rate": l.rate})
        elif isinstance(l, layers.Dense):
            blocks.append({"kind": "dense", "key": "dense", "shape": shape, "params": l.count_params(),
                           "macs": int(np.prod(l.kernel.shape))})
    trainable = int(sum(int(np.prod(v.shape)) for v in m.trainable_variables))
    return {"cps": list(cps), "blocks": blocks, "trainable": trainable, "total": int(m.count_params()),
            "macs": int(sum(b.get("macs", 0) for b in blocks)), "rf_grid": rf,
            "rf_last_conv": [b["rf"] for b in blocks if b["kind"] == "conv"][-1],
            "conv_layers": sum(b["kind"] == "conv" for b in blocks)}


def measured():
    """Project-pipeline runs: architecture x epochs."""
    g = collections.defaultdict(dict)
    for line in open(repo / "results" / "runs.jsonl"):
        r = json.loads(line)
        if (r.get("model") != "cnn_base" or r.get("augment") != SRC or r.get("label_smoothing") != 0.05
                or r.get("schedule") != "cosine" or r.get("distill_from") or r["model_args"].get("width") != 32):
            continue
        g[(tuple(r["model_args"].get("convs_per_stage", [2, 2, 1])), r["epochs"])][r["seed"]] = r
    cells, correct = {}, {}
    for name, cps in MODELS.items():
        for ep in (100, 300):
            v = g[(cps, ep)]
            seeds = sorted(v)
            c = {s: round(v[s]["val"]["acc_all"] * 4500) for s in seeds}
            correct[(name, ep)] = c
            cells[f"{name}_{ep}"] = {"mean": float(np.mean(list(c.values())) / 45), "seeds": seeds, "correct": list(c.values()),
                                     "nonjunk": float(100 * np.mean([v[s]["val"]["acc_nonjunk"] for s in seeds])),
                                     "run_seed19": v[19]["run_id"]}
    timing = {}
    for name, cps in MODELS.items():
        rows = [r for ep in (100, 300) for r in g[(cps, ep)].values()]
        timing[name] = {"cpu_ms": float(np.median([r["timing_cpu"]["total_ms_median"] for r in rows])),
                        "gpu_ms": float(np.median([r["timing_gpu"]["total_ms_median"] for r in rows])), "runs": len(rows),
                        "cpu_lo": float(min(r["timing_cpu"]["total_ms_median"] for r in rows)),
                        "cpu_hi": float(max(r["timing_cpu"]["total_ms_median"] for r in rows))}

    def paired(a, b):
        ca, cb = correct[a], correct[b]
        return interval([(cb[s] - ca[s]) / 45 for s in sorted(set(ca) & set(cb))])

    effects = {"conv_at_100": paired(("current", 100), ("proposed", 100)), "conv_at_300": paired(("current", 300), ("proposed", 300)),
               "epochs_current": paired(("current", 100), ("current", 300)), "epochs_proposed": paired(("proposed", 100), ("proposed", 300)),
               "both": paired(("current", 100), ("proposed", 300))}
    return {"cells": cells, "timing": timing, "effects": effects}


def other():
    """Cross-validation and research-run numbers, from the overnight-search page's cached data."""
    d = json.loads((here.parent / "overnight-model-search" / "src_data" / "page_data.json").read_text())
    cv = {r["label"]: r for r in d["cv"]}
    r2 = {r["tag"]: r for r in d["round2"]["rows"]}
    return {"cv_current_100": cv["Current recipe: 32,32 | 64,64 | 128, 100 epochs"]["acc"],
            "cv_current_300": cv["32,32 | 64,64 | 128, 300 epochs"]["acc"], "cv_proposed_300": cv["32,32 | 64 | 128, 300 epochs"]["acc"],
            "cv_conv_at_300": d["cv_extra"]["c211_vs_full"],
            "cv_both": {k: cv["32,32 | 64 | 128, 300 epochs"][k] for k in ("diff", "lo", "hi", "pairs")},
            "research_conv_at_100": {k: r2["n_c211"][k] for k in ("diff", "lo", "hi")}}


try:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, str(repo / "src"))
    data = {"models": {name: describe(cps) for name, cps in MODELS.items()}, **measured(), "other": other()}
    cache.write_text(json.dumps(data, indent=1))
except (ImportError, FileNotFoundError, KeyError) as error:
    print("using cached data:", error)
    data = json.loads(cache.read_text())

data["overfit"] = json.loads((here / "src_data" / "overfit.json").read_text())  # written by overfit.py
html = (here / "src" / "template.html").read_text().replace("__DATA__", json.dumps(data))
(here / "proposed_vs_current_model.html").write_text(html)
print("wrote", here / "proposed_vs_current_model.html", f"({len(html) / 1e3:.0f} kB)")
