"""Build overnight_model_search.html: the 2026-11-25 search for a better model (research/NOTES.md).

    cd personal/pages/overnight-model-search && ../../../.venv/bin/python3 build.py

Reads research/out/*.json (one file per research run; git-ignored) and results/runs.jsonl, and writes the
collected numbers to src_data/page_data.json, so the page can be rebuilt later without research/out
(then the cached file is used). Pictures in src_data/ are embedded. Validation and cross-validation only:
no number here comes from the hold-out test part.
"""
import base64
import collections
import glob
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

here = Path(__file__).resolve().parent
repo = here.parents[2]
out = repo / "research" / "out"
cache = here / "src_data" / "page_data.json"
SRC = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}


def interval(d):
    """Mean and 95% t-interval of paired differences (in points)."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()), None, None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def collect():
    runs = collections.defaultdict(dict)  # (tag, "val" | "cv") -> {(fold, seed): row}
    for f in glob.glob(str(out / "*.json")):
        r = json.load(open(f))
        if "tag" in r and "fold" in r:
            runs[(r["tag"], "cv" if r["fold"] >= 0 else "val")][(r["fold"], r["seed"])] = r

    def val(tag):
        rs = runs[(tag, "val")]
        acc = [100 * r["acc_all"] for r in rs.values()]
        return {"tag": tag, "n": len(rs), "mean": float(np.mean(acc)), "min": float(min(acc)), "max": float(max(acc)),
                "params": next(iter(rs.values()))["params"], "nonjunk": float(np.mean([100 * r["acc_nonjunk"] for r in rs.values()]))}

    def paired(a, b, kind="val"):
        ra, rb = runs[(a, kind)], runs[(b, kind)]
        keys = sorted(set(ra) & set(rb))
        m, lo, hi = interval([100 * (rb[k]["correct"] / rb[k]["n_val"] - ra[k]["correct"] / ra[k]["n_val"]) for k in keys])
        return {"diff": m, "lo": lo, "hi": hi, "pairs": len(keys)}

    def stages(tag):
        if tag.startswith("f_"):
            return tag[2:].replace("_gap", "").replace("_e300", "").replace("-", ",").replace("_", " | ")
        return {"base_e300": "32,32 | 64,64 | 128", "base_nd": "32,32 | 64,64 | 128", "s_c211_e300": "32,32 | 64 | 128",
                "s_w32_c211": "32,32 | 64 | 128", "s_w24_e300": "24,24 | 48,48 | 96", "s_w24": "24,24 | 48,48 | 96",
                "s_w16_e300": "16,16 | 32,32 | 64", "s_w16": "16,16 | 32,32 | 64", "w48_e300": "48,48 | 96,96 | 192",
                "s_w20": "20,20 | 40,40 | 80"}[tag]

    frontier = []
    for tag in ("base_e300", "s_c211_e300", "s_w24_e300", "s_w16_e300", "w48_e300", "f_16-16_32_64_e300",
                "f_16-32_64_128_e300", "f_20-20_40_80_e300", "f_24-24_48_96_e300", "f_32-32_64_64_e300",
                "f_32-32_64_96_e300", "f_32_64_128_e300"):
        frontier.append({**val(tag), "epochs": 300, "stages": stages(tag)})
    for tag in ("base_nd", "s_w32_c211", "s_w24", "s_w20", "s_w16"):
        frontier.append({**val(tag), "epochs": 100, "stages": stages(tag)})

    ideas = []
    for label, tag, ref, group in (
            ("SAM (sharpness-aware minimisation), rho 0.05", "sam05", "base", "100 epochs"),
            ("Auxiliary head that redraws the digit", "aux1", "base", "100 epochs"),
            ("Teacher: 3 digit-domain CNNs", "d_img3", "base_nd", "100 epochs"),
            ("Teacher: 3 digit-domain + 3 spectrum CNNs", "d_x6", "base_nd", "100 epochs"),
            ("same, temperature 2", "d_x6_t2", "base_nd", "100 epochs"),
            ("same, teacher only (no labels)", "d_x6_a0", "base_nd", "100 epochs"),
            ("same, with warps 1.5x stronger", "d_x6_sc15", "base_nd", "100 epochs"),
            ("same, with blends of two digits", "d_x6_mix", "base_nd", "100 epochs"),
            ("Teacher: 3 spectrum CNNs, temperature 2", "d_spec3_t2", "base_nd", "100 epochs"),
            ("GAP head instead of Flatten", "s_w32_gap", "base_nd", "100 epochs"),
            ("Half-plane input (rows 0-16 only)", "s_half32", "base_nd", "100 epochs"),
            ("300 epochs instead of 100", "base_e300", "base_nd", "100 epochs"),
            ("600 epochs", "base_e600", "base_e300", "300 epochs"),
            ("1,000 epochs", "base_e1000", "base_e300", "300 epochs"),
            ("Teacher: 3 digit-domain + 3 spectrum CNNs", "d_x6_e300", "base_e300", "300 epochs"),
            ("Elastic bend up to 1.5 px (from 1)", "a_el15_e300", "base_e300", "300 epochs"),
            ("All augmentation ranges x1.25", "a_sc125_e300", "base_e300", "300 epochs"),
            ("Stroke thickness change", "a_stroke_e300", "base_e300", "300 epochs"),
            ("Dropout 0.5 (from 0.3)", "h_do5_e300", "base_e300", "300 epochs"),
            ("Label smoothing 0.1 (from 0.05)", "h_ls10_e300", "base_e300", "300 epochs"),
            ("Learning rate 2e-3 (from 1e-3)", "h_lr2_e300", "base_e300", "300 epochs"),
            ("Weight decay 5e-4 (from 1e-4)", "h_wd5_e300", "base_e300", "300 epochs"),
            ("Width 48 (340k parameters)", "w48_e300", "base_e300", "300 epochs"),
            ("GAP head instead of Flatten", "gap_e300", "base_e300", "300 epochs"),
            ("Half-plane input (rows 0-16 only)", "s_half32_e300", "base_e300", "300 epochs"),
            ("Drop 102 rejected training labels", "clean05_e300", "base_e300", "300 epochs"),
            ("Drop 203 rejected training labels", "clean10_e300", "base_e300", "300 epochs")):
        ideas.append({"label": label, "tag": tag, "ref": ref, "group": group, "mean": val(tag)["mean"],
                      "ref_mean": val(ref)["mean"], **paired(ref, tag)})

    def cv(tag):
        rs = runs[(tag, "cv")]
        return {"acc": 100 * sum(r["correct"] for r in rs.values()) / sum(r["n_val"] for r in rs.values()),
                "params": next(iter(rs.values()))["params"], "runs": len(rs)}

    cvrows = []
    for label, tag in (("Current recipe: 32,32 | 64,64 | 128, 100 epochs", "base_nd"),
                       ("32,32 | 64,64 | 128, 300 epochs", "base_e300"),
                       ("32,32 | 64 | 128, 300 epochs", "s_c211_e300"),
                       ("24,24 | 48 | 96, 300 epochs", "f_24-24_48_96_e300"),
                       ("16,16 | 32,32 | 64, 300 epochs", "s_w16_e300"),
                       ("16,16 | 32 | 64, 300 epochs", "f_16-16_32_64_e300"),
                       ("32,32 | 64,64 | 128, 300 epochs, 0.6% rejected labels dropped", "clean05_e300"),
                       ("32,32 | 64 | 128, 300 epochs, 0.6% rejected labels dropped", "clean05_c211_e300")):
        row = {"label": label, **cv(tag)}
        if tag != "base_nd":
            row.update(paired("base_nd", tag, "cv"))
        cvrows.append(row)
    cv_extra = {"c211_vs_full": paired("base_e300", "s_c211_e300", "cv"),
                "clean_vs_full": paired("base_e300", "clean05_e300", "cv"),
                "clean_c211_vs_c211": paired("s_c211_e300", "clean05_c211_e300", "cv")}

    curve = [{"label": lab, **val(tag)} for lab, tag in (("50% of the digits, 600 epochs", "fr50_e600"),
                                                         ("75% of the digits, 400 epochs", "fr75_e400"),
                                                         ("100% of the digits, 300 epochs", "base_e300"))]
    epochs = [{"epochs": e, **val(tag)} for e, tag in ((100, "base_nd"), (300, "base_e300"), (600, "base_e600"),
                                                       (1000, "base_e1000"))]
    domain = {"spectrum": val("base"), "digit": val("timg")}
    fk = json.load(open(out / "fk_summary.json"))
    round2 = json.load(open(out / "round2_summary.json"))  # research/a10_round2.py
    for row in round2["rows"]:
        row.pop("ref_correct", None)
    return {"frontier": frontier, "ideas": ideas, "cv": cvrows, "cv_extra": cv_extra, "curve": curve,
            "epochs": epochs, "domain": domain, "fk": fk, "round2": round2}


def official():
    """Finalists run through p1.runner (deterministic, logged, timed): rows of results/runs.jsonl."""
    g = collections.defaultdict(dict)
    for line in open(repo / "results" / "runs.jsonl"):
        r = json.loads(line)
        if (r.get("model") != "cnn_base" or r.get("augment") != SRC or r.get("label_smoothing") != 0.05
                or r.get("schedule") != "cosine" or r.get("distill_from") or r["model_args"].get("width") not in (24, 32)):
            continue
        key = (r["model_args"]["width"], tuple(r["model_args"].get("convs_per_stage", [2, 2, 1])), r["epochs"])
        g[key][r["seed"]] = r
    rows = []
    base = g[(32, (2, 2, 1), 100)]
    for key, label in (((32, (2, 2, 1), 100), "Current recipe: 32,32 | 64,64 | 128, 100 epochs"),
                       ((32, (2, 2, 1), 300), "32,32 | 64,64 | 128, 300 epochs"),
                       ((32, (2, 1, 1), 300), "32,32 | 64 | 128, 300 epochs"),
                       ((24, (2, 1, 1), 300), "24,24 | 48 | 96, 300 epochs"),
                       ((32, (2, 1, 1), 100), "32,32 | 64 | 128, 100 epochs")):
        v = g[key]
        if not v:
            continue
        seeds = sorted(v)
        correct = [round(v[s]["val"]["acc_all"] * 4500) for s in seeds]
        row = {"label": label, "epochs": key[2], "params": v[seeds[0]]["params_trainable"], "macs": v[seeds[0]]["macs"],
               "seeds": seeds, "correct": correct, "mean": float(np.mean(correct) / 45),
               "nonjunk": float(100 * np.mean([v[s]["val"]["acc_nonjunk"] for s in seeds])),
               "cpu_ms": float(np.median([v[s]["timing_cpu"]["total_ms_median"] for s in seeds])),
               "gpu_ms": float(np.median([v[s]["timing_gpu"]["total_ms_median"] for s in seeds])),
               "run_seed19": v[19]["run_id"] if 19 in v else None}
        if key != (32, (2, 2, 1), 100):
            both = sorted(set(base) & set(v))
            m, lo, hi = interval([(round(v[s]["val"]["acc_all"] * 4500) - round(base[s]["val"]["acc_all"] * 4500)) / 45
                                  for s in both])
            row.update(diff=m, lo=lo, hi=hi, pairs=len(both))
        rows.append(row)
    return rows


if out.exists() and glob.glob(str(out / "*.json")):
    data = collect()
    data["official"] = official()
    cache.write_text(json.dumps(data, indent=1))
else:
    data = json.loads(cache.read_text())


def img(name):
    return "data:image/png;base64," + base64.b64encode((here / "src_data" / name).read_bytes()).decode()


html = (here / "src" / "template.html").read_text()
html = html.replace("__DATA__", json.dumps(data)).replace("__FK_PICTURE__", img("fk_picture.png"))
html = html.replace("__DROPPED_PICTURE__", img("dropped_train.png"))
(here / "overnight_model_search.html").write_text(html)
print("wrote", here / "overnight_model_search.html", f"({len(html) / 1e6:.2f} MB)")
