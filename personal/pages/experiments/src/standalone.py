"""Experiments recorded outside results/runs.jsonl, for the "Standalone experiments" section of the page.

Two outputs, both read straight from the project's own results files (nothing is re-run or re-scored):

* entries: one row per trained model, ensemble, evaluation, calibration, compression, benchmark or audit, pulled
  from the authoritative results JSON by a small extractor per file (EXTRACTORS below). Every row says what it is
  (kind), whether it is one seed or an aggregate over seeds (level), which split it was measured on (original
  validation, alternate validation, cross-validation fold, hold-out test), and which file it came from.
* catalog: one row per results file (every *.json / *.jsonl / *.html in results/), with its role, the run ids it
  mentions and whether they are already in results/runs.jsonl, the curated rows it produced, and an automatic
  scan of every accuracy-like record inside it. Files without an extractor still appear here, so nothing is lost.

Double counting: a run already logged in results/runs.jsonl never gets a training row here; rows that only
re-evaluate or combine logged runs list those run ids in `logged_runs` so the page can link to them.
Hold-out test numbers (kind "holdout") are kept out of every ranking on the page.

Usage: python3 standalone.py [project_root]  -> writes ../cache/standalone.json (build_html.py also imports it).
"""

import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[3]  # the checkout this page lives in
PAGE_TO_ROOT = "../../../"  # experiments.html -> project root, for artifact links

ORIGINAL = "ce1ae4ceb3b1"  # development split of the main table
ALTERNATE = "734e79c58d00"  # alternate development split (results/alternate-split-validation.json)
N_VAL = 4500
RUN_ID = re.compile(r"\d{8}-\d{6}_[a-z0-9_]+?_[0-9a-f]{8}")

# Role of each results file in the catalog. Files not listed get a generic role from their name.
FILE_ROLES = {
    "acb-reparam-validation.json": ("evaluation", "ACB structural reparameterisation (runs logged) + folded export check"),
    "accuracy-size-paired.json": ("evaluation", "Paired three-seed accuracy-vs-size comparisons against the incumbent"),
    "alternate-split-validation.json": ("training", "Alternate development split: 3 models trained and evaluated"),
    "bn-recalibration-validation.json": ("calibration", "BatchNorm moving-statistics recalibration, 3 + 1 models"),
    "budget-cascade-validation.json": ("ensemble", "Budget cascade: spectrum CNN routes uncertain images to the source CNN"),
    "compact-bottleneck.json": ("evaluation", "Bottleneck CNN (runs logged) summary + compact export check"),
    "compact-source-pair-validation.json": ("ensemble", "Width-16 source CNN pair (seeds 19 + 20) as one model"),
    "textbook-ch8-validation.json": ("evaluation", "Chapter 8 textbook convnets (runs logged) summary + Cell 2 reload and GPU timing"),
    "ensemble-package-validation.json": ("benchmark", "Three-seed rotation ensemble packaged as one Keras file: speed"),
    "final-model-holdout-plan.json": ("plan", "Pre-registered hold-out test plan for the final model"),
    "final-model-holdout-result.json": ("holdout", "Hold-out test score of the final model (scored once)"),
    "fk-expert-seeds-validation.json": ("training", "f/k expert, seeds 19-21, blended with the backup ensemble"),
    "fk-hard-examples-validation.json": ("training", "f/k expert with hard-example weighting, seeds 19-21"),
    "fk-hard-training-indices.txt": ("data", "Training indices used by the hard-example f/k experts"),
    "fk-specialist-validation.json": ("training", "f/k specialist (seed 21) behind the backup ensemble"),
    "forest-blends-validation.json": ("ensemble", "Random forest trained on spectra, blended with CNN / ResNet50"),
    "forest-judge-validation.json": ("ensemble", "Stacked judge (2-fold) over CNN + forest probabilities"),
    "frozen-feature-fusion-validation.json": ("training", "Head trained on frozen CNN + ResNet50 features"),
    "fused-inference-speed.json": ("benchmark", "BatchNorm folding of the submitted model: parity and speed"),
    "hybrid_cnn-holdout-plan.json": ("plan", "Superseded hold-out plan for the rotation ensemble (never scored)"),
    "hybrid_cnn.json": ("main-table", "Rotation ensemble benchmark; already shown in the main table"),
    "hybrid_cnn_source.json": ("main-table", "Source-augmented ensemble benchmark; already shown in the main table"),
    "hybrid_cnn_specialists.json": ("main-table", "Specialist ensembles; already shown in the main table"),
    "multiview-sources-validation.json": ("evaluation", "Source CNNs with 1 vs 3 phase-retrieval views"),
    "packed-third-view.json": ("benchmark", "Packed vs padded third-view reconstruction (early exit): speed"),
    "parallel-scale-reconstruction.json": ("benchmark", "Parallel log-range search in phase retrieval: speed + parity"),
    "phase-retrieval-controls.json": ("audit", "Phase-retrieval round-trip error on real vs synthetic spectra"),
    "resnet-judge-validation.json": ("ensemble", "Stacked judge (2-fold) over CNN + ResNet50 probabilities"),
    "rotation-ensemble-validation.json": ("ensemble", "Rotation ensemble with test-time views"),
    "shift-robustness-validation.json": ("audit", "Robustness of none / rotation / source augmentation to shifted inputs"),
    "short-hio-cascade.json": ("ensemble", "Budget cascade with 200 instead of 800 HIO iterations"),
    "short-hio-source.json": ("benchmark", "Source predictor with 200 HIO iterations: accuracy and speed"),
    "source-augmentation-cv.jsonl": ("training", "3-fold cross-validation of none / rotation / source augmentation"),
    "source-cascade-validation.json": ("ensemble", "Source cascade (margin 0.25), seeds 19-21"),
    "source-classifier-validation.json": ("training", "Source CNN width 32, seeds 19-21, and its ensembles"),
    "source-classifier-w16-validation.json": ("training", "Source CNN width 16, seeds 19-21"),
    "source-cnn-lowrank-validation.json": ("compression", "Rank-32 low-rank compression of the source CNN"),
    "source-deployment-validation.json": ("evaluation", "Minimal (folded) source exports: deployment check"),
    "source-export-gpu-check.json": ("evaluation", "Minimal source exports re-scored on the GPU"),
    "source-generalization-audit.json": ("audit", "Source CNN generalization audit (overlap, train/val gap)"),
    "source-hybrid-validation.json": ("ensemble", "Source / rotation f/k experts routed behind the base model"),
    "source-inference-benchmark.json": ("benchmark", "End-to-end source inference timing (GPU, CPU, early exit)"),
    "source-inference-exports.json": ("evaluation", "Folded source exports: label parity per seed"),
    "source-inference-latency-supplement.json": ("benchmark", "Single-image latency of the source predictor"),
    "source-order-sensitivity.json": ("audit", "Source predictions vs batch order of the spectra"),
    "research_100ep_fair.jsonl": ("training", "Research models at the fixed 100-epoch budget, seeds 19-21 (incl. NeuroHIO B2)"),
    "research_100ep_fair_summary.json": ("evaluation", "Seed means and paired differences for research_100ep_fair.jsonl"),
    "b2-finetune-options.json": ("training", "NeuroHIO B2: 9 Reader fine-tune options x 3 seeds (cached Fixer output)"),
    "b2-measured-reader-validation.json": ("training", "NeuroHIO B2: adopted Reader fine-tune vs control, seeds 19-21"),
    "b2-finetune-shift-robustness.json": ("audit", "13-condition stress test: CNN vs B2 before and after the Reader fine-tune"),
}


def rel(path):
    """Project path -> link relative to experiments.html."""
    return PAGE_TO_ROOT + str(path).lstrip("./")


def acc(correct, n=N_VAL):
    return None if correct is None or not n else correct / n


class Builder:
    def __init__(self, root):
        self.root = Path(root)
        self.results = self.root / "results"
        self.entries = []
        self.logged = self._logged_ids()
        self.current = None  # results file being read

    def _logged_ids(self):
        path = self.results / "runs.jsonl"
        if not path.exists():
            return set()
        return {json.loads(line)["run_id"] for line in path.read_text().splitlines() if line.strip()}

    def load(self, name):
        path = self.results / name
        if not path.exists():
            return None
        self.current = name
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return json.loads(path.read_text())

    def artifacts(self, *paths):
        out = []
        for p in paths:
            if p and (self.root / p).exists():
                out.append({"label": Path(p).name if not str(p).endswith("/") else p, "path": str(p), "href": rel(p)})
        return out

    def add(self, **kw):
        kw.setdefault("source", self.current)
        kw.setdefault("level", "seed")
        kw.setdefault("split", "original")
        kw.setdefault("split_fp", {"original": ORIGINAL, "alternate": ALTERNATE}.get(kw["split"]))
        kw["logged_runs"] = sorted({r for r in kw.get("logged_runs") or [] if r})
        kw["artifacts"] = self.artifacts(*(kw.get("artifacts") or []))
        if kw.get("acc_all") is None and kw.get("correct") is not None:
            kw["acc_all"] = acc(kw["correct"], kw.get("n") or N_VAL)
        kw["id"] = f"{Path(kw['source']).stem}:{len([e for e in self.entries if e['source'] == kw['source']])}"
        self.entries.append({k: v for k, v in kw.items() if v is not None and v != []})


# ----------------------------------------------------------------------------------------------- extractors
# Each takes the Builder, reads one results file and adds rows. Field names:
#   kind, level, experiment, title, model, split, seed / seeds, epochs, n, correct, acc_all, acc_nonjunk,
#   delta_pp + ref (difference to a named reference, in points), p (McNemar), params_trainable, params_total,
#   train_seconds, timing (text), timing_s (seconds for the whole 4,500-image validation pass), note.

def source_w32(b):
    d = b.load("source-classifier-validation.json")
    if not d:
        return
    m, exp = d["model"], "Source CNN width 32 (original split)"
    members = d.get("members") if isinstance(d.get("members"), dict) else {}
    for s, row in d["per_seed"].items():
        t, src = d["training"].get(s, {}), row["source_cnn"]
        b.add(kind="training", experiment=exp, title=f"source CNN w32 · seed {s}", model="source_cnn (width 32)",
              seed=int(s), epochs=t.get("epochs_run"), n_train=t.get("n_train"), correct=src["correct"],
              acc_all=src["acc_all"], acc_nonjunk=src["acc_nonjunk"],
              delta_pp=100 * (src["acc_all"] - row["incumbent"]["acc_all"]), ref="same-seed spectrum CNN",
              p=src.get("mcnemar_p"), params_trainable=m["params_trainable_source_cnn"],
              params_total=m["params_total_source_cnn"], train_seconds=t.get("train_seconds"),
              final_train_acc=t.get("final_train_acc"), protocol=d["protocol"].replace("test part never read", "holdout excluded from training and model evaluation"),
              note="inference: phase retrieval of each spectrum -> source CNN (one ordinary view)",
              artifacts=[f"runs/source_cnn/seed-{s}.keras", f"runs/source_cnn/seed-{s}-history.json",
                         f"runs/source_cnn/validation-probs-{s}.npz",
                         "exports/source_cnn_w32_seed19.keras" if s == "19" else None, "runs/source_cnn/log.txt"])
        ens = row["ensemble_equal_weight"]
        b.add(kind="ensemble", experiment="Source CNN + spectrum CNN, equal-weight blend", seed=int(s),
              title=f"source w32 + spectrum CNN · seed {s}", model="2-model probability average",
              correct=ens["correct"], acc_all=ens["acc_all"], acc_nonjunk=ens["acc_nonjunk"],
              delta_pp=100 * (ens["acc_all"] - row["incumbent"]["acc_all"]), ref="same-seed spectrum CNN",
              p=ens.get("mcnemar_p"), params_trainable=m["params_trainable_ensemble"], logged_runs=[members.get(s)],
              note="downstream ensemble of the seed's source CNN and its logged spectrum CNN; no new training")
    sm = d["summary_over_seeds"]
    b.add(kind="training", level="aggregate", experiment=exp, title="source CNN w32 · mean of seeds 19-21",
          model="source_cnn (width 32)", seeds=[19, 20, 21], epochs=100, acc_all=sm["source_cnn"]["acc_all_mean"],
          acc_sd=sm["source_cnn"]["acc_all_sd"], acc_nonjunk=sm["source_cnn"]["acc_nonjunk_mean"],
          delta_pp=sm["source_cnn"]["paired_diff_mean_points"], ref="same-seed spectrum CNN",
          params_trainable=m["params_trainable_source_cnn"], params_total=m["params_total_source_cnn"])
    b.add(kind="ensemble", level="aggregate", experiment="Source CNN + spectrum CNN, equal-weight blend",
          title="source w32 + spectrum CNN · mean of seeds 19-21", model="2-model probability average",
          seeds=[19, 20, 21], acc_all=sm["ensemble_equal_weight"]["acc_all_mean"],
          acc_sd=sm["ensemble_equal_weight"]["acc_all_sd"], acc_nonjunk=sm["ensemble_equal_weight"]["acc_nonjunk_mean"],
          delta_pp=sm["ensemble_equal_weight"]["paired_diff_mean_points"], ref="same-seed spectrum CNN",
          params_trainable=m["params_trainable_ensemble"])
    ctx = d["context_three_seed_averages"]
    for key, title, params in (("source_3", "3 source CNNs (seeds 19-21) averaged", 3 * m["params_trainable_source_cnn"]),
                               ("incumbent_3_plus_source_3_equal", "3 spectrum + 3 source CNNs averaged",
                                3 * (m["params_trainable_source_cnn"] + m["params_trainable_incumbent"]))):
        r = ctx[key]
        b.add(kind="ensemble", level="aggregate", experiment="Three-seed source ensembles", title=title,
              model="probability average", seeds=[19, 20, 21], correct=r["correct"], acc_all=r["acc_all"],
              acc_nonjunk=r["acc_nonjunk"], delta_pp=100 * (r["acc_all"] - ctx["incumbent_3"]["acc_all"]),
              ref="3 spectrum CNNs averaged", p=r.get("mcnemar_p"), params_trainable=params)
    ip = d["inference_path"]
    b.add(kind="benchmark", experiment="Source CNN inference path", title="fresh phase retrieval, 4,500 images (GPU, cold)",
          model="source_cnn (width 32)", seed=19, acc_all=ip["path_acc_source"], timing_s=ip["gpu_full_path_seconds_4500_source"],
          timing=f"retrieval {ip['gpu_retrieval_seconds_4500']:.1f} s + classifier; classifier alone "
                 f"{ip['gpu_source_classifier_forward_only']['total_ms_median']:.1f} ms / 4,500",
          note=f"label disagreements vs cached sources: {ip['label_disagreements_source']}")


def source_w16(b):
    d = b.load("source-classifier-w16-validation.json")
    if not d:
        return
    e, exp = d["export"], "Source CNN width 16 (original split)"
    for s, r in d["per_seed"].items():
        b.add(kind="training", experiment=exp, title=f"source CNN w16 · seed {s}", model="source_cnn (width 16)",
              seed=int(s), epochs=r.get("epochs"), n_train=r.get("n_train"), correct=r["correct"], acc_all=r["acc_all"],
              acc_nonjunk=r["acc_nonjunk"], params_trainable=e["params_trainable"], params_total=e["params_total"],
              train_seconds=r.get("train_seconds"), final_train_acc=r.get("final_train_acc"), protocol=d["protocol"].replace("test part never read", "holdout excluded from training and model evaluation"),
              note="inference: phase retrieval -> source CNN (one ordinary view)",
              artifacts=[f"runs/source_cnn_w16/seed-{s}.keras", f"runs/source_cnn_w16/seed-{s}-history.json",
                         f"runs/source_cnn_w16/val-pred-{s}.npy", "exports/source_cnn_w16_seed19.keras" if s == "19" else None,
                         "runs/source_cnn_w16.log"])
    sm = d["summary_over_seeds"]
    b.add(kind="training", level="aggregate", experiment=exp, title="source CNN w16 · mean of seeds 19-21",
          model="source_cnn (width 16)", seeds=[19, 20, 21], epochs=100, acc_all=sm["acc_all_mean"], acc_sd=sm["acc_all_sd"],
          acc_nonjunk=sm["acc_nonjunk_mean"], params_trainable=e["params_trainable"], params_total=e["params_total"])
    c = d["context_three_seed_average"]
    b.add(kind="ensemble", level="aggregate", experiment="Three-seed source ensembles", title="3 source CNNs w16 averaged",
          model="probability average", seeds=[19, 20, 21], correct=c["correct"], acc_all=c["acc_all"],
          acc_nonjunk=c["acc_nonjunk"], params_trainable=3 * e["params_trainable"])


def alternate_split(b):
    d = b.load("alternate-split-validation.json")
    if not d:
        return
    exp, prot = "Alternate development split (seed 19)", d.get("protocol")
    note_split = "alternate split 734e79c58d00: validation drawn from the old training part; not independent data"
    for key, title, model, arts in (
            ("incumbent", "spectrum CNN w32 (incumbent recipe)", "cnn_base (width 32)",
             ["runs/alternate_split/incumbent/{run}/model.keras", "runs/alternate_split/incumbent/{run}/history.json",
              "runs/alternate_split/runs.jsonl", "runs/alternate_split/logs/train-incumbent.log"]),
            ("w32", "source CNN w32", "source_cnn (width 32)",
             ["runs/alternate_split/source_w32/model.keras", "runs/alternate_split/source_w32/history.json",
              "runs/alternate_split/logs/train-w32.log"]),
            ("w16", "source CNN w16", "source_cnn (width 16)",
             ["runs/alternate_split/source_w16/model.keras", "runs/alternate_split/source_w16/history.json",
              "runs/alternate_split/logs/train-w16.log"])):
        r = d["per_model"][key]
        if key != "incumbent":
            title += " · 3 views"
        run = r.get("run_id")
        comp = d["comparisons"].get(f"{'primary_' if key == 'w32' else ''}{key}_minus_incumbent_all") if key != "incumbent" else None
        b.add(kind="training", split="alternate", experiment=exp, title=f"{title} · seed 19 · alternate split",
              model=model, seed=19, epochs=r.get("epochs_run"), n_train=r.get("n_train"), correct=r["all"]["correct"],
              acc_all=r["all"]["acc"], acc_nonjunk=r["nonjunk"]["acc"], n_nonjunk=r["nonjunk"]["n"],
              delta_pp=comp and comp["diff_points"], ref=comp and "incumbent recipe, same split", p=comp and comp["mcnemar_exact_p"],
              ci95_pp=comp and comp["bootstrap95_points"], params_trainable=r["params_actual_unfolded"]["trainable"],
              params_total=r["params_actual_unfolded"]["total"], train_seconds=r.get("train_seconds"),
              final_train_acc=r.get("final_train_acc"), run_id=run, protocol=prot,
              note=(r.get("inference") or "") + " · " + note_split + (" · logged only in runs/alternate_split/runs.jsonl, not results/runs.jsonl" if run else ""),
              artifacts=[a.format(run=run) for a in arts] + ["results/alternate-split-validation.html"])


def source_cv(b):
    rows = b.load("source-augmentation-cv.jsonl")
    if not rows:
        return
    exp, by = "Augmentation cross-validation (3 folds, seed 19)", {}
    for r in sorted(rows, key=lambda r: (r["setting"], r["fold"])):
        by.setdefault(r["setting"], []).append(r)
        b.add(kind="training", split="cv-fold", split_fp=f"CV fold {r['fold']}", experiment=exp,
              title=f"spectrum CNN · augment {r['setting']} · fold {r['fold']}", model="cnn_base (CV fold model)",
              seed=r["seed"], epochs=100, fold=r["fold"], n=r["n_val"], n_train=r["n_train"], correct=r["correct"], acc_all=r["acc_all"],
              acc_nonjunk=r["acc_nonjunk"], train_seconds=r.get("seconds"),
              note="augment: " + (", ".join(f"{k} {v}" for k, v in (r.get("augment") or {}).items()) or "none")
                   + f" · fold validation {r['n_val']:,} images (not the 4,500-image validation set)")
    for setting, rs in by.items():
        a = [r["acc_all"] for r in rs]
        m = sum(a) / len(a)
        b.add(kind="training", level="aggregate", split="cv-fold", split_fp="mean of CV folds", experiment=exp,
              title=f"augment {setting} · mean of {len(rs)} folds", model="cnn_base (CV fold models)", seeds=[19], epochs=100,
              acc_all=m, acc_sd=(sum((x - m) ** 2 for x in a) / (len(a) - 1)) ** 0.5 if len(a) > 1 else None,
              acc_nonjunk=sum(r["acc_nonjunk"] for r in rs) / len(rs))


def forest_and_judges(b):
    d = b.load("forest-blends-validation.json")
    if d:
        f = d["forest"]
        b.add(kind="training", experiment="Random forest and blends", title="random forest on spectra (300 trees)",
              model="RandomForestClassifier", seed=d["forest_parameters"]["random_state"], correct=f["correct"], acc_nonjunk=acc(f["nonjunk_correct"], d["n_nonjunk"]),
              n_train=d["n_train"], note="classical model trained on the junk-cleaned training part")
        for member in ("cnn", "resnet50"):
            for w in ("0.5", "0.75"):
                r = d[f"{member}_weight_{w}"]
                b.add(kind="ensemble", experiment="Random forest and blends", title=f"{member} {w} + forest {1 - float(w):g}",
                      model="weighted probability blend", correct=r["correct"], acc_nonjunk=acc(r["nonjunk_correct"], d["n_nonjunk"]),
                      delta_pp=100 * (r["correct"] - d[member]["correct"]) / N_VAL, ref=f"{member} alone",
                      logged_runs=[d["members"][member]])
    for name, exp, base in (("forest-judge-validation.json", "Stacked judge: CNN + forest", "cnn"),
                            ("resnet-judge-validation.json", "Stacked judge: CNN + ResNet50", "cnn")):
        d = b.load(name)
        if not d:
            continue
        nj = d.get("nonjunk_images") or d.get("nonjunk")
        members = d.get("members") or {"cnn": d.get("cnn_checkpoint")}
        for key, r in d["metrics"].items():
            if key in ("cnn", "resnet50", "forest", "hybrid_cnn", "backup"):
                continue  # members and the logged ensemble: rows elsewhere already
            correct = r.get("correct")
            njc = r.get("nonjunk_correct") or r.get("clean_correct")
            b.add(kind="ensemble", experiment=exp, title=key.replace("_", " "), model="2-fold stacked logistic regression" if "judge" in key else key,
                  correct=correct, acc_nonjunk=acc(njc, nj) if njc is not None else None,
                  delta_pp=100 * (correct - d["metrics"][base]["correct"]) / N_VAL if correct is not None and key != base else None,
                  ref=f"{base} alone" if key != base else None, logged_runs=list(members.values()),
                  note=d.get("judge") or d.get("head"))
    d = b.load("frozen-feature-fusion-validation.json")
    if d:
        b.add(kind="training", experiment="Frozen-feature fusion", title="fusion head on frozen CNN + ResNet50 features",
              model="Dense(64) head", seed=d["seed"], epochs=d["epochs"], correct=d["correct"],
              acc_nonjunk=acc(d["nonjunk_correct"], d["nonjunk_images"]), params_trainable=d["head_parameters"],
              params_total=d["total_parameters"], delta_pp=100 * (d["correct"] - d["backup_correct"]) / N_VAL,
              ref="backup ensemble", logged_runs=list(d["members"].values()), note=d["features"])


def ensembles_misc(b):
    rot = (b.load("hybrid_cnn.json") or {}).get("member_run_ids") or {}
    d = b.load("rotation-ensemble-validation.json")
    if d:
        for key, r in d.items():
            if key == "three_seeds" or not isinstance(r, dict) or "correct" not in r or re.fullmatch(r"seed_\d+", key):
                continue  # a plain seed is a logged run of the main table
            seeds = [19, 20, 21] if key.startswith("three") else None
            b.add(kind="ensemble", level="aggregate" if seeds else "seed", experiment="Rotation ensemble with test-time views",
                  title=key.replace("_", " "), model="rotation-augmented CNN(s)" + (" + ±views" if "views" in key else ""),
                  seed=None if seeds else int(key.split("_")[1]), seeds=seeds, correct=r["correct"],
                  acc_nonjunk=acc(r["nonjunk_correct"], d["counts"]["nonjunk"]),
                  delta_pp=100 * (r["fixed_vs_seed21"] - r["lost_vs_seed21"]) / N_VAL, ref="seed 21 single model",
                  logged_runs=list(rot.values()) if seeds else [rot.get(key.split("_")[1])],
                  note="test-time ±views of logged rotation runs" if "views" in key else "probability average of logged runs")
    d = b.load("compact-source-pair-validation.json")
    if d:
        b.add(kind="ensemble", level="aggregate", experiment="Compact source pair", title="source w16 seeds 19 + 20 as one model",
              model="2 x source_cnn (width 16)", seeds=d["seeds"], epochs=d["epochs_per_member"], correct=d["correct"],
              acc_all=d["acc_all"], acc_nonjunk=d["acc_nonjunk"], params_trainable=d["params_trainable"],
              params_total=d["params_total"], delta_pp=d.get("delta_points"), ref=d.get("reference"), p=d.get("mcnemar_p"),
              ci95_pp=d.get("paired_bootstrap_ci95_points"), note=d["preprocessing"], artifacts=["exports/source_w16_seed19_20.keras"])
    d = b.load("source-hybrid-validation.json")
    if d:
        nj = d["nonjunk"]
        for key, r in d["variants"].items():
            if key == "base":
                continue  # the logged source-augmented ensemble (main table)
            b.add(kind="ensemble", experiment="f/k experts routed behind the source-augmented base", title=key,
                  model="base + experts" if key != "base" else "3-seed source-augmented ensemble", seeds=[19, 20, 21],
                  level="aggregate", correct=r["correct"], acc_all=r["acc_all"], acc_nonjunk=r["acc_nonjunk"],
                  delta_pp=None if key == "base" else 100 * (r["fixed_vs_base"] - r["lost_vs_base"]) / N_VAL,
                  ref=None if key == "base" else "base", logged_runs=list(d["members"].values()),
                  note=f"{r['routed']} images routed" if r.get("routed") else None)
        pk = d["package"]
        for key in ("base", "candidate"):
            p = pk[key]
            b.add(kind="benchmark", level="aggregate", seeds=[19,20,21], experiment="f/k experts routed behind the source-augmented base", title=f"package {key}: speed",
                  model=d["candidate"] if key == "candidate" else "base ensemble", params_total=p["parameters"],
                  params_trainable=p["trainable"], timing_s=p["timing_gpu"]["total_ms_median"] / 1000,
                  timing=f"GPU {p['timing_gpu']['total_ms_median']:.0f} ms, CPU {p['timing_cpu']['total_ms_median']:.0f} ms / 4,500")


def multiview(b):
    d = b.load("multiview-sources-validation.json")
    if not d:
        return
    for fam, seeds in d["per_family"].items():
        for s, r in seeds.items():
            if not s.isdigit():
                continue
            for view in ("three_view",):  # the one-ordinary-view score is the training row's own number
                v = r[view]
                b.add(kind="evaluation", experiment="Source CNN: 1 vs 3 phase-retrieval views",
                      title=f"source {fam} · seed {s} · 3 views",
                      model=f"source_cnn (width {fam[1:]})", seed=int(s), correct=v["correct"], acc_all=v["acc_all"],
                      acc_nonjunk=v["acc_clean"], delta_pp=100 * (v["fixed"] - v["lost"]) / N_VAL, ref="same-seed spectrum CNN",
                      ci95_pp=(next((x["bootstrap_vs_submitted"]["ci95_points"] for k,x in d["vs_submitted"].items() if f"{fam}_seed19_three_view" in k), None) if s=="19" else None),
                      p=v.get("mcnemar_p"), params_trainable=r["params_trainable"], params_total=r["params_total"],
                      note="inference variant of the trained source CNN above; no new training",
                      artifacts=[f"runs/multiview/val-pred-{fam}-{s}.npy"])
    for key, r in d["vs_submitted"].items():
        if "pair" not in key:
            continue
        bs = r["bootstrap_vs_submitted"]
        b.add(kind="ensemble", level="aggregate", seeds=[19,20], experiment="Source CNN: 1 vs 3 phase-retrieval views",
              title=key.replace("_", " "), model="source CNN, 3 views", correct=r["correct"], acc_all=r["acc_all"],
              acc_nonjunk=r["acc_clean"], delta_pp=bs["delta_points"], ci95_pp=bs["ci95_points"], p=bs["mcnemar_p"],
              ref="submitted spectrum CNN", params_trainable=r["params_trainable"], params_total=r["params_total"])


def paired_size(b):
    d = b.load("accuracy-size-paired.json")
    if not d:
        return
    logged_models = {"cnn_dual_ac", "cnn_bottleneck"}
    for key, r in d["comparisons"].items():
        if key in logged_models:
            continue  # its three runs are rows of the main table already
        mean_correct = sum(r["correct"]) / len(r["correct"])
        b.add(kind="evaluation", level="aggregate", experiment="Accuracy vs size, paired over seeds 19-21", title=key,
              model=key, seeds=d["seeds"], acc_all=mean_correct / d["n"], acc_nonjunk=sum(r["nonjunk_correct"]) / len(r["nonjunk_correct"]) / d["n_nonjunk"],
              delta_pp=r["difference_pp"], ci95_pp=r["paired_fixed_seed_ci95_pp"], ref="same-seed spectrum CNNs",
              note="mean over the three seeds; " + d["method"][:160])


def calibration_compression(b):
    d = b.load("bn-recalibration-validation.json")
    if d:
        def row(r, split, s):
            o, e = r["original"], r["edited"]
            b.add(kind="calibration", split=split, experiment="BatchNorm statistics recalibration",
                  title=f"BN recalibration · seed {s}" + (" · alternate split" if split == "alternate" else ""),
                  model="cnn_base w32 (BN stats re-estimated)", seed=s, correct=e["correct"], acc_all=e["acc_all"],
                  acc_nonjunk=e["acc_nonjunk"], delta_pp=100 * (e["acc_all"] - o["acc_all"]), ref="same model before",
                  p=r["paired_all"]["mcnemar_exact_p"], params_total=r["params_total_edited"], logged_runs=[r.get("run_id")] if split == "original" else [],
                  timing=f"recalibration {r['recalibration_seconds_cpu']:.0f} s CPU",
                  note=f"no training; {r['paired_all']['changed_predictions']} predictions changed",
                  artifacts=[r.get("edited_file"), "results/bn-recalibration-validation.html"])
        for s, r in d["seeds"].items():
            row(r, "original", int(s))
        row(d["alternate_split_seed19"], "alternate", 19)
        sm = d["summary_original_split"]
        b.add(kind="calibration", level="aggregate", experiment="BatchNorm statistics recalibration",
              title="BN recalibration · mean of seeds 19-21", model="cnn_base w32", seeds=[19, 20, 21],
              acc_all=sm["mean_correct_edited"] / N_VAL, delta_pp=100 * (sm["mean_correct_edited"] - sm["mean_correct_original"]) / N_VAL,
              ref="same models before", note=f"{sm['total_fixes']} fixes, {sm['total_losses']} losses over 3 seeds")
    d = b.load("source-cnn-lowrank-validation.json")
    if d:
        for s, r in d["per_seed"].items():
            lr = r["source_lowrank"]
            b.add(kind="compression", experiment="Low-rank (rank 32) source CNN", title=f"low-rank source w32 · seed {s}",
                  model="source_cnn w32, blocks 3-4 rank 32", seed=int(s), correct=lr["correct"], acc_all=lr["acc_all"],
                  acc_nonjunk=lr["acc_nonjunk"], delta_pp=r["lowrank_vs_uncompressed"]["diff_points"], ref="uncompressed source CNN",
                  p=r["lowrank_vs_uncompressed"]["mcnemar_p"], params_trainable=r["params_compressed"]["trainable"],
                  params_total=r["params_compressed"]["total_stored"], note="post-training compression, no fine-tuning",
                  artifacts=[f"runs/source_cnn_lowrank/seed-{s}.keras",
                             d.get("export_seed19") if s == "19" else None])
        sm = d["summary_over_seeds"]
        b.add(kind="compression", level="aggregate", experiment="Low-rank (rank 32) source CNN", title="low-rank source w32 · mean of seeds 19-21",
              model="source_cnn w32, rank 32", seeds=[19, 20, 21], acc_all=sm["source_lowrank"]["acc_all_mean"],
              acc_sd=sm["source_lowrank"]["acc_all_sd"], acc_nonjunk=sm["source_lowrank"]["acc_nonjunk_mean"],
              delta_pp=sm["lowrank_vs_uncompressed"]["diff_points_mean"], ref="uncompressed source CNN",
              params_trainable=d["per_seed"]["19"]["params_compressed"]["trainable"],
              params_total=d["per_seed"]["19"]["params_compressed"]["total_stored"])


def logged_run_checks(b):
    """Files about runs that ARE in runs.jsonl: only their extra artifacts (exports) get rows."""
    d = b.load("acb-reparam-validation.json")
    if d:
        e = d["export"]
        g = e["reload_check_cell2_batch128"]["gpu"]
        t = d["timing_gpu"]["timing"]["cell2_predict_fn_4500"]["candidate_folded"]["median_ms"]
        b.add(kind="evaluation", experiment="ACB reparameterisation: folded export", title="ACB w32 folded export · seed 19",
              model="cnn_acb folded to plain 3x3 convs", seed=19, correct=g["val_correct_reloaded"], params_total=e["params_deployed"],
              params_trainable=e["params_deployed"], timing_s=t / 1000, timing=f"GPU {t:.1f} ms / 4,500 (folded)",
              logged_runs=[e["run_id"]] + [r.get("run_id") for r in (d.get("per_seed") or {}).values() if isinstance(r, dict)],
              note="the three training runs are rows of the main table; this row is the folded deployment file",
              artifacts=[e["file"], "results/acb-reparam-validation.html"])
    d = b.load("compact-bottleneck.json")
    if d:
        e = d["export"]
        g = e["check"]["gpu"]
        b.add(kind="evaluation", experiment="Bottleneck CNN: compact export", title="compact export · seed 19",
              model="cnn_bottleneck w32 reduce 32", seed=19, correct=g["val_correct_reloaded"], params_total=g["params_total"],
              params_trainable=g["params_trainable"], logged_runs=[e["run_id"]] + [r.get("run_id") for r in d["per_seed"].values()],
              note="the three training runs are rows of the main table; this row is the reloaded export",
              artifacts=["exports/" + e["file"]])


def cascades(b):
    d = b.load("source-cascade-validation.json")
    if d:
        for r in d["rows"]:
            b.add(kind="ensemble", experiment="Source cascade (margin 0.25)", title=f"source cascade · seed {r['seed']}",
                  model="spectrum CNN -> source CNN when unsure", seed=r["seed"], correct=r["correct"],
                  acc_nonjunk=acc(r["clean_correct"], d["n_clean"]), delta_pp=100 * (r["correct"] - r["incumbent_correct"]) / N_VAL,
                  ref="same-seed spectrum CNN", logged_runs=[r["incumbent_run"]], timing_s=r["seconds"],
                  timing=f"{r['seconds']:.1f} s end to end", note=f"{r['routed']} images routed", artifacts=["runs/source-cascade.log"])
    d = b.load("budget-cascade-validation.json")
    if d:
        for split, r in d["splits"].items():
            b.add(kind="ensemble", split=split, experiment="Budget cascade (margin 0.5, 800 HIO)", title=f"budget cascade · {split} split",
                  model="spectrum CNN -> source w32 when unsure", seed=d["train_seed"], correct=r["correct"], acc_all=r["accuracy"],
                  delta_pp=100 * r["net_correct"] / r["n"], ref="spectrum CNN alone", p=r["exact_p"], params_total=r["params_total"],
                  timing_s=min(r["seconds"]), timing=f"{min(r['seconds']):.1f} s warm end to end",
                  note=f"{r['routed']} images routed", artifacts=[r["source"], r["spectrum"], "runs/budget_cascade/log.txt"])
    d = b.load("short-hio-cascade.json")
    if d:
        for split, r in d["splits"].items():
            for hio in ("800", "200"):
                b.add(kind="ensemble", split=split, experiment="Budget cascade: 800 vs 200 HIO iterations",
                      title=f"cascade · {hio} HIO · {split} split", model=f"spectrum CNN -> source w32 ({hio} HIO)",
                      seed=d["train_seed"], correct=r["correct"][hio], acc_all=r["accuracy"][hio], params_total=r["params_total"],
                      delta_pp=100 * (r["wins"] - r["losses"]) / r["n"] if hio == "200" else None,
                      ref="800 HIO" if hio == "200" else None, p=r["mcnemar_exact_p"] if hio == "200" else None,
                      timing_s=r["warm_median_seconds"][hio], timing=f"GPU {r['warm_median_seconds'][hio]:.2f} s warm; 800-to-200 speedup {r['warm_speedup']:.2f}×",
                      note=f"{r['routed']} routed" + (f"; {r['changed_labels']} labels changed vs 800" if hio == "200" else ""),
                      artifacts=["results/short-hio-inference.html", "runs/short-hio-cascade.log"])


def source_exports(b):
    d = b.load("short-hio-source.json")
    if d:
        for split in ("original", "alternate"):
            r = d[split]
            v = r["vs_saved"]
            secs = (r.get("timed") or r.get("call") or {}).get("seconds")
            b.add(kind="evaluation", split=split, experiment="Source predictor with 200 HIO iterations",
                  title=f"source w32 · 200 HIO · {split} split", model="source_cnn w32 (early exit, packed third view, 200 HIO)", seed=19,
                  correct=v["new_correct"], acc_all=v["new_acc"], delta_pp=100 * (v["new_correct"] - v["ref_correct"]) / v["n"],
                  ref="800 HIO three views", p=v.get("mcnemar_p"), params_total=r["params"]["params_total"], timing_s=secs,
                  params_trainable=r["params"]["params_trainable"],
                  timing=(f"GPU {secs:.1f} s warm; 800-step reference {d['prior_800_hio_full_s']:.1f} s in an earlier session" if split == "original" else f"GPU {secs:.1f} s first call, including any compilation"),
                  note=f"{r['pending']} images needed a third view; {v['changed']} label changes vs 800 steps",
                  artifacts=[r["model"], f"runs/short_hio/labels-{split}-w32-19-hio200.npy", "results/short-hio-inference.html"])
    d = b.load("source-deployment-validation.json")
    if d:
        for fam, r in d["families"].items():
            v = r["vs_same_seed_incumbent"]
            b.add(kind="evaluation", level="aggregate", experiment="Minimal source exports", title=f"source w{fam} min export · mean of seeds 19-21",
                  model=f"source_cnn w{fam} (folded, 3 views)", seeds=[19, 20, 21], acc_all=sum(v["correct"]) / 3 / d["n"],
                  acc_nonjunk=sum(v["nonjunk_correct"]) / 3 / d["n_clean"], delta_pp=v["difference_pp"], ci95_pp=v["paired_fixed_seed_ci95_pp"],
                  ref="same-seed spectrum CNNs", params_total=r["params_total"], params_trainable=r["params_trainable"])
        fp = d["fixed_pair"]
        b.add(kind="ensemble", level="aggregate", experiment="Minimal source exports", title="source w16 pair min export (seeds 19 + 20)",
              model="2 x source_cnn w16 (folded, 3 views)", seeds=[19, 20], correct=fp["correct"], acc_nonjunk=acc(fp["clean_correct"], d["n_clean"]),
              params_total=fp["params_total"], params_trainable=fp["params_trainable"], artifacts=["exports/source_w16_pair_min.keras"])
    d = b.load("source-export-gpu-check.json")
    if d:
        for f, r in d["exports"].items():
            for view in ("ordinary", "three_view"):
                v = r[view]
                b.add(kind="ensemble" if "pair" in f else "evaluation", level="aggregate" if "pair" in f else "seed",
                      seeds=[19,20] if "pair" in f else None, seed=None if "pair" in f else 19, params_trainable=r["params_total"], experiment="Minimal source exports: GPU re-score", title=f"{f} · {view.replace('_', ' ')}",
                      model=f, correct=v["correct"], acc_nonjunk=acc(v["clean_correct"], 4031), params_total=r["params_total"],
                      delta_pp=100 * (v["fixed_vs_baseline"] - v["lost_vs_baseline"]) / d["n"], ref="submitted spectrum CNN",
                      note=f"labels changed vs reference: {v['reference_labels_changed']}", artifacts=[f"exports/{f}"])
    d = b.load("source-inference-exports.json")
    if d:
        for fam, seeds in d["per_seed"].items():
            for s, r in seeds.items():
                if not isinstance(r, dict) or "three_views_averaged" not in r:
                    continue
                v = r["three_views_averaged"]
                b.add(kind="evaluation", experiment="Folded source exports: parity", title=f"source {fam} min · seed {s} · 3 views",
                      model=f"source_cnn {fam} (folded)", seed=int(s), correct=v["correct_min"], acc_all=v["acc_min"],
                      params_total=r["params_min"]["total"], params_trainable=r["params_min"]["trainable"],
                      note=f"label disagreements vs unfolded: {v['label_disagreements']}", artifacts=[r.get("file")])


def benchmarks(b):
    d = b.load("source-inference-benchmark.json")
    if d:
        for fam in ("w16", "w32"):
            g, e = d["gpu"].get(fam, {}), d["early"].get(fam, {})
            b.add(kind="benchmark", experiment="Source inference timing", title=f"source {fam} · 3 views · GPU warm",
                  model=d["models"][fam], seed=19, correct=(g.get("correct") or [None])[0], timing_s=g.get("warm_full_median_s"),
                  timing=f"{g.get('warm_full_median_s', 0):.0f} s / 4,500; 1 image {g.get('small_n1_median_s', 0):.2f} s",
                  artifacts=[d["models"][fam], "results/source-inference-benchmark.html", "runs/source_inference_benchmark/summary.log"])
            if e:
                b.add(kind="benchmark", experiment="Source inference timing", title=f"source {fam} · early exit · GPU warm",
                      model=d["models"][fam], seed=19, correct=(e.get("correct") or [None])[0], timing_s=e.get("warm_full_median_s"),
                      timing=f"{e['warm_full_median_s']:.0f} s / 4,500 (x{e['speedup_vs_baseline_warm_median']:.2f} vs 3 views)")
            c = d["cpu"].get(fam)
            if c:
                b.add(kind="benchmark", experiment="Source inference timing", title=f"source {fam} · CPU (16 threads)",
                      model=d["models"][fam], seed=19,
                      timing=f"ESTIMATE {c['primary_estimate_4500_s'] / 3600:.1f} h / 4,500 from n={c['primary_estimate_from_n']}",
                      note="estimated, not measured end to end")
    d = b.load("fused-inference-speed.json")
    if d:
        t = d["timing"]
        b.add(kind="benchmark", experiment="Folded (fused) submitted model", title="submitted CNN, BatchNorm folded",
              model="cnn_base w32 fused", seed=19, correct=d["parity"]["val_correct_fused"], params_total=d["params_fused"],
              params_trainable=d["params_fused"], timing_s=t["cell2_loop_4500"]["fused"]["median_ms"] / 1000,
              timing=f"CPU 4,500 (batch 128): {t['cell2_loop_4500']['fused']['median_ms']:.0f} vs {t['cell2_loop_4500']['original']['median_ms']:.0f} ms; batch 1024: {t['batch_1024']['fused']['median_ms']:.0f} vs {t['batch_1024']['original']['median_ms']:.0f} ms (x{t['batch_1024']['speedup_median']:.2f})",
              note=f"prediction disagreements vs original: {d['parity']['n_prediction_disagreements']}",
              artifacts=[d["fused_file"], d["source_file"]])
    d = b.load("packed-third-view.json")
    if d:
        f = d["full_compact_pass"]
        b.add(kind="benchmark", experiment="Packed third view (early exit)", title="source w32 · packed third view · full pass",
              model=d["model"], seed=19, correct=f["correct"], params_total=d["params"]["params_total"], params_trainable=d["params"]["params_trainable"], timing_s=f["seconds"],
              timing=f"{f['seconds']:.0f} s / 4,500; isolated padded/packed x{d['isolated_padded_over_compact']:.2f}",
              note=f"label disagreements vs saved: {f['label_disagree_vs_saved_4500']}", artifacts=["results/packed-third-view.html"])
    d = b.load("parallel-scale-reconstruction.json")
    if d:
        fv = d["full_validation"]
        b.add(kind="benchmark", experiment="Parallel log-range phase retrieval", title="source w32 · parallel scales",
              model=d["weights"], seed=19, correct=fv["correct"],
              params_total=157289, params_trainable=157289,
              timing=f"GPU, one image (early exit, median of 12): {d['baseline_median_s']:.2f} -> {d['parallel_median_s']:.2f} s (x{d['baseline_median_s'] / d['parallel_median_s']:.1f})",
              note=f"label differences vs original GPU path: {fv['label_differences_vs_original_gpu']}")
    d = b.load("ensemble-package-validation.json")
    if d:
        for dev in ("gpu", "cpu"):
            for key in ("single", "ensemble"):
                r = d[dev][key]
                t = r["timing"]
                b.add(kind="benchmark", experiment="Rotation ensemble packaged as one file",
                      title=f"{'3-seed ensemble' if key == 'ensemble' else 'single model'} · {dev.upper()}",
                      model="rotation CNN" + (" x3" if key == "ensemble" else ""), correct=r["correct"], params_total=r["parameters"],
                      seeds=[19, 20, 21] if key == "ensemble" else None, level="aggregate" if key == "ensemble" else "seed",
                      seed=21 if key == "single" else None, timing_s=t["total_ms_median"] / 1000,
                      timing=f"{t['total_ms_median']:.0f} ms / 4,500; 1 image {t['latency_ms_median']:.2f} ms",
                      logged_runs=list(d["run_ids"].values()) if key == "ensemble" else [d["run_ids"]["21"]])
    d = b.load("source-inference-latency-supplement.json")
    if d:
        for w, val in d["first_fixed_view"]["widths"].items():
            b.add(kind="benchmark", experiment="Single fixed reconstruction", model=f"source_cnn w{w}",
                  title=f"source w{w} · fixed view 0 · GPU", seed=19, correct=val["correct"],
                  timing_s=val["reconstruction_plus_classification_s"], timing="GPU reconstruction and classification of 4,500 spectra")
        for dev, kinds in d["single_image"].items():
            for policy, r in kinds.items():
                for w, sec in (r.get("median_seconds") or {}).items():
                    b.add(kind="benchmark", experiment="Single-image latency", title=f"source w{w} · 1 image · {dev.upper()} · {policy.replace('_', ' ')}",
                          model=f"source_cnn w{w} ({policy})", seed=19, timing=f"{dev.upper()} {sec:.2f} s per image (median of {len(r['seconds'][w])})")


def audits(b):
    d = b.load("source-generalization-audit.json")
    if d:
        for fam, rows in d["families"].items():
            for r in rows:
                b.add(kind="audit", experiment="Source CNN generalization audit", title=f"source w{fam} · seed {r['seed']} · train/val gap",
                      model=f"source_cnn w{fam}", seed=r["seed"], epochs=r.get("epochs"),
                      acc_nonjunk=acc(r["val_clean_correct"], 4031), note=f"clean train-val gap {r['clean_gap_pp']:.2f} pp; "
                      f"val peak minus final {r['validation_accuracy_peak_minus_final_pp']:.2f} pp",
                      artifacts=["results/source-generalization-audit.html"])
    d = b.load("source-order-sensitivity.json")
    if d:
        for m, r in d["models"].items():
            b.add(kind="audit", experiment="Batch-order sensitivity of phase retrieval", title=f"{m} · spectra permuted",
                  model=m, seed=19, correct=r["permuted_correct"], delta_pp=100 * (r["permuted_correct"] - r["original_correct"]) / r["n"],
                  ref="original order", note=f"{r['label_changes']} labels changed")
    d = b.load("shift-robustness-validation.json")
    if d:
        for c in d["conditions"]:
            for aug, r in c["accuracy"].items():
                b.add(kind="audit", level="aggregate", experiment="Shift robustness (non-junk accuracy)",
                      title=f"{c['name']} · trained with {aug} augmentation", model=f"cnn_base w32 ({aug})", seeds=[19, 20, 21],
                      n=d["n_images"], acc_nonjunk=r["mean"], logged_runs=list(d["regimes"][aug].values()),
                      note=f"condition family {c['family']}, rms change {c['rms_change']:.3f}")
    d = b.load("phase-retrieval-controls.json")
    if d:
        for name, r in d["sets"].items():
            b.add(kind="audit", level="aggregate", experiment="Phase-retrieval controls", title=f"round-trip error · {name}",
                  model="phase retrieval", n=d["n"], note=f"median error {r['median']:.4f}, within tolerance {100 * r['within_tolerance']:.1f}%")


def holdout(b):
    d = b.load("final-model-holdout-result.json")
    if not d:
        return
    p, s = d["primary"], d["secondary"]
    b.add(kind="holdout", split="test", split_fp="hold-out test", experiment="Final model on the hold-out test part",
          title="final model · hold-out test (scored once)", model="cnn_base w32, source augmentation", seed=19,
          n=p["n"], correct=p["correct"], acc_all=p["acc_all"], acc_nonjunk=s["nonjunk"]["acc_nonjunk"], ci95=p["ci95_wilson"],
          logged_runs=[d["model"].get("run_id")], note="pre-registered (results/final-model-holdout-plan.json); not a validation "
          "number and never used to choose a model", artifacts=[d["model"]["file"], "results/final-model-holdout-plan.json"])


def neurohio_b2(b):
    """NeuroHIO B2 (preset v3_153k_pro): learned guess -> fixed HIO phase retrieval -> two-branch reader.
    Copied from the research worktree's results/; models in runs/research/fair100_b2_nhio_153k_100ep_s<seed>/ there."""
    rows = [r for r in (b.load("research_100ep_fair.jsonl") or []) if r.get("tag") == "b2_nhio_153k_100ep"]
    if not rows:
        return
    summary = b.load("research_100ep_fair_summary.json") or {}
    b.current = "research_100ep_fair.jsonl"
    base = summary.get("baseline_100ep_protocol", {})
    base_acc = dict(zip(base.get("seeds", []), base.get("all_seeds", [])))
    exp = "NeuroHIO B2 (rebuild the digit, then read it)"
    note = ("Guesser CNN (51,582) -> fixed HIO phase retrieval, 1,290 iterations, 0 weights -> picture + spectrum reader "
            "(107,727); reader trained with two privileged teachers (55% label + 45% teacher). Labels shift slightly between "
            "runs (HIO amplifies rounding). Validation only; never scored on the hold-out. Superseded on 2026-11-30 by "
            "the Reader fine-tune (the exported second proposal model, rows below).")
    for r in sorted(rows, key=lambda r: r["seed"]):
        ref = base_acc.get(r["seed"])
        b.add(kind="training", experiment=exp, title=f"NeuroHIO B2, before the Reader fine-tune · seed {r['seed']}", model="neurohio_b2 (v3_153k_pro)",
              seed=r["seed"], epochs=r["epochs"], correct=r["correct_all"], acc_all=r["acc_all"], acc_nonjunk=r["acc_nonjunk"],
              delta_pp=100 * (r["acc_all"] - ref) if ref is not None else None, ref="same-seed submitted spectrum CNN",
              params_trainable=r["params_trainable"], train_seconds=r["train_seconds"],
              run_id=f"fair100_b2_nhio_153k_100ep_s{r['seed']}", note=note)
    agg = summary.get("runs", {}).get("b2_nhio_153k_100ep")
    if agg:
        b.current = "research_100ep_fair_summary.json"
        d = agg["delta_all_vs_base100"]
        b.add(kind="training", level="aggregate", experiment=exp, title="NeuroHIO B2, before the Reader fine-tune · mean of seeds 19-21",
              model="neurohio_b2 (v3_153k_pro)", seeds=agg["seeds"], epochs=agg["epochs"], acc_all=agg["all_mean"],
              acc_nonjunk=agg["nj_mean"], delta_pp=d["mean_pp"], ref="submitted spectrum CNN, mean of the same seeds",
              params_trainable=agg["params"],
              note=f"95% interval of the difference: {d['lo_pp']:+.2f} to {d['hi_pp']:+.2f} points. " + note)


B2_OPTIONS = {  # arm key -> label, same names as personal/pages/b2-finetune-decision
    "baseline": "original B2 (no fine-tune)", "control": "control: 12 more epochs on the original inputs",
    "output": "final softmax only", "gates_output": "softmax + two error gates", "branch": "new 177-weight reliability gate",
    "measured_error_only": "full Reader, measured error only", "measured_image_only": "full Reader, reconstruction only",
    "measured": "full Reader, reconstruction + measured error (adopted)", "half": "halfway weight average",
}


def paired_t(vals, ref, t_crit=4.303):
    """Seed-paired difference in points with a t interval (2 degrees of freedom), as in summarize_100ep_fair."""
    d = [100.0 * (a - r) for a, r in zip(vals, ref)]
    m = sum(d) / len(d)
    half = t_crit * (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5
    return m, m - half, m + half


def b2_finetune(b):
    """Adopted 2026-11-30: freeze the Guesser and HIO, retrain the whole Reader 12 epochs on real HIO reconstructions
    plus the measured fit error. Exported models: exports/second_proposal_model/ (scores from its metadata JSON)."""
    meta_path = b.root / "exports/second_proposal_model/second_proposal_model.json"
    summary = b.load("research_100ep_fair_summary.json") or {}
    base = summary.get("baseline_100ep_protocol", {})
    cnn_all = dict(zip(base.get("seeds", []), base.get("all_seeds", [])))
    cnn_nj = dict(zip(base.get("seeds", []), base.get("nj_seeds", [])))
    # non-junk scores of the exported files, measured by personal/pages/neurohio-b2-explained/extract_seeds.py
    nj_path = b.root / "personal/pages/neurohio-b2-explained/src_data/finetune_seeds.json"
    nj = {r["seed"]: r for r in json.loads(nj_path.read_text())} if nj_path.exists() else {}
    exp = "NeuroHIO B2 (rebuild the digit, then read it)"
    note = ("Second proposal model as exported: the B2 seed below with its Reader (107,727 weights) fine-tuned 12 epochs on "
            "real HIO reconstructions + the measured fit error; Guesser and HIO frozen. Batch 1,024 on the GPU. "
            "Validation only; never scored on the hold-out.")
    if meta_path.exists():
        b.current = "b2-measured-reader-validation.json"
        rows = sorted(json.loads(meta_path.read_text())["models"], key=lambda r: r["seed"])
        for r in rows:
            s, ref = r["seed"], cnn_all.get(r["seed"])
            b.add(kind="training", experiment=exp, title=f"NeuroHIO B2, Reader fine-tuned · seed {s} (exported)",
                  model="neurohio_b2 (v3_153k_pro) + Reader fine-tune", seed=s, epochs=12, correct=r["check_gpu"]["correct"],
                  acc_nonjunk=(nj.get(s) or {}).get("acc_nonjunk"),
                  delta_pp=100 * (r["check_gpu"]["correct"] / N_VAL - ref) if ref is not None else None,
                  ref="same-seed submitted spectrum CNN", params_trainable=r["params_trainable"],
                  note=note + f" CPU: {r['check_cpu']['correct']} correct, {r['check_cpu']['labels_differing_from_gpu']} labels differ.",
                  artifacts=[f"exports/second_proposal_model/{r['file']}", "personal/pages/b2-finetune-decision/b2_finetune_decision.html"])
        seeds = [r["seed"] for r in rows]
        vals = [r["check_gpu"]["correct"] / N_VAL for r in rows]
        if all(s in cnn_all for s in seeds):
            m, lo, hi = paired_t(vals, [cnn_all[s] for s in seeds])
            njv = [nj[s]["acc_nonjunk"] for s in seeds] if all(s in nj for s in seeds) else None
            b.add(kind="training", level="aggregate", experiment=exp, title="NeuroHIO B2, Reader fine-tuned · mean of seeds 19-21",
                  model="neurohio_b2 (v3_153k_pro) + Reader fine-tune", seeds=seeds, epochs=12, acc_all=sum(vals) / len(vals),
                  acc_nonjunk=sum(njv) / len(njv) if njv else None, delta_pp=m, ref="submitted spectrum CNN, mean of the same seeds",
                  params_trainable=rows[0]["params_trainable"],
                  note=f"95% interval of the difference: {lo:+.2f} to {hi:+.2f} points (seed-paired t). " + note,
                  artifacts=["exports/second_proposal_model/README.md"])

    d = b.load("b2-finetune-options.json")
    if d:
        n_stress = d["stress_n"]
        for k, a in d["arms"].items():
            lo, hi = a["val"]["interval_pp"]
            b.add(kind="training", level="aggregate", experiment="B2 Reader fine-tune options (9 options x 3 seeds)",
                  title=f"{B2_OPTIONS.get(k, k)} · mean of seeds 19-21", model=f"neurohio_b2 fine-tune: {k}",
                  seeds=d["seeds"], epochs=0 if k in ("baseline", "half") else 12, acc_all=a["val"]["accuracy_pct"] / 100,
                  acc_nonjunk=a["nonjunk_accuracy_pct"] / 100, delta_pp=a["val"]["delta_pp"], ref="original B2, same cached Fixer output",
                  note=(f"Interval {lo:+.2f} to {hi:+.2f} points (paired image bootstrap). Stress ({n_stress} images): "
                        f"noise σ 0.05 {a['noise05']['accuracy_pct']:.2f}% ({a['noise05']['delta_pp']:+.2f}), "
                        f"geometry x2 {a['geometry']['accuracy_pct']:.2f}% ({a['geometry']['delta_pp']:+.2f}); "
                        f"f/k errors {'/'.join(map(str, a['nonjunk_fk_errors']))}. Scored on the Reader with cached 1,024-batch "
                        "Fixer output, so the end-to-end exported scores differ by a few images."),
                  artifacts=["personal/pages/b2-finetune-decision/b2_finetune_decision.html"])

    d = b.load("b2-finetune-shift-robustness.json")
    if d:
        names = {"base100": "submitted spectrum CNN", "b2_153k100": "B2 before the fine-tune", "b2_finetuned": "B2, Reader fine-tuned"}
        for c in d["conditions"]:
            for m, a in c["accuracy"].items():
                b.add(kind="audit", experiment="Shift robustness, CNN vs NeuroHIO B2 (non-junk accuracy, seed 19)",
                      title=f"{c['name']} · {names.get(m, m)}", model=names.get(m, m), seed=19, n=d["n_images"], acc_nonjunk=a,
                      delta_pp=100 * (a - c["accuracy"]["base100"]) if m != "base100" else None,
                      ref="submitted spectrum CNN" if m != "base100" else None,
                      note=f"condition family {c['family']}, level {c['level']}, rms change {c['rms_change']:.3f}")


EXTRACTORS = [source_w32, source_w16, alternate_split, source_cv, multiview, paired_size, calibration_compression,
              logged_run_checks, ensembles_misc, cascades, source_exports, forest_and_judges, benchmarks,
              audits, holdout, neurohio_b2, b2_finetune]


# ----------------------------------------------------------------------------------------------- catalog
METRIC_KEYS = ("acc_all", "acc", "accuracy", "correct", "acc_nonjunk", "acc_clean", "nonjunk_correct", "clean_correct")


def scan_metrics(obj, path="", out=None, limit=80):
    """Every dict that carries an accuracy-like number, with its path inside the file."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(obj, dict):
        found = {k: obj[k] for k in METRIC_KEYS if isinstance(obj.get(k), (int, float)) and not isinstance(obj.get(k), bool)}
        if found:
            row = {"path": path or "(top level)"}
            a = found.get("acc_all", found.get("acc", found.get("accuracy")))
            if a is None and "correct" in found:
                n = obj.get("n") or obj.get("n_val") or (N_VAL if found["correct"] > 1000 else None)
                a = found["correct"] / n if n else None
            if a is not None and a <= 1:
                if path.split(".")[-1] == "nonjunk":
                    row["acc_nonjunk"] = a
                elif path.split(".")[-1] != "junk":
                    row["acc_all"] = a
            nj = found.get("acc_nonjunk", found.get("acc_clean"))
            if nj is not None:
                row["acc_nonjunk"] = nj
            if "correct" in found:
                row["correct"] = found["correct"]
            for k in ("params_total", "params_trainable", "parameters"):
                if isinstance(obj.get(k), (int, float)):
                    row["params"] = obj[k]
                    break
            out.append(row)
        for k, v in obj.items():
            scan_metrics(v, f"{path}.{k}" if path else str(k), out, limit)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:40]):
            scan_metrics(v, f"{path}[{i}]", out, limit)
    return out


def tracked_files(root):
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "results"], capture_output=True, text=True, check=True).stdout
        return set(out.split())
    except (OSError, subprocess.CalledProcessError):
        return None


def catalog(b):
    tracked = tracked_files(b.root)
    by_source = {}
    for e in b.entries:
        by_source.setdefault(e["source"], []).append(e["id"])
    html_reports = {p.stem: p.name for p in b.results.glob("*.html")}
    rows = []
    for path in sorted(b.results.iterdir()):
        if not path.is_file() or path.name == "runs.jsonl" or path.suffix not in (".json", ".jsonl", ".html", ".txt"):
            continue
        role, desc = FILE_ROLES.get(path.name, ("report" if path.suffix == ".html" else "other", ""))
        text = path.read_text(errors="replace") if path.suffix != ".html" else ""
        ids = sorted(set(RUN_ID.findall(text)))
        metrics = []
        if path.suffix == ".json":
            try:
                metrics = scan_metrics(json.loads(text))
            except ValueError:
                pass
        elif path.suffix == ".jsonl":
            for i, line in enumerate(text.splitlines()):
                if line.strip():
                    metrics += scan_metrics(json.loads(line), f"line {i + 1}")
        report = html_reports.get(path.stem) if path.suffix != ".html" else None
        rows.append({
            "file": path.name, "href": rel(f"results/{path.name}"), "role": role, "description": desc,
            "bytes": path.stat().st_size, "modified": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="minutes"),
            "tracked": None if tracked is None else f"results/{path.name}" in tracked,
            "run_ids": [{"id": i, "logged": i in b.logged} for i in ids], "entries": by_source.get(path.name, []),
            "metrics": metrics, "report": report and rel(f"results/{report}"),
        })
    return rows


def collect(root=DEFAULT_ROOT):
    b = Builder(root)
    errors = []
    for fn in EXTRACTORS:
        try:
            fn(b)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError, IndexError) as exc:
            errors.append(f"{fn.__name__} ({b.current}): {type(exc).__name__}: {exc}")
    for e in b.entries:  # never rank a logged run twice: flag rows whose own run id is in runs.jsonl
        if e.get("run_id") and e["run_id"] in b.logged:
            e["duplicate_of_logged"] = True
    return {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(b.root), "page_to_root": PAGE_TO_ROOT, "n_val": N_VAL,
        "splits": {"original": ORIGINAL, "alternate": ALTERNATE},
        "entries": b.entries, "catalog": catalog(b), "errors": errors,
    }


if __name__ == "__main__":
    data = collect(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT)
    out = HERE.parent / "cache" / "standalone.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    kinds = {}
    for e in data["entries"]:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"wrote {out}: {len(data['entries'])} rows {kinds}, {len(data['catalog'])} files")
    for err in data["errors"]:
        print("  extractor error:", err)
