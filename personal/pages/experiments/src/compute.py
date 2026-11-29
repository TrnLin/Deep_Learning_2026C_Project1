"""Collect every experiment run into cache/data.json for the experiments page.

Sources: results/runs.jsonl and runs/<run_id>/ (history.json, val_pred.npy) in the main checkout and in
every git worktree of it, so runs made on feature branches show up before they are merged. Runs are
de-duplicated by run_id.

The validation labels and junk flags come from the project package (src/p1) of a checkout that has it,
so the error gallery uses exactly the split and flags the runner used.
"""

import base64
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAGE_ROOT = HERE.parents[3]  # checkout containing this page
OUT = HERE.parent / "cache" / "data.json"

# Reference from the EDA (notebooks/01_eda.ipynb §9.2, its own 80/20 split; re-run on our split as R3).
EDA_BASELINE = {"label": "EDA PCA-100 + RBF-SVM (80/20 split)", "acc_all": 0.792, "acc_nonjunk": 0.867}

IMAGES_PER_CELL = 40

# Left off the page on request (2026-11-20); they stay in results/runs.jsonl.
HIDDEN_RUNS = {"20261120-174121_cnn_base_a35f3122"}  # 200-epoch source-augmentation pilot, seed 19

# Epoch budget of the comparison protocol in force (ADR-fixed-budget-100-epochs; 60 before 2026-11-17).
# Runs with another budget are labelled with theirs. Keep in step with PROTOCOL_EPOCHS in template.html.
PROTOCOL_EPOCHS = 100

PRETRAINED = ("mobilenet", "efficientnet", "resnet50", "convnext", "densenet", "vgg", "xception_imagenet")
CLASSICAL = ("majority", "logreg", "svm", "knn", "gbt", "rf_")
# Own CNNs by architecture (experiment plan tiers 1 and 2); anything else is "own CNN".
OWN_CNN_FAMILIES = (("cnn_base", "plain CNN"), ("cnn_half", "plain CNN"), ("cnn_sep", "separable CNN"),
                    ("cnn_dilated", "dilated CNN"), ("resnet", "residual CNN"), ("mini_xception", "mini-Xception CNN"))


def family(model):
    if model.startswith(PRETRAINED):
        return "pretrained"
    if model.startswith(CLASSICAL):
        return "classical"
    if model.startswith("mlp"):
        return "MLP"
    for prefix, name in OWN_CNN_FAMILIES:
        if model.startswith(prefix):
            return name
    return "own CNN"


def checkouts():
    roots = [PAGE_ROOT]
    try:
        out = subprocess.run(["git", "-C", str(PAGE_ROOT), "worktree", "list", "--porcelain"], capture_output=True,
                             text=True, check=True).stdout
        roots += [Path(line.split(" ", 1)[1]) for line in out.splitlines() if line.startswith("worktree ")]
    except (OSError, subprocess.CalledProcessError):
        pass
    seen, unique = set(), []
    for r in roots:
        if r.resolve() not in seen and r.exists():
            seen.add(r.resolve())
            unique.append(r)
    return unique


def group_key(row):
    keys = ("model", "model_args", "junk_threshold", "epochs", "batch_size", "learning_rate", "weight_decay",
            "patience", "deterministic", "split")
    settings = {k: row.get(k) for k in keys}
    for key, default in (("early_stop_on", "all"), ("schedule", "plateau_es"), ("fine_tune", None), ("label_smoothing", 0.0),
                         ("supcon_epochs", 0), ("augment", None), ("distill_from", None)):  # added later; absent = default
        if row.get(key, default) != default:
            settings[key] = row[key]
    blob = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def group_label(row):
    if row.get("specialist_label"):
        return f"{row['model']} ({row['specialist_label']})"
    if row.get("member_run_ids"):
        members = (row.get("model_args") or {}).get("members")  # e.g. the source-augmented ensemble
        return row["model"] + (f" ({members})" if members else "") + " · three-seed probability average"
    args = ", ".join(f"{k}={v}" for k, v in sorted((row.get("model_args") or {}).items()))
    label = row["model"] + (f" ({args})" if args else "")
    if row.get("junk_threshold") != 0.5:
        label += f" · junk {row.get('junk_threshold')}"
    if row.get("early_stop_on", "all") != "all":
        label += f" · stop on {row['early_stop_on']}"
    if row.get("fine_tune"):
        label += f" · fine-tuned after {row['fine_tune']['after']} ep, lr {row['fine_tune']['learning_rate']:g}"
    elif row["model"].startswith(PRETRAINED):
        label += " · frozen backbone"
    if row.get("weight_decay", 1e-4) != 1e-4:
        label += f" · weight decay {row['weight_decay']:g}"
    if row.get("label_smoothing"):
        label += f" · label smoothing {row['label_smoothing']:g}"
    if row.get("supcon_epochs"):
        label += f" · SupCon {row['supcon_epochs']} ep"
    if row.get("augment"):  # src_* settings transform the digit behind the spectrum (p1.augment); see augmentText
        plain = [f"{k} {v:g}" for k, v in row["augment"].items() if not k.startswith("src_")]
        source = [f"{k[4:]} {v:g}" for k, v in row["augment"].items() if k.startswith("src_")]
        label += (" · aug " + ", ".join(plain) if plain else "") + (" · source aug " + ", ".join(source) if source else "")
    if row.get("distill_from"):
        label += f" · distilled from {len(row['distill_from'])}-model ensemble"
    if row.get("params_trainable") is not None:  # neural runs: which training protocol
        if row.get("schedule", "plateau_es") == "plateau_es":
            label += " · v1 early stopping"
        elif row.get("epochs") != PROTOCOL_EPOCHS:
            label += f" · cosine {row.get('epochs')} epochs"
    return label


def main():
    roots = checkouts()
    try:
        common_dir = subprocess.check_output(
            ["git", "-C", str(PAGE_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True, stderr=subprocess.DEVNULL)
        primary = Path(common_dir.strip()).parent
    except (OSError, subprocess.CalledProcessError):
        primary = PAGE_ROOT
    rows, where = {}, {}
    for root in roots:
        path = root / "results" / "runs.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row["run_id"] not in rows or not (where[row["run_id"]] / "runs" / row["run_id"]).exists():
                    rows[row["run_id"]], where[row["run_id"]] = row, root
        # Ensemble benchmarks, one row per file: the rotation ensemble and the source-augmented one.
        for name in ("hybrid_cnn.json", "hybrid_cnn_source.json"):
            benchmark = root / "results" / name
            if benchmark.is_file():
                row = json.loads(benchmark.read_text())
                rows[row["run_id"]], where[row["run_id"]] = row, root
        specialist_results = root / "results" / "hybrid_cnn_specialists.json"
        if specialist_results.is_file():
            for row in json.loads(specialist_results.read_text()):
                run_id = row["run_id"]
                if run_id not in rows or (root / "runs" / run_id / "val_pred.npy").exists():
                    rows[run_id], where[run_id] = row, root
    # Leave out the superseded 60-epoch cosine runs (ADR-fixed-budget-100-epochs); they stay in runs.jsonl
    # for the 60-vs-100 comparisons in notebooks 02 §13 and 03 §4.
    dropped = [k for k, r in rows.items() if r.get("schedule") == "cosine" and r.get("epochs") == 60]
    archive = {}
    for rid in dropped:
        r = rows[rid]
        archive[rid] = {"run_id": rid, "model": r["model"], "settings": group_label(r),
                        "seed": r["seed"], "epochs": r["epochs_run"], "accuracy": r["val"]["acc_all"]}
    # Runs the user asked not to see (still in runs.jsonl): the single 200-epoch source-augmentation pilot.
    dropped += [k for k in HIDDEN_RUNS if k in rows]
    for k in dropped:
        del rows[k], where[k]
    print(f"{len(rows)} runs from {sum(1 for r in roots if (r / 'results' / 'runs.jsonl').exists())} checkout(s)"
          f" ({len(dropped)} left out: superseded 60-epoch runs and {len(HIDDEN_RUNS)} hidden on request)")

    # Validation labels and junk flags, from a checkout that has the package.
    pkg_root = next((r for r in roots if (r / "src" / "p1" / "junk.py").exists()), None)
    val_info, images = {}, {}
    if pkg_root is not None and rows:
        sys.path.insert(0, str(pkg_root / "src"))
        os.chdir(pkg_root)  # p1 finds the dataset and its junk cache from the working directory
        from p1.config import JUNK_THRESHOLD, find_root
        from p1.data import encode_labels, load_data, make_split
        from p1.junk import junk_scores_for_split

        X, letters = load_data(find_root() / "student_dataset.npz")
        y = encode_labels(letters)
        for seed in sorted({r["split_seed"] for r in rows.values()}):
            split = make_split(letters, seed)
            junk = junk_scores_for_split(X, letters, split)["val"] > JUNK_THRESHOLD
            val_info[split.fingerprint()] = {"idx": split.val, "y": y[split.val], "junk": junk}

    runs = []
    for run_id, row in rows.items():
        root = where[run_id]
        run_dir = root / "runs" / run_id
        hist_path = run_dir / "history.json"
        pred_path = run_dir / "val_pred.npy"
        row["history"] = json.loads(hist_path.read_text()) if hist_path.exists() else None
        row["run_dir"] = str(run_dir) if run_dir.is_dir() else None  # shown in the run's detail sheet
        row["files"] = (sorted([p.name, p.stat().st_size] for p in run_dir.iterdir() if p.is_file())
                        if run_dir.is_dir() else [])
        row["errors"] = None
        info = val_info.get(row.get("split"))
        if info is not None and pred_path.exists():
            pred = np.load(pred_path)
            wrong = np.flatnonzero((pred != info["y"]) & ~info["junk"])
            row["errors"] = [[int(i), int(pred[i])] for i in wrong]
            # Images for the gallery: at most IMAGES_PER_CELL per (true, predicted) cell, to keep the page small.
            per_cell = {}
            for i in wrong:
                cell = (int(info["y"][i]), int(pred[i]))
                if per_cell.get(cell, 0) < IMAGES_PER_CELL:
                    per_cell[cell] = per_cell.get(cell, 0) + 1
                    images.setdefault(row["split"], {})[int(i)] = None
        row["family"] = family(row["model"])
        row["group"] = group_key(row)
        row["group_label"] = group_label(row)
        row["checkout"] = root.name if root != primary else "main"
        runs.append(row)

    val_out = {}
    for fp, info in val_info.items():
        wanted = sorted(images.get(fp, {}))
        val_out[fp] = {
            "y": "".join(map(str, info["y"])),
            "junk": "".join("1" if j else "0" for j in info["junk"]),
            "images": {str(i): base64.b64encode(np.round(X[info["idx"][i]] * 255).astype(np.uint8).tobytes())
                       .decode() for i in wanted},
        }

    # Keep published metrics and example images when their worktree is retired.
    # Live logs take precedence; historical plots can still use their saved predictions.
    previous_page = HERE.parent / "experiments.html"
    if previous_page.exists():
        embedded = previous_page.read_text().split("const DATA = ", 1)[1]
        previous, _ = json.JSONDecoder().raw_decode(embedded)
        live = {r["run_id"]: r for r in runs}
        for prior in previous["runs"]:
            rid = prior["run_id"]
            if rid in HIDDEN_RUNS or (prior.get("schedule") == "cosine" and prior.get("epochs") == 60):
                continue
            if rid not in live:
                if not prior["run_dir"] or not Path(prior["run_dir"]).is_dir():
                    prior.update(run_dir=None, files=[])
                runs.append(prior)
            else:
                for field in ("history", "errors"):
                    if live[rid][field] is None:
                        live[rid][field] = prior[field]
        for entry in previous.get("superseded_runs", []):
            archive.setdefault(entry["run_id"], entry)
        for fp, prior in previous["val"].items():
            if fp in val_out:
                assert (prior["y"], prior["junk"]) == (val_out[fp]["y"], val_out[fp]["junk"])
                val_out[fp]["images"] = prior["images"] | val_out[fp]["images"]
            else:
                val_out[fp] = prior
    runs.sort(key=lambda r: r["started"], reverse=True)

    # The baseline to beat: the SVM re-run on the logged split if there is one, else the EDA figure.
    svm = [r for r in runs if r["model"] == "svm_pca100"]
    baseline = ({"label": "PCA-100 + RBF-SVM on this split", "acc_all": svm[0]["val"]["acc_all"],
                 "acc_nonjunk": svm[0]["val"]["acc_nonjunk"]} if svm else EDA_BASELINE)

    data = {
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "classes": list("abcdefghk"),
        "baseline": baseline,
        "checkouts": [str(r) for r in roots],
        "runs": runs,
        "superseded_runs": sorted(archive.values(), key=lambda r: r["run_id"], reverse=True),
        "val": val_out,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT}: {len(runs)} comparison records, {len(archive)} archived runs, "
          f"{sum(len(v['images']) for v in val_out.values())} gallery images")


if __name__ == "__main__":
    main()
