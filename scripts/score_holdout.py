"""Score the frozen final model on the hold-out test split, once, exactly as the pre-registered plan says.

    PYTHONPATH=src python3 scripts/score_holdout.py --dry-run   # checks only; loads no image and no model
    PYTHONPATH=src python3 scripts/score_holdout.py             # the one real scoring run

Plan: results/final-model-holdout-plan.json (ADR-final-model-holdout-protocol). Before any image is loaded the
script checks, and refuses on any failure:
* the plan's status is "approved";
* the result file does not exist yet (the score is written once and never overwritten);
* the sha256 of the model file, the dataset and this script match the plan, and the predict_fn text matches its
  pinned sha256 and appears verbatim in scripts/export_final_model.py (the Cell 2 check);
* the plan, this script, the model and the dataset are committed with no local changes;
* p1.data.make_split on the labels alone gives the pinned split fingerprint and test size.
--dry-run runs these checks, reports each one, and stops. The real run then fits the junk detector on the training
part only, predicts the test images in a fresh CPU-only process that imports only keras and numpy and never sees
a label, computes the plan's metrics and writes the result file atomically (it fails if the file already exists).
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the parent process never needs a GPU; the predictor is CPU only too
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np  # noqa: E402

DEFAULT_PLAN = "results/final-model-holdout-plan.json"
APPROVED = "approved"

PREDICTOR = r'''
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np

model = keras.models.load_model(sys.argv[1], compile=False)
exec(open(sys.argv[2]).read())  # defines predict_fn: the plan's text, verbatim
pred = predict_fn(np.load(sys.argv[3]))
np.save("pred.npy", pred)
import tensorflow as tf  # already loaded by keras; only used to confirm that no GPU is visible
print(json.dumps({"keras": keras.__version__, "tensorflow": tf.__version__, "backend": keras.config.backend(),
                  "gpus_visible": len(tf.config.list_physical_devices("GPU")),
                  "params_total": int(model.count_params()),
                  "pred_shape": list(pred.shape), "pred_dtype": str(pred.dtype)}))
'''


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z):
    """Wilson score interval for k successes out of n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [centre - half, centre + half]


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def run_checks(repo, plan_path, plan):
    """Every check that needs no image and no model. Returns a list of (name, ok, detail)."""
    from p1.data import make_split

    checks = []
    add = lambda name, ok, detail="": checks.append((name, bool(ok), detail))  # noqa: E731

    add("plan status is 'approved'", plan["status"] == APPROVED, f"status: {plan['status']!r}")
    result = repo / plan["scorer"]["result_file"]
    add("result file does not exist yet", not result.exists(), str(result.relative_to(repo)))

    model = repo / plan["model"]["file"]
    data = repo / plan["data"]["file"]
    me = Path(__file__).resolve()
    for name, path, want in (("model", model, plan["model"]["sha256"]), ("dataset", data, plan["data"]["sha256"]),
                             ("scorer", me, plan["scorer"]["sha256"])):
        got = sha256(path) if path.exists() else "missing"
        add(f"{name} sha256 matches the plan", got == want, f"{path.relative_to(repo)}: {got}")

    source = plan["inference"]["predict_fn_source"]
    got = hashlib.sha256(source.encode()).hexdigest()
    add("predict_fn text matches its pinned sha256", got == plan["inference"]["predict_fn_sha256"], got)
    origin = repo / plan["inference"]["predict_fn_origin"]
    add("predict_fn text appears verbatim in the Cell 2 check", source in origin.read_text(),
        str(origin.relative_to(repo)))

    tracked = [plan_path, me, model, data]
    status = git(repo, "status", "--porcelain", "--", *map(str, tracked))
    untracked = [str(p.relative_to(repo)) for p in tracked
                 if git(repo, "ls-files", "--error-unmatch", str(p)).returncode]
    dirty = status.stdout.strip()
    add("plan, scorer, model and dataset committed without local changes", not (status.returncode or untracked or dirty),
        "; ".join(filter(None, [f"untracked: {untracked}" if untracked else "", dirty.replace("\n", ", ")])) or "clean")

    with np.load(data) as d:  # labels only: no image is read
        letters = d["labels"].astype(str)
    split = make_split(letters, seed=plan["data"]["split_seed"])
    add("split fingerprint matches", split.fingerprint() == plan["data"]["split_fingerprint"], split.fingerprint())
    add("test part size matches", len(split.test) == plan["data"]["expected_images"], str(len(split.test)))
    return checks


def predict_test(repo, plan, X_test):
    """Run the pinned predict_fn in a fresh CPU-only process, in a folder holding no labels."""
    model = repo / plan["model"]["file"]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / model.name).write_bytes(model.read_bytes())
        (folder / "predict_fn.py").write_text(plan["inference"]["predict_fn_source"] + "\n")
        np.save(folder / "X_test.npy", X_test)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # the predictor must not see p1
        run = subprocess.run([sys.executable, "-c", PREDICTOR, model.name, "predict_fn.py", "X_test.npy"],
                             cwd=folder, env=env, capture_output=True, text=True)
        if run.returncode:
            sys.exit(run.stderr[-3000:])
        info = json.loads(run.stdout.strip().splitlines()[-1])
        pred = np.load(folder / "pred.npy")
    return pred, info


def metrics(plan, y, pred, junk_scores):
    from p1.config import CLASSES
    from p1.data import encode_labels
    from p1.measure import accuracy_report

    threshold = plan["junk_flags"]["threshold"]
    junk = junk_scores > threshold
    t, p = encode_labels(y), encode_labels(pred)
    report = accuracy_report(t, p, junk)  # the same function every validation run used
    z = plan["interval"]["z"]
    n, n_clean = len(y), int((~junk).sum())
    k, k_clean = int((t == p).sum()), int((t == p)[~junk].sum())
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (t, p), 1)
    val = plan["model"]["validation"]
    return {
        "primary": {"correct": k, "n": n, "acc_all": k / n, "ci95_wilson": wilson(k, n, z)},
        "secondary": {
            "nonjunk": {"correct": k_clean, "n": n_clean, "acc_nonjunk": k_clean / n_clean,
                        "ci95_wilson": wilson(k_clean, n_clean, z)},
            "junk": {"correct": k - k_clean, "n": n - n_clean, "acc_junk": report["acc_junk"]},
            "junk_share": report["junk_share"], "ceiling": report["ceiling"],
            "gap_to_ceiling": report["ceiling"] - k / n,
            "recall_all": {c: float(confusion[i, i] / max(confusion[i].sum(), 1)) for i, c in enumerate(CLASSES)},
            "recall_nonjunk": report["recall_nonjunk"],
            "confusion_all": confusion.tolist(),
            "confusion_nonjunk": report["confusion_nonjunk"],
            "confusion_axes": "rows: true class, columns: predicted class, both in abcdefghk order",
            "class_counts": {c: int((t == i).sum()) for i, c in enumerate(CLASSES)},
        },
        "descriptive_only": {
            "validation_acc_all": val["acc_all"], "validation_acc_nonjunk": val["acc_nonjunk"],
            "test_minus_validation_acc_all": k / n - val["acc_all"],
            "test_minus_validation_acc_nonjunk": k_clean / n_clean - val["acc_nonjunk"],
        },
    }


def write_once(path, record):
    """Write the result atomically; fail if it exists. os.link refuses to replace an existing file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--dry-run", action="store_true", help="run the checks only; load no image and no model")
    args = parser.parse_args()

    from p1.config import find_root

    repo = find_root()
    plan_path = (repo / args.plan).resolve()
    plan = json.loads(plan_path.read_text())
    checks = run_checks(repo, plan_path, plan)
    for name, ok, detail in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = [name for name, ok, _ in checks if not ok]
    if args.dry_run:
        print(f"\ndry run: {len(checks) - len(failed)} of {len(checks)} checks pass; no image or model was loaded.")
        return
    if failed:
        sys.exit(f"\nrefusing to score: {len(failed)} check(s) failed.")

    from p1.config import SEED
    from p1.data import load_data, make_split
    from p1.junk import junk_scores_for_split

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    images, letters = load_data(repo / plan["data"]["file"])
    split = make_split(letters, seed=plan["data"]["split_seed"])
    assert split.fingerprint() == plan["data"]["split_fingerprint"] and SEED == plan["junk_flags"]["seed"]
    # Fitted on the training part only, recomputed here rather than read from the cache.
    junk_scores = junk_scores_for_split(images, letters, split, seed=plan["junk_flags"]["seed"], use_cache=False)["test"]
    pred, info = predict_test(repo, plan, images[split.test])
    classes = set(plan["inference"]["classes"])
    if pred.shape != (len(split.test),) or not set(np.unique(pred)) <= classes:
        sys.exit(f"predict_fn returned {pred.shape} {pred.dtype} with letters {sorted(set(np.unique(pred)))}")
    if info["gpus_visible"]:
        sys.exit(f"the predictor saw {info['gpus_visible']} GPU(s); the plan requires CPU")

    record = {
        "plan": str(plan_path.relative_to(repo)), "plan_sha256": sha256(plan_path),
        "git_commit": git(repo, "rev-parse", "HEAD").stdout.strip(),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"file": plan["model"]["file"], "sha256": plan["model"]["sha256"], "run_id": plan["model"]["run_id"]},
        "data": {"sha256": plan["data"]["sha256"], "split_fingerprint": split.fingerprint(), "partition": "test",
                 "n": len(split.test)},
        "predictor": info,
        "checks": [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in checks],
        **metrics(plan, letters[split.test], pred, junk_scores),
        "predictions": "".join(pred),  # one letter per test image, in split.test (sorted index) order
        "junk_flags": "".join("1" if s > plan["junk_flags"]["threshold"] else "0" for s in junk_scores),
    }
    write_once(repo / plan["scorer"]["result_file"], record)
    p, s = record["primary"], record["secondary"]
    print(f"\nhold-out: {p['correct']} / {p['n']} = {p['acc_all']:.2%} "
          f"[{p['ci95_wilson'][0]:.2%}, {p['ci95_wilson'][1]:.2%}]; non-junk {s['nonjunk']['acc_nonjunk']:.2%}; "
          f"ceiling {s['ceiling']:.2%}. Written to {plan['scorer']['result_file']}.")


if __name__ == "__main__":
    main()
