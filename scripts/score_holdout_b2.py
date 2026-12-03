"""Score the frozen NeuroHIO B2 file on the hold-out test split, once, exactly as its pre-registered plan says.

    PYTHONPATH=src python3 scripts/score_holdout_b2.py --dry-run    # checks only; loads no image and no model
    PYTHONPATH=src python3 scripts/score_holdout_b2.py --rehearse   # the full path on the VALIDATION part; writes nothing
    PYTHONPATH=src python3 scripts/score_holdout_b2.py              # the one real scoring run

Plan: results/b2-holdout-plan.json (ADR-b2-holdout-protocol). The checks, metrics, interval and write-once rule
are those of scripts/score_holdout.py, which scored the width-32 CNN and is imported unchanged (its sha256 is pinned).
What differs, because B2 is a different kind of file:
* the model needs exports/second_proposal_model/second_proposal_hio.py (one custom layer) and TensorFlow, so the
  predictor imports that module; its sha256 is pinned, and predict_fn is the one defined in it;
* B2's labels depend on the device, so the plan fixes three fresh-process runs of the same file, in this order:
  GPU (primary), CPU (secondary), GPU again (secondary, repeatability). Only the first GPU run gives the primary score;
* a paired comparison with the CNN's stored hold-out predictions (results/final-model-holdout-result.json).
Before any image is loaded the script refuses unless the plan is approved, the result file is absent, every pinned
sha256 matches, the pinned files are committed without local changes, and the split fingerprint matches.
--rehearse runs the same code on the validation images (already used for model selection) and never slices the
test part; it does not need the plan to be approved or committed, and it writes no result file.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import score_holdout as base  # also hides the GPU from this parent process; the GPU runs get it back explicitly

import numpy as np  # noqa: E402

DEFAULT_PLAN = "results/b2-holdout-plan.json"

PREDICTOR = r'''
import json, sys
import keras
import numpy as np
import second_proposal_hio as sp  # registers the one custom layer; defines predict_fn
import tensorflow as tf

model = keras.models.load_model(sys.argv[1], compile=False)
X = np.load(sys.argv[2])
sp.predict_fn(model, X[:8])  # warm-up, as in the export check that produced the validation counts
pred = sp.predict_fn(model, X, batch_size=int(sys.argv[3]))
np.save("pred.npy", pred)
gpus = tf.config.list_physical_devices("GPU")
print(json.dumps({"keras": keras.__version__, "tensorflow": tf.__version__, "backend": keras.config.backend(),
                  "gpus_visible": len(gpus),
                  "gpu_name": tf.config.experimental.get_device_details(gpus[0]).get("device_name") if gpus else None,
                  "params_trainable": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
                  "params_total": int(model.count_params()),
                  "pred_shape": list(pred.shape), "pred_dtype": str(pred.dtype)}))
'''


def run_checks(repo, plan_path, plan):
    """Every check that needs no image and no model. Returns a list of (name, ok, detail)."""
    from p1.data import make_split

    checks = []
    add = lambda name, ok, detail="": checks.append((name, bool(ok), detail))  # noqa: E731

    add("plan status is 'approved'", plan["status"] == base.APPROVED, f"status: {plan['status']!r}")
    result = repo / plan["scorer"]["result_file"]
    add("result file does not exist yet", not result.exists(), str(result.relative_to(repo)))

    me = Path(__file__).resolve()
    pinned = [("model", repo / plan["model"]["file"], plan["model"]["sha256"]),
              ("custom-layer module", repo / plan["inference"]["module"], plan["inference"]["module_sha256"]),
              ("dataset", repo / plan["data"]["file"], plan["data"]["sha256"]),
              ("scorer", me, plan["scorer"]["sha256"]),
              ("shared scorer code", Path(base.__file__).resolve(), plan["scorer"]["shared_code_sha256"]),
              ("CNN hold-out result", repo / plan["paired_comparison"]["file"], plan["paired_comparison"]["sha256"])]
    for name, path, want in pinned:
        got = base.sha256(path) if path.exists() else "missing"
        add(f"{name} sha256 matches the plan", got == want, f"{path.relative_to(repo)}: {got}")

    tracked = [plan_path] + [path for _, path, _ in pinned]
    status = base.git(repo, "status", "--porcelain", "--", *map(str, tracked))
    untracked = [str(p.relative_to(repo)) for p in tracked
                 if base.git(repo, "ls-files", "--error-unmatch", str(p)).returncode]
    dirty = status.stdout.strip()
    add("plan and every pinned file committed without local changes", not (status.returncode or untracked or dirty),
        "; ".join(filter(None, [f"untracked: {untracked}" if untracked else "", dirty.replace("\n", ", ")])) or "clean")

    with np.load(repo / plan["data"]["file"]) as d:  # labels only: no image is read
        letters = d["labels"].astype(str)
    split = make_split(letters, seed=plan["data"]["split_seed"])
    add("split fingerprint matches", split.fingerprint() == plan["data"]["split_fingerprint"], split.fingerprint())
    add("test part size matches", len(split.test) == plan["data"]["expected_images"], str(len(split.test)))
    return checks


def predict(repo, plan, X, device):
    """Run the module's predict_fn in a fresh process, in a folder holding the model, the module and the images only."""
    model = repo / plan["model"]["file"]
    module = repo / plan["inference"]["module"]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / model.name).write_bytes(model.read_bytes())
        (folder / module.name).write_bytes(module.read_bytes())
        (folder / "predictor.py").write_text(PREDICTOR)
        np.save(folder / "X.npy", X)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # the predictor must not see p1
        env["CUDA_VISIBLE_DEVICES"] = str(plan["inference"]["gpu_index"]) if device == "gpu" else ""
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        run = subprocess.run([sys.executable, "predictor.py", model.name, "X.npy", str(plan["inference"]["batch_size"])],
                             cwd=folder, env=env, capture_output=True, text=True)
        if run.returncode:
            sys.exit(run.stderr[-3000:])
        info = json.loads(run.stdout.strip().splitlines()[-1])
        pred = np.load(folder / "pred.npy")
    want = 1 if device == "gpu" else 0
    if info["gpus_visible"] != want:
        sys.exit(f"the {device} predictor saw {info['gpus_visible']} GPU(s); the plan requires {want}")
    return pred, info


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: binomial(b + c, 0.5) tail, doubled and capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(ok_new, ok_ref, z):
    """Paired comparison of two models on the same images: counts, difference and its 95% interval."""
    n = len(ok_new)
    b, c = int((ok_new & ~ok_ref).sum()), int((~ok_new & ok_ref).sum())
    diff = (b - c) / n
    half = z * math.sqrt((b + c) - (b - c) ** 2 / n) / n
    return {"n": n, "both_correct": int((ok_new & ok_ref).sum()), "b2_only_correct": b, "cnn_only_correct": c,
            "both_wrong": int((~ok_new & ~ok_ref).sum()), "b2_minus_cnn": diff, "ci95_paired": [diff - half, diff + half],
            "mcnemar_exact_p": mcnemar_exact(b, c)}


def summary(y, pred, junk, z):
    ok = pred == y
    k, n, kc, nc = int(ok.sum()), len(y), int(ok[~junk].sum()), int((~junk).sum())
    return {"correct": k, "n": n, "acc_all": k / n, "ci95_wilson": base.wilson(k, n, z),
            "nonjunk_correct": kc, "nonjunk_n": nc, "acc_nonjunk": kc / nc}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--dry-run", action="store_true", help="run the checks only; load no image and no model")
    parser.add_argument("--rehearse", action="store_true", help="run the full path on the validation part; write nothing")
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
    if failed and not args.rehearse:
        sys.exit(f"\nrefusing to score: {len(failed)} check(s) failed.")

    from p1.config import SEED
    from p1.data import load_data, make_split
    from p1.junk import junk_scores_for_split

    part = "val" if args.rehearse else "test"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    images, letters = load_data(repo / plan["data"]["file"])
    split = make_split(letters, seed=plan["data"]["split_seed"])
    assert split.fingerprint() == plan["data"]["split_fingerprint"] and SEED == plan["junk_flags"]["seed"]
    index = getattr(split, part)
    # Fitted on the training part only, recomputed here rather than read from the cache.
    junk_scores = junk_scores_for_split(images, letters, split, seed=plan["junk_flags"]["seed"], use_cache=False)[part]
    junk = junk_scores > plan["junk_flags"]["threshold"]
    y, z = letters[index], plan["interval"]["z"]

    runs = {}
    for name, device in (("gpu", "gpu"), ("cpu", "cpu"), ("gpu_repeat", "gpu")):  # the plan's order; "gpu" is primary
        pred, info = predict(repo, plan, images[index], device)
        if pred.shape != (len(index),) or not set(np.unique(pred)) <= set(plan["inference"]["classes"]):
            sys.exit(f"{name}: predict_fn returned {pred.shape} {pred.dtype} with letters {sorted(set(np.unique(pred)))}")
        runs[name] = (pred, info)
        s = summary(y, pred, junk, z)
        print(f"{part} {name}: {s['correct']} / {s['n']} = {s['acc_all']:.2%}; non-junk {s['acc_nonjunk']:.2%}; "
              f"{int((pred != runs['gpu'][0]).sum())} labels differ from the first GPU run")
    if args.rehearse:
        print("\nrehearsal on the validation part: nothing written, the test part was not read.")
        return

    primary = runs["gpu"][0]
    reference = json.loads((repo / plan["paired_comparison"]["file"]).read_text())
    cnn = np.array(list(reference["predictions"]))
    flags = "".join("1" if j else "0" for j in junk)
    if len(cnn) != len(y) or reference["junk_flags"] != flags:
        sys.exit("the CNN hold-out result does not line up with this test part (length or junk flags differ)")
    ok_b2, ok_cnn = primary == y, cnn == y

    record = {
        "plan": str(plan_path.relative_to(repo)), "plan_sha256": base.sha256(plan_path),
        "git_commit": base.git(repo, "rev-parse", "HEAD").stdout.strip(),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"file": plan["model"]["file"], "sha256": plan["model"]["sha256"], "run_id": plan["model"]["run_id"]},
        "data": {"sha256": plan["data"]["sha256"], "split_fingerprint": split.fingerprint(), "partition": "test",
                 "n": len(index)},
        "predictor": runs["gpu"][1],
        "checks": [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in checks],
        **base.metrics(plan, y, primary, junk_scores),
        "device_runs": {
            name: {**summary(y, pred, junk, z), "labels_differing_from_primary": int((pred != primary).sum()),
                   "predictor": info, "predictions": "".join(pred)}
            for name, (pred, info) in runs.items() if name != "gpu"
        },
        "paired_vs_cnn": {
            "cnn_result": plan["paired_comparison"]["file"], "cnn_correct": int(ok_cnn.sum()),
            "all": paired(ok_b2, ok_cnn, z), "nonjunk": paired(ok_b2[~junk], ok_cnn[~junk], z),
            "labels_differing": int((primary != cnn).sum()),
        },
        "predictions": "".join(primary),  # one letter per test image, in split.test (sorted index) order
        "junk_flags": flags,
    }
    base.write_once(repo / plan["scorer"]["result_file"], record)
    p, s, d = record["primary"], record["secondary"], record["paired_vs_cnn"]["all"]
    print(f"\nhold-out (GPU, primary): {p['correct']} / {p['n']} = {p['acc_all']:.2%} "
          f"[{p['ci95_wilson'][0]:.2%}, {p['ci95_wilson'][1]:.2%}]; non-junk {s['nonjunk']['acc_nonjunk']:.2%}; "
          f"ceiling {s['ceiling']:.2%}. B2 minus CNN: {d['b2_minus_cnn']:+.2%} "
          f"[{d['ci95_paired'][0]:+.2%}, {d['ci95_paired'][1]:+.2%}]. Written to {plan['scorer']['result_file']}.")


if __name__ == "__main__":
    main()
