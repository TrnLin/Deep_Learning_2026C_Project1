"""Overfitting check for the four variants (network x epochs): writes src_data/overfit.json for build.py.

    cd personal/pages/proposed-vs-current-model && ../../../.venv/bin/python3 overfit.py

For every project-pipeline run (seeds 19-24) it loads the saved model and scores, without augmentation, the cleaned
training images, the clean validation images and the 102 training images whose label out-of-fold models reject
(research/out/drop_p05.npy, almost all the digit 1 with a random label). It also averages the per-epoch curves
logged in runs/<run_id>/history.json. Needs the run folders and research/out; validation only, no hold-out.
"""
import collections, glob, json, os, sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[2]
sys.path.insert(0, str(repo / "research"))
from common import *  # noqa: E402,F401  (setup, load, np, OUT)

setup(0)
import keras  # noqa: E402

d = load()
SRC = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
g = collections.defaultdict(dict)
for line in open(repo / "results" / "runs.jsonl"):
    r = json.loads(line)
    if (r.get("model") != "cnn_base" or r.get("augment") != SRC or r.get("label_smoothing") != 0.05 or r.get("schedule") != "cosine"
            or r.get("distill_from") or r["model_args"].get("width") != 32):
        continue
    g[(tuple(r["model_args"].get("convs_per_stage", [2, 2, 1])), r["epochs"])][r["seed"]] = r
roots = glob.glob(str(repo.parent / "*" / "runs")) + ["/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/runs"]


def find(run_id):
    return next(f"{root}/{run_id}" for root in roots if os.path.exists(f"{root}/{run_id}/model.keras"))


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


junk, y, rejected = d["junk_va"], d["yva"], np.load(OUT / "drop_p05.npy")
out = {"n_train": int(len(d["ytr"])), "n_val_clean": int((~junk).sum()), "n_rejected": int(rejected.sum()), "variants": {}}
for name, key in (("current_100", ((2, 2, 1), 100)), ("current_300", ((2, 2, 1), 300)), ("proposed_100", ((2, 1, 1), 100)),
                  ("proposed_300", ((2, 1, 1), 300))):
    rows, hist = [], []
    for seed, r in sorted(g[key].items()):
        p = find(r["run_id"])
        m = keras.models.load_model(f"{p}/model.keras", compile=False)
        ptr, pva = m.predict(d["Xtr"], batch_size=1024, verbose=0), m.predict(d["Xva"], batch_size=1024, verbose=0)
        ok = ptr.argmax(1) == d["ytr"]
        rows.append({"train": 100 * ok[~rejected].mean(), "val": 100 * (pva.argmax(1) == y)[~junk].mean(), "rejected": 100 * ok[rejected].mean(),
                     "train_nll": nll(ptr[~rejected], d["ytr"][~rejected]), "val_nll": nll(pva[~junk], y[~junk])})
        hist.append(json.load(open(f"{p}/history.json")))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    mean["gap"] = mean["train"] - mean["val"]
    curves = {k: np.mean([h[k] for h in hist], axis=0).round(4).tolist() for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
    vl = np.array(curves["val_loss"])
    out["variants"][name] = {**mean, "seeds": len(rows), "epochs": key[1], "curves": curves, "val_loss_min": float(vl.min()),
                             "val_loss_min_epoch": int(vl.argmin()) + 1, "val_loss_final": float(vl[-1])}
    print(name, {k: round(v, 3) for k, v in mean.items()}, "val loss min", round(vl.min(), 4), "at", int(vl.argmin()) + 1, "final", round(vl[-1], 4))
(here / "src_data" / "overfit.json").write_text(json.dumps(out))
