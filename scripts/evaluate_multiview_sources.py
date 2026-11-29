"""Three fixed phase-reconstruction views through the same trained source classifier: inference only.

Run from the project root (one GPU, memory grows on demand; chunks of 512 images keep it to a few hundred MB):

    TF_FORCE_GPU_ALLOW_GROWTH=true PYTHONPATH=src .venv/bin/python scripts/evaluate_multiview_sources.py views <gpu>
    TF_FORCE_GPU_ALLOW_GROWTH=true PYTHONPATH=src .venv/bin/python scripts/evaluate_multiview_sources.py evaluate <gpu>

Fixed before any result was seen (no sweep):
* views: seeds 0, 1, 2 of p1.multiview_predict.source_views (frozen PHASE_PARAMS, shared_starts=True, so an
  image's view does not depend on batch size or order), equal-weight mean of the three probability vectors.
* models: the already trained source classifiers, width 32 (runs/source_cnn) and width 16 (runs/source_cnn_w16),
  seeds 19, 20, 21, 100 epochs each. No new weights and no new epochs.
* references per model seed: ordinary retrieval (the cached validation sources every earlier result used),
  the single fixed view of seed 0, and the same-seed spectrum CNN (incumbent). Exact McNemar on discordant pairs.
* headline (prespecified): width-16 seed 19, 3 views, vs the submitted model (exports/s4043097_project1_model.keras),
  paired image bootstrap 95% CI (20,000 draws, rng 19); secondary: the fixed width-16 seed 19 + 20 pair, 3 views.
Validation part of split ce1ae4ceb3b1 only; the test part is never read. Views are cached without labels in
runs/multiview/. Writes results/multiview-sources-validation.json.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

from p1.config import select_gpu

STAGE = sys.argv[1]
if STAGE not in ("views", "evaluate", "complete"):
    raise SystemExit("expected views, evaluate or complete")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
select_gpu(int(sys.argv[2]))

import keras  # noqa: E402
import numpy as np  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.multiview_predict import VIEW_CHUNK, VIEW_SEEDS, source_views, views_proba  # noqa: E402
from p1.phase import PHASE_PARAMS  # noqa: E402

OUT = Path("runs/multiview")
VIEWS = OUT / "val-views-seeds-0-1-2.npz"
CHECK = OUT / "consistency-check.json"
RESULT = Path("results/multiview-sources-validation.json")
MEMBERS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
           21: "20261120-172956_cnn_base_3b2c2f83"}
FAMILIES = {"w32": Path("runs/source_cnn"), "w16": Path("runs/source_cnn_w16")}
SEEDS = (19, 20, 21)

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
images = X[split.val]

# ---- stage 1: views (labels are not read) ------------------------------------------------------------------
if STAGE == "views":
    OUT.mkdir(parents=True, exist_ok=True)
    # Consistency: 512 validation spectra, natural order in chunks of 512 vs a fixed permutation in chunks of 96.
    sample = np.arange(512)
    perm = np.random.default_rng(7).permutation(len(sample))
    t0 = time.perf_counter()
    a = source_views(images[sample], seeds=(0,), chunk=512)
    b = source_views(images[sample][perm], seeds=(0,), chunk=96)
    inverse = np.argsort(perm)
    sb, eb = b["sources"][0][inverse], b["error"][0][inverse]
    check = {"n": len(sample), "seed": 0, "a": "natural order, chunk 512", "b": "permuted order (rng 7), chunk 96",
             "max_abs_source_diff": float(np.abs(a["sources"][0] - sb).max()),
             "max_abs_error_diff": float(np.abs(a["error"][0] - eb).max()),
             "images_with_any_diff": int((np.abs(a["sources"][0] - sb).max(axis=(1, 2)) > 0).sum()),
             "seconds": time.perf_counter() - t0}
    m = keras.models.load_model(FAMILIES["w32"] / "seed-19.keras", compile=False)
    from p1.predict import predict_proba
    pa, pb = predict_proba(m, a["sources"][0]), predict_proba(m, sb)
    check.update({"model": "w32 seed 19", "label_agreement": float((pa.argmax(1) == pb.argmax(1)).mean()),
                  "max_abs_prob_diff": float(np.abs(pa - pb).max())})
    print(json.dumps(check, indent=1), flush=True)
    CHECK.write_text(json.dumps(check, indent=1) + "\n")

    t0 = time.perf_counter()
    views = source_views(images, seeds=VIEW_SEEDS, chunk=VIEW_CHUNK)
    seconds = time.perf_counter() - t0
    # The sample's seed-0 view must match the full run (another chunking of the same images).
    check["full_run_vs_sample_max_abs_diff"] = float(np.abs(views["sources"][0][sample] - a["sources"][0]).max())
    CHECK.write_text(json.dumps(check, indent=1) + "\n")
    np.savez_compressed(VIEWS, **views)
    meta = {"split": split.fingerprint(), "part": "val", "n": len(images), "seeds": list(VIEW_SEEDS),
            "chunk": VIEW_CHUNK, "shared_starts": True, "phase_params": {k: list(v) if isinstance(v, tuple) else v
                                                                         for k, v in PHASE_PARAMS.items()},
            "seconds_three_views": seconds, "labels_stored": False,
            "error_median_per_view": [float(np.median(e)) for e in views["error"]],
            "full_run_vs_sample_max_abs_diff": check["full_run_vs_sample_max_abs_diff"]}
    VIEWS.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1), flush=True)
    raise SystemExit

# ---- stage 2: evaluation -----------------------------------------------------------------------------------
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.measure import count_params, environment_info  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

truth = encode_labels(letters)[split.val]
clean = junk_scores_for_split(X, letters, split)["val"] <= JUNK_THRESHOLD
ordinary = sources_for_part(X, split, "val")
with np.load(VIEWS) as f:
    views = {k: f[k] for k in f.files}
assert list(views["seeds"]) == list(VIEW_SEEDS) and views["sources"].shape[1] == len(images)


def mcnemar_p(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score(p, ref_pred=None):
    pred = p.argmax(1)
    ok = pred == truth
    out = {"correct": int(ok.sum()), "acc_all": float(ok.mean()), "acc_clean": float(ok[clean].mean()),
           "correct_clean": int(ok[clean].sum())}
    if ref_pred is not None:
        ref = ref_pred == truth
        fixed, lost = int((ok & ~ref).sum()), int((~ok & ref).sum())
        out.update({"fixed": fixed, "lost": lost, "net": fixed - lost, "mcnemar_p": mcnemar_p(fixed, lost),
                    "clean_fixed": int((ok & ~ref & clean).sum()), "clean_lost": int((~ok & ref & clean).sum())})
    return out


def bootstrap(p, ref_pred, draws=20000, seed=19):
    """Paired image bootstrap of the accuracy difference (points). Resampling images is a multinomial draw
    over the three per-image outcomes (candidate-only right, both same, reference-only right)."""
    ok, ref = p.argmax(1) == truth, ref_pred == truth
    n = len(ok)
    fixed, lost = int((ok & ~ref).sum()), int((~ok & ref).sum())
    counts = np.random.default_rng(seed).multinomial(n, [lost / n, 1 - (fixed + lost) / n, fixed / n], draws)
    lo, hi = np.quantile(100 * (counts[:, 2] - counts[:, 0]) / n, [0.025, 0.975])
    return {"delta_points": 100 * (fixed - lost) / n, "ci95_points": [float(lo), float(hi)], "draws": draws,
            "rng": seed, "fixed": fixed, "lost": lost, "mcnemar_p": mcnemar_p(fixed, lost)}


results = {"per_family": {}, "pending": []}
incumbent = {s: predict_proba(keras.models.load_model(Path("runs") / MEMBERS[s] / "model.keras", compile=False), images)
             for s in SEEDS}
submitted_model = keras.models.load_model("exports/s4043097_project1_model.keras", compile=False)
submitted = predict_proba(submitted_model, images)
results["submitted"] = {**score(submitted), **count_params(submitted_model),
                        "label_disagreements_vs_run_19": int((submitted.argmax(1) != incumbent[19].argmax(1)).sum())}
models, three_view = {}, {}
for family, folder in FAMILIES.items():
    present = [s for s in SEEDS if (folder / f"seed-{s}.keras").exists()]
    if len(present) < len(SEEDS):
        results["pending"].append({"family": family, "missing_seeds": [s for s in SEEDS if s not in present]})
    rows = {}
    for s in present:
        m = keras.models.load_model(folder / f"seed-{s}.keras", compile=False)
        models[family, s] = m
        p_ord = predict_proba(m, ordinary["sources"])
        p_views = [predict_proba(m, v) for v in views["sources"]]
        p3 = np.mean(p_views, axis=0)
        three_view[family, s] = p3
        np.save(OUT / f"val-pred-{family}-{s}.npy", p3.argmax(1))
        inc = incumbent[s].argmax(1)
        rows[s] = {
            **count_params(m),
            "incumbent_same_seed": score(incumbent[s]),
            "ordinary_retrieval": score(p_ord, inc),
            **{f"single_view_seed{v}": score(p, inc) for v, p in zip(VIEW_SEEDS, p_views)},
            "three_view": score(p3, inc),
            "three_view_vs_ordinary": score(p3, p_ord.argmax(1)),
            "three_view_vs_single_view_seed0": score(p3, p_views[0].argmax(1)),
        }
        r = rows[s]
        print(f"{family} seed {s}: incumbent {r['incumbent_same_seed']['acc_all']:.2%}  ordinary "
              f"{r['ordinary_retrieval']['acc_all']:.2%}  view0 {r['single_view_seed0']['acc_all']:.2%}  3-view "
              f"{r['three_view']['acc_all']:.2%} (vs ordinary {r['three_view_vs_ordinary']['net']:+d}, "
              f"p {r['three_view_vs_ordinary']['mcnemar_p']:.3g})  clean {r['ordinary_retrieval']['acc_clean']:.2%} -> "
              f"{r['three_view']['acc_clean']:.2%}", flush=True)
    if rows:
        summary = {}
        for key in ("incumbent_same_seed", "ordinary_retrieval", "single_view_seed0", "three_view"):
            for metric in ("acc_all", "acc_clean"):
                v = np.array([rows[s][key][metric] for s in rows])
                summary[f"{key}_{metric}_mean"] = float(v.mean())
                summary[f"{key}_{metric}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
        d = np.array([rows[s]["three_view"]["acc_all"] - rows[s]["ordinary_retrieval"]["acc_all"] for s in rows])
        summary["three_view_minus_ordinary_points_per_seed"] = [float(100 * x) for x in d]
        summary["three_view_minus_ordinary_points_mean"] = float(100 * d.mean())
        rows["summary_over_seeds"] = summary
    results["per_family"][family] = rows

# ---- headline and secondary candidates vs the submitted model ---------------------------------------------
sub_pred = submitted.argmax(1)
candidates = {}
if ("w16", 19) in models:
    candidates["w16_seed19_three_view"] = (three_view["w16", 19], [models["w16", 19]])
if ("w16", 19) in models and ("w16", 20) in models:
    candidates["w16_seed19_20_pair_three_view"] = (0.5 * (three_view["w16", 19] + three_view["w16", 20]),
                                                   [models["w16", 19], models["w16", 20]])
if ("w32", 19) in models:
    candidates["context_w32_seed19_three_view"] = (three_view["w32", 19], [models["w32", 19]])
results["vs_submitted"] = {}
for name, (p, ms) in candidates.items():
    params = [count_params(m) for m in ms]
    results["vs_submitted"][name] = {
        **score(p), "bootstrap_vs_submitted": bootstrap(p, sub_pred),
        "params_trainable": sum(c["params_trainable"] for c in params),
        "params_total": sum(c["params_total"] for c in params),
        "under_100k_total": sum(c["params_total"] for c in params) <= 100_000,
        "trained_epochs": "100 per member, no new training", "views": list(VIEW_SEEDS)}
    v = results["vs_submitted"][name]
    print(f"{name}: {v['acc_all']:.2%} (clean {v['acc_clean']:.2%}), {v['params_total']} params, vs submitted "
          f"{v['bootstrap_vs_submitted']['delta_points']:+.2f} pts CI {v['bootstrap_vs_submitted']['ci95_points']}",
          flush=True)

# ---- raw-spectrum path check and timing (GPU, not exclusive: a trainer may run on the other GPU) ----------
from p1.multiview_predict import make_multiview_predict_fn  # noqa: E402
from p1.source_predict import spectra_to_sources  # noqa: E402

key = ("w16", 19) if ("w16", 19) in models else ("w32", 19)
if STAGE == "complete":
    # Additional model seeds use the same cached views. Carry forward the raw-path test and measured
    # latency of the already verified seed-19 model, after checking that its scores and inputs match.
    prior = json.loads(RESULT.read_text())
    assert prior["inference_path"]["model"] == f"{key[0]} seed {key[1]}"
    assert prior["views"] == json.loads(VIEWS.with_suffix(".json").read_text())
    assert prior["consistency_check"] == json.loads(CHECK.read_text())
    assert prior["per_family"][key[0]][str(key[1])]["three_view"] == results["per_family"][key[0]][key[1]]["three_view"]
    results["inference_path"] = prior["inference_path"]
    results["inference_path"]["verification_note"] = "Measured in the preceding evaluation of this same seed-19 model and view cache."
else:
    fn = make_multiview_predict_fn(models[key])
    fn(images[:8])  # compile once for the chunk shapes in use
    t0 = time.perf_counter()
    letters_path = fn(images)
    three_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    one = spectra_to_sources(images)[0]
    one_s = time.perf_counter() - t0
    cached = np.asarray(CLASSES)[three_view[key].argmax(1)]
    results["inference_path"] = {
        "model": f"{key[0]} seed {key[1]}", "fn": "p1.multiview_predict.make_multiview_predict_fn(model)",
        "label_disagreements_vs_cached_views": int((letters_path != cached).sum()),
        "acc_all": float((letters_path == np.asarray(CLASSES)[truth]).mean()),
        "empty_input_shape": list(fn(np.zeros((0, 32, 32), np.float32)).shape),
        "dtype": str(letters_path.dtype),
        "seconds_4500_three_views_full_path": three_s,
        "seconds_4500_ordinary_single_retrieval": one_s,
        "timing_note": "One warm run each on one RTX A6000, not under timing_exclusive (other GPU busy training). "
                       "Three views cost about three retrievals; the classifier forward pass is a small share.",
    }
print(json.dumps(results["inference_path"], indent=1), flush=True)
results.update({
    "views": json.loads(VIEWS.with_suffix(".json").read_text()),
    "consistency_check": json.loads(CHECK.read_text()),
    "protocol": "inference only: views seeds 0,1,2 fixed in advance, equal weights, no sweep; models trained "
                "100 epochs each (no new training); validation split ce1ae4ceb3b1, test part never read",
    "n_val": int(len(truth)), "n_val_clean": int(clean.sum()),
    "n_val_untrusted_ordinary": int((ordinary["error"] > MAX_ROUND_TRIP).sum()),
    "env": environment_info(),
})
RESULT.write_text(json.dumps(results, indent=2, default=str) + "\n")
print(f"wrote {RESULT}")
