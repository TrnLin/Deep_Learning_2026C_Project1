"""Alternate development split: retrain the incumbent and the two source CNNs and compare them on a new validation set.

Run from the project root with PYTHONPATH=src and the project venv, in this order:

    python scripts/run_alternate_split.py prepare                 # split, fingerprints, junk refit (CPU only)
    python scripts/run_alternate_split.py train <gpu> incumbent   # spectrum cnn_base w32 + source augmentation
    python scripts/run_alternate_split.py train <gpu> w32         # source CNN width 32
    python scripts/run_alternate_split.py train <gpu> w16         # source CNN width 16
    python scripts/run_alternate_split.py views <gpu>             # 3 fresh phase-retrieval views of the new validation
    python scripts/run_alternate_split.py evaluate <gpu>          # paired comparisons -> results/alternate-split-validation.json

Fixed before any result was seen (single pre-specified experiment, no sweep, no short fits):
* split: the hold-out test rows of the original 70/15/15 split (ce1ae4ceb3b1) stay exactly as they are and are
  never read for fitting, prediction, tuning or scoring. New validation = 4,500 images drawn only from the OLD
  training part: train_test_split(old.train, test_size=4500, stratify=letters[old.train], random_state=73),
  sorted. New training = the other 16,500 old training images + all 4,500 old validation images, sorted.
  This is an alternate development split of the same 25,500 development images, not independent data.
* junk detector (p1.junk.fit_junk_detector, all stages: PCA, k-means, evenness, logistic regression) refitted on
  the new training images only, seed 19, usual threshold 0.5: out-of-fold scores clean the new training set,
  detector scores flag new-validation junk for the non-junk subgroup. Test images are not scored.
* sources: the ordinary label-free phase reconstructions already cached for the old train and old validation
  parts (cache/sources_*), reassembled by original dataset index. Used for training (and for curves only).
  No old learned weights and no old junk scores are reused.
* models, fresh initialisation, training seed 19 for each, 100-epoch cosine, final weights kept:
  - incumbent: cnn_base width 32 with its source augmentation, through p1.runner.run_experiment (unchanged
    entry point; the logged config of run 20261120-172448_cnn_base_7abc102c);
  - source CNN width 32 and width 16: source_cnn / source_batches taken verbatim from
    scripts/evaluate_source_classifier.py (same augmentation, AdamW 1e-3, wd 1e-4, label smoothing 0.05, batch 128).
* evaluation: both source CNNs on their true 3-view path (p1.multiview_predict, seeds 0, 1, 2, shared_starts),
  the views generated afresh from the new validation spectra and shared by the two widths; the incumbent on the
  spectra. Primary: w32 minus incumbent on all 4,500 new validation images. Secondary: w16 minus incumbent,
  w32 minus w16, and each on the non-junk subgroup. Exact McNemar, net wins/losses, paired image bootstrap
  95% CI (20,000 draws, rng 19). No model selection.
Outputs: runs/alternate_split/ (split, junk scores, models, histories, views, predictions),
results/alternate-split-validation.json.
"""
import ast
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from p1.config import select_gpu

STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE not in ("prepare", "train", "views", "evaluate", "report"):
    raise SystemExit("expected prepare, train, views, evaluate or report")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
select_gpu(None if STAGE in ("prepare", "report") else int(sys.argv[2]))

import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import Split, encode_labels, load_data, make_split  # noqa: E402

OUT = Path("runs/alternate_split")
SPLIT_FILE = OUT / "split.npz"
JUNK_FILE = OUT / "junk.npz"
VIEWS_FILE = OUT / "views" / "new-val-views-seeds-0-1-2.npz"
RESULT = Path("results/alternate-split-validation.json")
SEED, NEW_VAL_SIZE, NEW_VAL_STATE = 19, 4500, 73
EPOCHS = 100
OLD_FINGERPRINT = "ce1ae4ceb3b1"
INCUMBENT_RUN = "20261120-172448_cnn_base_7abc102c"
INCUMBENT_CFG = {"model": "cnn_base", "model_args": {"width": 32}, "seed": SEED, "schedule": "cosine",
                 "epochs": EPOCHS, "label_smoothing": 0.05,
                 "augment": {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08,
                             "src_elastic": 1.0}}
WIDTHS = {"w32": 32, "w16": 16}

X, letters = load_data("student_dataset.npz")
labels = encode_labels(letters)
old = make_split(letters)
assert old.fingerprint() == OLD_FINGERPRINT, old.fingerprint()


def digest(idx):
    return hashlib.sha256(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16]


def alternate_split():
    """The alternate split, rebuilt deterministically and checked; test = the original hold-out rows."""
    _, val = train_test_split(old.train, test_size=NEW_VAL_SIZE, stratify=letters[old.train],
                              random_state=NEW_VAL_STATE)
    val = np.sort(val)
    train = np.sort(np.concatenate([np.setdiff1d(old.train, val), old.val]))
    new = Split(train, val, old.test, SEED)
    assert len(val) == 4500 and len(train) == 21000 and len(new.test) == 4500
    assert np.isin(val, old.train).all() and not np.isin(val, old.val).any() and not np.isin(val, old.test).any()
    assert len(np.intersect1d(train, val)) == 0 and len(np.intersect1d(train, old.test)) == 0
    assert np.array_equal(np.sort(np.concatenate([train, val, new.test])), np.arange(len(X)))
    assert np.isin(old.val, train).all()
    return new


new = alternate_split()


def reassembled_sources(indices):
    """Old ordinary (label-free) reconstructions of the given dataset rows, looked up by original index."""
    from p1.phase import sources_for_part

    full = {"sources": np.zeros((len(X), 32, 32), np.float32), "error": np.full(len(X), np.nan, np.float32),
            "log_range": np.full(len(X), np.nan, np.float32)}
    for part in ("train", "val"):
        found = sources_for_part(X, old, part)  # existing cache only; asserted below
        rows = getattr(old, part)
        for k in full:
            full[k][rows] = found[k]
    out = {k: v[indices] for k, v in full.items()}
    assert np.isfinite(out["error"]).all(), "a requested row has no cached reconstruction (test rows never do)"
    return out


def load_junk():
    with np.load(JUNK_FILE) as f:
        assert str(f["split"]) == new.fingerprint()
        return {"train": f["train"], "val": f["val"]}


# ---- prepare: split record and junk refit (labels of the new training images only) ----------------------------
if STAGE == "prepare":
    from p1.junk import JUNK_PARAMS, fit_junk_detector

    OUT.mkdir(parents=True, exist_ok=True)
    for path in (SPLIT_FILE, JUNK_FILE):
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
    np.savez_compressed(SPLIT_FILE, train=new.train, val=new.val, test=new.test, fingerprint=new.fingerprint())
    t0 = time.perf_counter()
    oof, detector = fit_junk_detector(X[new.train], letters[new.train], SEED, **JUNK_PARAMS)
    val_scores = detector.score(X[new.val])  # test images are not scored
    np.savez_compressed(JUNK_FILE, train=oof, val=val_scores, split=new.fingerprint())
    (OUT / "junk.json").write_text(json.dumps({
        "fitted_on": "new training images only (21,000)", "seed": SEED, **JUNK_PARAMS, "threshold": JUNK_THRESHOLD,
        "junk_clusters": detector.junk_clusters.tolist(),
        "cluster_evenness": np.round(detector.cluster_evenness, 4).tolist(),
        "n_train_flagged": int((oof > JUNK_THRESHOLD).sum()), "n_val_flagged": int((val_scores > JUNK_THRESHOLD).sum()),
        "seconds": time.perf_counter() - t0, "test_scored": False}, indent=1) + "\n")
    print(f"split {new.fingerprint()}: train {len(new.train)}, val {len(new.val)}, test {len(new.test)}; "
          f"junk flagged train {(oof > JUNK_THRESHOLD).sum()}, val {(val_scores > JUNK_THRESHOLD).sum()}", flush=True)
    raise SystemExit

if STAGE == "report":
    from alternate_split_report import render  # scripts/alternate_split_report.py

    html_path = RESULT.with_suffix(".html")
    html_path.write_text(render(json.loads(RESULT.read_text())))
    print(f"wrote {html_path}")
    raise SystemExit

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

assert str(np.load(SPLIT_FILE)["fingerprint"]) == new.fingerprint()


def original_source_code():
    """turn_180, source_cnn and source_batches exactly as written in scripts/evaluate_source_classifier.py.

    That script trains on the original split at import time, so its definitions are compiled here on their own.
    """
    path = Path("scripts/evaluate_source_classifier.py")
    tree = ast.parse(path.read_text())
    wanted = {"turn_180", "source_cnn", "source_batches", "SOURCE", "BATCH", "WIDTH", "EPOCHS"}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            names |= {e.id for t in node.targets if isinstance(t, ast.Tuple) for e in t.elts}
            if names & wanted:
                keep.append(node)
    namespace = {"keras": keras, "np": np, "tf": tf, "layers": keras.layers, "CLASSES": CLASSES}
    exec(compile(ast.Module(keep, []), str(path), "exec"), namespace)
    assert namespace["SOURCE"] == INCUMBENT_CFG["augment"] and namespace["BATCH"] == 128
    assert namespace["EPOCHS"] == EPOCHS
    return namespace, hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# ---- train -------------------------------------------------------------------------------------------------------
if STAGE == "train":
    which = sys.argv[3]
    if which not in ("incumbent", *WIDTHS):
        raise SystemExit("expected incumbent, w32 or w16")
    junk = load_junk()
    found = reassembled_sources(new.train)

    if which == "incumbent":
        import p1.phase
        from p1.runner import Data, ExperimentConfig, run_experiment

        target = OUT / "incumbent"
        if target.exists() and any(target.iterdir()):
            raise SystemExit(f"{target} is not empty; refusing a second incumbent run")
        # The runner rebuilds sources by split fingerprint; give it the reassembled old reconstructions instead.
        def reassembled_for_training(X_, split_, *args, **kwargs):
            assert split_.fingerprint() == new.fingerprint() and X_ is X
            return found

        p1.phase.sources_for_training = reassembled_for_training
        data = Data(X, labels, new, {"train": junk["train"], "val": junk["val"], "test": None})
        cfg = ExperimentConfig(**INCUMBENT_CFG, tags=["alternate-split"],
                               notes="alternate development split (val from old train, random_state 73)")
        row, _ = run_experiment(cfg, data, cpu_time=False, verbose=2, results_file=OUT / "runs.jsonl",
                                runs_root=target)
        print(f"incumbent {row['run_id']}: {row['epochs_run']} epochs, val acc {row['val']['acc_all']:.4f}", flush=True)
        raise SystemExit

    from p1.locks import EpochGate
    from p1.train import compile_model, set_seeds

    code, code_hash = original_source_code()
    width = WIDTHS[which]
    target = OUT / f"source_{which}"
    if (target / "model.keras").exists():
        raise SystemExit(f"{target}/model.keras exists; refusing to overwrite")
    keep = junk["train"] <= JUNK_THRESHOLD
    from p1.phase import MAX_ROUND_TRIP

    digits, trusted = found["sources"][keep], found["error"][keep] <= MAX_ROUND_TRIP
    y = keras.utils.to_categorical(labels[new.train][keep], len(CLASSES)).astype(np.float32)
    print(f"{which}: {len(digits)} training digits, {int((~trusted).sum())} untrusted (not augmented)", flush=True)
    set_seeds(SEED)
    model = code["source_cnn"](width)
    steps = math.ceil(len(digits) / code["BATCH"])
    compile_model(model, keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=EPOCHS * steps, alpha=0.0),
                  1e-4, label_smoothing=0.05)
    val = reassembled_sources(new.val)["sources"]  # curves only; decides nothing (final weights kept)
    val_y = keras.utils.to_categorical(labels[new.val], len(CLASSES))
    t0 = time.perf_counter()
    fit = model.fit(code["source_batches"](digits, trusted, y, SEED), steps_per_epoch=steps, epochs=EPOCHS,
                    validation_data=(val, val_y), callbacks=[EpochGate()], verbose=2)
    seconds = time.perf_counter() - t0
    target.mkdir(parents=True, exist_ok=True)
    model.save(target / "model.keras")
    history = {k: [float(v) for v in vals] for k, vals in fit.history.items()}
    (target / "history.json").write_text(json.dumps({
        "width": width, "seed": SEED, "split": new.fingerprint(), "train_seconds": seconds,
        "n_train": int(len(digits)), "n_untrusted": int((~trusted).sum()), "augment": code["SOURCE"],
        "source_code": "scripts/evaluate_source_classifier.py", "source_code_sha256_16": code_hash,
        "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "history": history}, indent=1))
    print(f"{which}: trained in {seconds:.0f} s, {len(history['loss'])} epochs, final train acc "
          f"{history['accuracy'][-1]:.4f}", flush=True)
    raise SystemExit

# ---- views: three fresh retrievals of the new validation spectra (labels not read) ------------------------------
if STAGE == "views":
    from p1.multiview_predict import VIEW_SEEDS, source_views

    if VIEWS_FILE.exists():
        raise SystemExit(f"{VIEWS_FILE} exists; refusing to overwrite")
    VIEWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    views = source_views(X[new.val], VIEW_SEEDS)
    seconds = time.perf_counter() - t0
    np.savez_compressed(VIEWS_FILE, **views, rows=new.val)
    VIEWS_FILE.with_suffix(".json").write_text(json.dumps({
        "seeds": list(VIEW_SEEDS), "rows_sha256_16": digest(new.val), "n": int(len(new.val)), "seconds": seconds,
        "error_median_per_view": np.median(views["error"], axis=1).tolist()}, indent=1) + "\n")
    print(f"views {VIEW_SEEDS} of {len(new.val)} images in {seconds:.0f} s", flush=True)
    raise SystemExit

# ---- evaluate ----------------------------------------------------------------------------------------------------
from p1.measure import environment_info  # noqa: E402
from p1.multiview_predict import views_proba  # noqa: E402
from p1.phase import MAX_ROUND_TRIP  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

junk = load_junk()
truth = labels[new.val]
clean = junk["val"] <= JUNK_THRESHOLD
with np.load(VIEWS_FILE) as f:
    assert np.array_equal(f["rows"], new.val) and list(f["seeds"]) == [0, 1, 2]
    views = {k: f[k] for k in ("sources", "error")}

incumbent_rows = [json.loads(line) for line in (OUT / "runs.jsonl").read_text().splitlines() if line.strip()]
assert len(incumbent_rows) == 1, "expected exactly one incumbent run"
inc_row = incumbent_rows[0]
assert inc_row["epochs_run"] == EPOCHS and inc_row["split"] == new.fingerprint() and inc_row["n_val"] == 4500
models = {"incumbent": keras.models.load_model(OUT / "incumbent" / inc_row["run_id"] / "model.keras", compile=False)}
histories = {}
for name in WIDTHS:
    histories[name] = json.loads((OUT / f"source_{name}" / "history.json").read_text())
    assert len(histories[name]["history"]["loss"]) == EPOCHS and histories[name]["split"] == new.fingerprint()
    models[name] = keras.models.load_model(OUT / f"source_{name}" / "model.keras", compile=False)

probs = {"incumbent": predict_proba(models["incumbent"], X[new.val])}
for name in WIDTHS:
    probs[name] = views_proba(models[name], views["sources"])
pred = {k: p.argmax(1) for k, p in probs.items()}
np.savez_compressed(OUT / "new-val-predictions.npz", rows=new.val, **{f"pred_{k}": v for k, v in pred.items()},
                    **{f"proba_{k}": v for k, v in probs.items()})
stored = np.load(OUT / "incumbent" / inc_row["run_id"] / "val_pred.npy")

# Secondary context: one ordinary retrieval (the reassembled cached source) instead of the three views.
ordinary = reassembled_sources(new.val)
pred_ordinary = {name: predict_proba(models[name], ordinary["sources"]).argmax(1) for name in WIDTHS}


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b and c."""
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def accuracy(p, mask=None):
    ok = p == truth if mask is None else (p == truth)[mask]
    return {"correct": int(ok.sum()), "n": int(ok.size), "acc": float(ok.mean())}


def paired(a, b, mask, draws=20000):
    """a minus b on the images in mask: accuracy difference, discordant counts, exact McNemar, bootstrap CI."""
    oa, ob = (pred[a] == truth)[mask], (pred[b] == truth)[mask]
    wins, losses = int((oa & ~ob).sum()), int((~oa & ob).sum())
    diff = oa.astype(np.int8) - ob.astype(np.int8)
    rng = np.random.default_rng(19)
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(draws)])
    return {"candidate": a, "reference": b, "n": int(mask.sum()),
            "acc_candidate": float(oa.mean()), "acc_reference": float(ob.mean()),
            "diff_points": float(100 * diff.mean()), "wins": wins, "losses": losses, "net": wins - losses,
            "mcnemar_exact_p": mcnemar_p(wins, losses),
            "bootstrap95_points": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
            "bootstrap": f"{draws} paired image resamples, numpy default_rng(19)"}


everyone = np.ones(len(truth), bool)
comparisons = {
    "primary_w32_minus_incumbent_all": paired("w32", "incumbent", everyone),
    "w16_minus_incumbent_all": paired("w16", "incumbent", everyone),
    "w32_minus_w16_all": paired("w32", "w16", everyone),
    "w32_minus_incumbent_nonjunk": paired("w32", "incumbent", clean),
    "w16_minus_incumbent_nonjunk": paired("w16", "incumbent", clean),
    "w32_minus_w16_nonjunk": paired("w32", "w16", clean),
}
for k, c in comparisons.items():
    print(f"{k}: {c['acc_candidate']:.4f} vs {c['acc_reference']:.4f} = {c['diff_points']:+.2f} pts "
          f"[{c['bootstrap95_points'][0]:+.2f}, {c['bootstrap95_points'][1]:+.2f}], wins {c['wins']} losses "
          f"{c['losses']} net {c['net']:+d}, McNemar p {c['mcnemar_exact_p']:.3g}", flush=True)


def param_counts(m):
    tr = int(sum(np.prod(w.shape) for w in m.trainable_weights))
    nt = int(sum(np.prod(w.shape) for w in m.non_trainable_weights))
    return {"trainable": tr, "non_trainable": nt, "total": int(m.count_params())}


per_model = {}
for name in models:
    per_model[name] = {
        "all": accuracy(pred[name]), "nonjunk": accuracy(pred[name], clean), "junk": accuracy(pred[name], ~clean),
        "params_actual_unfolded": param_counts(models[name]),
    }
per_model["incumbent"].update({
    "run_id": inc_row["run_id"], "epochs_run": inc_row["epochs_run"], "n_train": inc_row["n_train"],
    "n_train_junk_removed": inc_row["n_train_junk_removed"], "train_seconds": inc_row["train_seconds"],
    "runner_logged_val_acc_all": inc_row["val"]["acc_all"],
    "label_disagreements_vs_runner_val_pred": int((stored != pred["incumbent"]).sum()),
    "inference": "spectrum -> CNN (p1.predict.predict_proba)"})
for name in WIDTHS:
    h = histories[name]
    per_model[name].update({
        "width": h["width"], "epochs_run": len(h["history"]["loss"]), "n_train": h["n_train"],
        "train_seconds": h["train_seconds"], "final_train_acc": h["history"]["accuracy"][-1],
        "inference": "3 fresh phase-retrieval views (seeds 0, 1, 2, shared_starts) -> source CNN, mean probabilities",
        "secondary_single_ordinary_retrieval": accuracy(pred_ordinary[name]),
        "secondary_single_ordinary_retrieval_nonjunk": accuracy(pred_ordinary[name], clean)})

previous = json.loads(Path("results/multiview-sources-validation.json").read_text())["per_family"]
original_split_context = {
    "note": "original split ce1ae4ceb3b1, its own validation images (different from these), seed 19 models, "
            "from results/multiview-sources-validation.json",
    "incumbent_acc_all": previous["w32"]["19"]["incumbent_same_seed"]["acc_all"],
    "w32_three_view_acc_all": previous["w32"]["19"]["three_view"]["acc_all"],
    "w32_minus_incumbent_net": previous["w32"]["19"]["three_view"]["net"],
    "w32_minus_incumbent_mcnemar_p": previous["w32"]["19"]["three_view"]["mcnemar_p"],
    "w16_three_view_acc_all": previous["w16"]["19"]["three_view"]["acc_all"],
    "w16_minus_incumbent_net": previous["w16"]["19"]["three_view"]["net"],
    "w16_minus_incumbent_mcnemar_p": previous["w16"]["19"]["three_view"]["mcnemar_p"],
}

junk_meta = json.loads((OUT / "junk.json").read_text())
class_counts = {c: int((letters[new.val] == c).sum()) for c in CLASSES}
result = {
    "experiment": "alternate development split (one training seed); not independent data",
    "split": {
        "old_fingerprint": OLD_FINGERPRINT, "new_fingerprint": new.fingerprint(),
        "rule": "new val = sorted(train_test_split(old.train, test_size=4500, stratify=letters[old.train], "
                "random_state=73)[1]); new train = sorted((old.train - new val) + old.val); test = old test",
        "n_train": int(len(new.train)), "n_val": int(len(new.val)), "n_test_untouched": int(len(new.test)),
        "new_val_from_old_train": int(np.isin(new.val, old.train).sum()),
        "new_val_overlap_old_val": int(np.isin(new.val, old.val).sum()),
        "new_val_overlap_test": int(np.isin(new.val, old.test).sum()),
        "new_train_from_old_train": int(np.isin(new.train, old.train).sum()),
        "new_train_from_old_val": int(np.isin(new.train, old.val).sum()),
        "new_train_overlap_test": int(np.isin(new.train, old.test).sum()),
        "sha256_16": {"train": digest(new.train), "val": digest(new.val), "test": digest(new.test),
                      "old_train": digest(old.train), "old_val": digest(old.val)},
        "new_val_class_counts": class_counts,
        "test_use": "none: not fitted, predicted, tuned or scored (junk detector does not score it either)",
    },
    "junk": {"refit_on": "new training images only (PCA, k-means, evenness, logistic regression), seed 19",
             "threshold": JUNK_THRESHOLD, "n_train_removed": junk_meta["n_train_flagged"],
             "n_val_flagged": int((~clean).sum()), "n_val_nonjunk": int(clean.sum())},
    "sources": {"training": "old ordinary cached reconstructions reassembled by original index (label-free)",
                "evaluation": "3 fresh views of the new validation spectra, seeds 0, 1, 2, shared by both widths",
                "view_round_trip_error_median": np.median(views["error"], axis=1).tolist(),
                "view_untrusted_share": (views["error"] > MAX_ROUND_TRIP).mean(axis=1).tolist()},
    "protocol": "fresh initialisation, seed 19, 100-epoch cosine from 1e-3 to 0, AdamW wd 1e-4, label smoothing "
                "0.05, batch 128, final weights kept, junk-cleaned new training set, source redraw augmentation",
    "per_model": per_model,
    "comparisons": comparisons,
    "original_split_context": original_split_context,
    "params_note": "actual Keras parameter counts of the saved models (no BatchNorm folding); non-trainable = "
                   "BatchNorm moving statistics (+ the two frozen 32x32 permutation matrices in the source CNNs)",
    "outputs": {"runs": str(OUT), "code": "scripts/run_alternate_split.py"},
    "env": environment_info(),
}
RESULT.write_text(json.dumps(result, indent=2, default=str) + "\n")
print(f"wrote {RESULT}")
