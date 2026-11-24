"""Check that the reduced notebook's Cell 1 matches src/p1 for the final model, without training it.

    CUDA_VISIBLE_DEVICES=0 python3 scripts/check_cell1_equivalence.py --sources-cache PATH

Cell 1's definitions (its code up to the "# ---- Run ----" line) are executed beside the p1 package, and each part of
the final path is compared on the same inputs:
1. split: indices and fingerprint (ce1ae4ceb3b1);
2. junk detector: out-of-fold training scores, kept / dropped counts (18,785 / 2,215) and validation flags, also
   against the cached flags the experiments used;
3. phase retrieval: the same 512 training images through both codes, and Cell 1's retrieval of the whole training
   part (about 5 min on one GPU) against --sources-cache, the cached sources the frozen run trained from;
4. augmentation: the first batches of epochs 1 and 2 from Cell 1's source_dataset and p1's training_dataset;
5. model: layer configs against p1 and the frozen .keras file, trainable parameters (157,609) and the initial
   weights under seed 19;
6. optimizer and schedule: AdamW settings (all but the auto-generated name), weight-decay exclusions, cosine steps
   (14,700 = 100 x 147);
7. predict_fn: Cell 1's function on the frozen model gives the validation predictions the run logged.
The hold-out test part is never predicted, scored or read out.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
NOTEBOOK = REPO / "submission" / "s4043097_project1_reduced_notebook.ipynb"
RUN_ID = "20261120-172448_cnn_base_7abc102c"
MARKER = "# ---- Run ----"


def cell1_definitions():
    import nbformat

    nb = nbformat.read(NOTEBOOK, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"][0]
    if MARKER not in code:
        sys.exit(f"Cell 1 has no {MARKER!r} line")
    import linecache

    source = code.split(MARKER)[0]
    # Register the text as IPython does for a cell, so tracebacks and AutoGraph can read it.
    linecache.cache["<cell1>"] = (len(source), None, source.splitlines(True), "<cell1>")
    namespace = {"__name__": "cell1"}
    exec(compile(source, "<cell1>", "exec"), namespace)
    return namespace


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.shape == b.shape and np.array_equal(a, b))


def layer_signature(model):
    """Layer classes and configs without the auto-generated names."""
    out = []
    for layer in model.layers:
        config = {k: v for k, v in layer.get_config().items() if k != "name"}
        out.append((type(layer).__name__, json.dumps(config, sort_keys=True, default=str)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources-cache", type=Path, required=True,
                        help="cached training sources (p1.phase) of the frozen run, to compare against")
    parser.add_argument("--junk-cache", type=Path,
                        default=Path.home() / "Coding/Deep_Learning_2026C_Project1/cache/junk_ce1ae4ceb3b1_s19_50_30_0.97_5.npz")
    parser.add_argument("--runs", type=Path, default=Path.home() / "Coding/Deep_Learning_2026C_Project1/runs")
    args = parser.parse_args()

    global np
    import keras
    import numpy as np
    import tensorflow as tf

    from p1 import augment as p_augment
    from p1 import phase as p_phase
    from p1.data import load_data, make_split
    from p1.junk import JUNK_PARAMS, fit_junk_detector
    from p1.models import build_model
    from p1.train import compile_model

    c = cell1_definitions()
    report = {}

    # 1. split
    X, letters = load_data(REPO / "student_dataset.npz")
    ref = make_split(letters)
    train, val, test = c["make_split"](letters)
    report["split"] = {"fingerprint": c["split_fingerprint"](train, val, test), "p1": ref.fingerprint(),
                       "indices_equal": same(train, ref.train) and same(val, ref.val) and same(test, ref.test)}
    del test

    # 2. junk detector (fitted on the training part only; validation only scored)
    oof_c, score_c = c["fit_junk_detector"](X[train], letters[train], c["SEED"], **c["JUNK_PARAMS"])
    oof_p, detector = fit_junk_detector(X[train], letters[train], ref.seed, **JUNK_PARAMS)
    clean = train[oof_c <= c["JUNK_THRESHOLD"]]
    with np.load(args.junk_cache) as cached:
        cached_train, cached_val = cached["train"], cached["val"]
    val_c, val_p = score_c(X[val]), detector.score(X[val])
    # scikit-learn's threaded k-means and BLAS can differ in the last bits between fits; flags are what matter.
    report["junk"] = {
        "oof_scores_max_abs_diff": float(np.abs(oof_c - oof_p).max()), "train_flags_equal_p1": same(oof_c > 0.5, oof_p > 0.5),
        "kept": int(len(clean)), "dropped": int(len(train) - len(clean)),
        "train_flags_equal_cache": same(oof_c > 0.5, cached_train > 0.5),
        "val_scores_max_abs_diff": float(np.abs(val_c - val_p).max()), "val_flags_equal_p1": same(val_c > 0.5, val_p > 0.5),
        "nearest_score_to_threshold": float(min(np.abs(oof_c - 0.5).min(), np.abs(val_c - 0.5).min())),
        "val_flags_equal_cache": same(score_c(X[val]) > 0.5, cached_val > 0.5),
        "val_flagged": int((score_c(X[val]) > 0.5).sum())}

    # 3. phase retrieval on a sample: both codes, same images, same chunk
    sample = X[train[:512]]
    kwargs = {k: v for k, v in p_phase.PHASE_PARAMS.items() if k not in ("coarse", "refine")}
    t0 = time.perf_counter()
    src_c, err_c = c["retrieve_sources"](sample, **c["PHASE_SEARCH"], **c["PHASE_PARAMS"])
    sample_seconds = time.perf_counter() - t0
    src_p, _, err_p = p_phase.retrieve_sources(sample, coarse=p_phase.PHASE_PARAMS["coarse"],
                                               refine=p_phase.PHASE_PARAMS["refine"], **kwargs)
    report["phase_sample"] = {"n": len(sample), "sources_equal": same(c["centre"](src_c), p_phase.centre(src_p)),
                              "errors_equal": same(err_c, err_p), "max_abs_diff": float(np.abs(src_c - src_p).max()),
                              "median_error": float(np.median(err_c)), "seconds": round(sample_seconds, 1)}

    # Cell 1's retrieval of the whole training part against the cache the frozen run trained from
    t0 = time.perf_counter()
    full, full_err = c["retrieve_sources"](X[train], **c["PHASE_SEARCH"], **c["PHASE_PARAMS"])
    full = c["centre"](full)
    seconds = time.perf_counter() - t0
    with np.load(args.sources_cache) as cached:
        cached_src, cached_err = cached["sources"], cached["error"]
    trusted_c, trusted_cached = full_err <= c["MAX_ROUND_TRIP"], cached_err <= p_phase.MAX_ROUND_TRIP
    report["phase_full_vs_cache"] = {
        "cache": args.sources_cache.name, "n": int(len(full)), "seconds": round(seconds, 1),
        "sources_equal": same(full, cached_src), "errors_equal": same(full_err, cached_err),
        "images_differing": int((np.abs(full - cached_src).reshape(len(full), -1).max(axis=1) > 0).sum()),
        "max_abs_diff": float(np.abs(full - cached_src).max()),
        "trusted_equal": same(trusted_c, trusted_cached), "trusted_share": float(trusted_c.mean())}
    sources_all, trusted_all = cached_src, trusted_cached

    # 4. augmentation stream: same inputs, first batches of epochs 1 and 2
    rows = np.searchsorted(train, clean)
    y_cat = keras.utils.to_categorical(np.searchsorted(c["CLASSES"], letters[clean]), 9)
    steps = math.ceil(len(clean) / 128)
    take = [0, 1, steps]  # epoch 1 batches 1-2, epoch 2 batch 1
    ds_c = c["source_dataset"](X[clean], y_cat, c["AUGMENT"], 128, c["SEED"], sources_all[rows], trusted_all[rows])
    ds_p = p_augment.training_dataset(X[clean], y_cat, c["AUGMENT"], 128, 19, 9,
                                      {"sources": sources_all[rows], "trusted": trusted_all[rows]})
    got_c = [b for i, b in zip(range(steps + 1), ds_c.as_numpy_iterator()) if i in take]
    got_p = [b for i, b in zip(range(steps + 1), ds_p.as_numpy_iterator()) if i in take]
    report["augment"] = {"batches_compared": take,
                         "images_equal": all(same(a[0], b[0]) for a, b in zip(got_c, got_p)),
                         "targets_equal": all(same(a[1], b[1]) for a, b in zip(got_c, got_p))}

    # 5. model
    frozen = keras.models.load_model(REPO / "exports" / "s4043097_project1_model.keras", compile=False)
    keras.backend.clear_session()
    keras.utils.set_random_seed(19)
    model_c = c["cnn_base"](width=32)
    keras.backend.clear_session()
    keras.utils.set_random_seed(19)
    model_p = build_model("cnn_base", width=32)
    trainable = sum(int(np.prod(w.shape)) for w in model_c.trainable_weights)
    report["model"] = {"name": model_c.name, "trainable": trainable, "total": int(model_c.count_params()),
                       "layers_equal_p1": layer_signature(model_c) == layer_signature(model_p),
                       "layers_equal_frozen": layer_signature(model_c) == layer_signature(frozen),
                       "initial_weights_equal_p1": all(same(a, b) for a, b in zip(model_c.get_weights(),
                                                                                    model_p.get_weights()))}
    lines = []
    model_c.summary(print_fn=lambda s, **_: lines.append(s))
    report["model"]["summary"] = "\n".join(lines)

    # 6. optimizer and schedule
    schedule = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=100 * steps, alpha=0.0)
    c["compile_model"](model_c, schedule, c["WEIGHT_DECAY"], c["LABEL_SMOOTHING"])
    compile_model(model_p, keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=100 * steps, alpha=0.0),
                  1e-4, 0.05)
    opt_c, opt_p = ({k: v for k, v in m.optimizer.get_config().items() if k != "name"} for m in (model_c, model_p))
    excluded = [v.path for v in model_c.trainable_weights if model_c.optimizer._use_weight_decay(v) is False]
    report["optimizer"] = {"config_equal": json.dumps(opt_c, sort_keys=True, default=str) == json.dumps(opt_p, sort_keys=True, default=str),
                           "loss_equal": model_c.loss.get_config() == model_p.loss.get_config(),
                           "decay_steps": 100 * steps, "weight_decay": opt_c["weight_decay"],
                           "no_decay_on": sorted({p.split("/")[-1] for p in excluded})}

    # 7. predict_fn on the frozen model, validation part only
    c["model"] = frozen
    letters_pred = c["predict_fn"](X[val])
    logged = c["CLASSES"][np.load(args.runs / RUN_ID / "val_pred.npy")]
    report["predict_fn"] = {"val_correct": int((letters_pred == letters[val]).sum()), "n_val": int(len(val)),
                            "disagree_with_logged": int((letters_pred != logged).sum()),
                            "dtype": str(letters_pred.dtype), "empty": list(c["predict_fn"](X[:0]).shape)}

    summary = report["model"].pop("summary")
    print(json.dumps(report, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
