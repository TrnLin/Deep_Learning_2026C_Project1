"""Parameter-efficient inference packaging of the trained width-16/32 source classifiers. No training.

    PYTHONPATH=src python3 scripts/export_source_inference_min.py

CPU only (CUDA_VISIBLE_DEVICES=""), TensorFlow limited to 4 intra-op threads and 1 inter-op thread. Uses only cached
validation sources of split ce1ae4ceb3b1 (no new phase retrieval; the hold-out test part is never read):
* the 4,500 ordinary cached sources (p1.phase.sources_for_part(..., "val"), cache hit required), and
* the three fixed views of runs/multiview/val-views-seeds-0-1-2.npz, probabilities averaged with equal weight.

What changes against the trained files (runs/source_cnn*/seed-<s>.keras), inference only:
1. The 180-degree turn out[i, j] = x[-i % 32, -j % 32] was two frozen 32x32 permutation matrices (2 x 1,024 stored
   values). It is now keras.ops.flip then keras.ops.roll(+1) on each axis: built-in ops, no stored values, saved as
   functional-graph operations and reloadable with safe_mode=True.
2. The shared trunk's Conv2D -> BatchNormalization -> ReLU blocks are folded into Conv2D(bias, relu) with fold()
   from scripts/benchmark_fused_inference.py, once per trained model; the one folded trunk serves both orientations.
3. The standardising LayerNormalization (no weights), Average and the original softmax Dense weights are reused as
   they are. Dropout is the identity at inference and is dropped.

Exports: exports/source_w16_min.keras (w16 seed 19), exports/source_w16_pair_min.keras (w16 seeds 19 + 20,
equal-weight mean of the two members' probabilities as in exports/source_w16_seed19_20.keras) and
exports/source_w32_min.keras (w32 seed 19). Every seed present is checked folded vs original.
Writes results/source-inference-exports.json. The original files are only read (sha256 checked before and after).
"""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["KERAS_BACKEND"] = "tensorflow"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    for var in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[var] = "4"
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import tensorflow as tf  # noqa: E402

if __name__ == "__main__":
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import layers, ops  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_fused_inference import fold  # noqa: E402

from p1.config import CLASSES, cache_dir, find_root  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.phase import PHASE_PARAMS  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

SPLIT = "ce1ae4ceb3b1"
SEEDS = (19, 20, 21)
FAMILIES = {"w16": "runs/source_cnn_w16", "w32": "runs/source_cnn"}
INCUMBENT = "exports/s4043097_project1_model.keras"
ORIGINAL_EXPORTS = ("exports/source_w16_seed19_20.keras", "exports/source_cnn_w32_seed19.keras",
                    "exports/source_cnn_lowrank_r32_seed19.keras", INCUMBENT)
VIEWS = "runs/multiview/val-views-seeds-0-1-2.npz"
NEAR_TIE = 1e-3  # top-2 probability margin below which an argmax flip from float rounding is plausible


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count(weights):
    return int(sum(np.prod(w.shape) for w in weights))


def params(model):
    return {"total": int(model.count_params()), "trainable": count(model.trainable_weights),
            "non_trainable": count(model.non_trainable_weights)}


def turn_180(x):
    """out[i, j] = x[-i % 32, -j % 32]: reverse then roll by one on each spatial axis. No stored values."""
    x = ops.roll(ops.flip(x, axis=1), 1, axis=1)
    return ops.roll(ops.flip(x, axis=2), 1, axis=2)


def check_original(model):
    names = [type(l).__name__ for l in model.layers]
    assert names == ["InputLayer", "LayerNormalization", "Dense", "Permute", "Dense", "Permute", "Functional",
                     "Average", "Dropout", "Dense"], names
    perm = np.zeros((32, 32), np.float32)
    perm[(-np.arange(32)) % 32, np.arange(32)] = 1.0
    for name in ("turn_cols", "turn_rows"):
        assert np.array_equal(model.get_layer(name).kernel.numpy(), perm), name


def standardiser(model, name="standardise"):
    """A clone of the original weightless LayerNormalization (same config)."""
    layer = model.get_layer("standardise")
    assert not layer.weights
    return layers.LayerNormalization.from_config({**layer.get_config(), "name": name})


def head(model, name):
    """The trained trunk folded once, and a clone of the trained softmax Dense."""
    check_original(model)
    trunk, n_folded = fold(model.get_layer("shared_trunk"))
    assert n_folded == 5, n_folded
    trunk.name = f"{name}_trunk_folded"
    dense = model.layers[-1]
    clone = layers.Dense.from_config({**dense.get_config(), "name": f"{name}_softmax"})
    return trunk, clone, dense.get_weights()


def build_min(models, name):
    """Centred source (N, 32, 32) -> probabilities; with several models the equal-weight mean of theirs."""
    inputs = keras.Input((32, 32), name="source")
    x = standardiser(models[0])(inputs)
    t = turn_180(x)
    outs = []
    for k, model in enumerate(models):
        trunk, dense, w = head(model, f"m{k}")
        features = layers.Average(name=f"m{k}_orientations")([trunk(x), trunk(t)])
        outs.append(dense(features))
        dense.set_weights(w)
    out = outs[0] if len(outs) == 1 else layers.Average(name="members")(outs)
    return keras.Model(inputs, out, name=name)


def views_proba(model, views):
    return np.mean([predict_proba(model, v) for v in views], axis=0)


def compare(p_ref, p_new, truth):
    a, b = p_ref.argmax(1), p_new.argmax(1)
    top2 = np.sort(p_ref, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    dis = np.flatnonzero(a != b)
    return {
        "label_disagreements": int(len(dis)),
        "disagreement_details": [{"index": int(i), "original": CLASSES[a[i]], "min": CLASSES[b[i]],
                                  "original_top2_margin": float(margin[i])} for i in dis],
        "correct_original": int((a == truth).sum()), "correct_min": int((b == truth).sum()),
        "acc_original": float((a == truth).mean()), "acc_min": float((b == truth).mean()),
        "max_abs_prob_diff": float(np.abs(p_ref - p_new).max()),
        "min_top2_margin_original": float(margin.min()),
        "n_near_ties_original": int((margin < NEAR_TIE).sum()),
    }


def evaluate(ref, new, data, truth):
    return {name: compare(views_proba(ref, v) if v.ndim == 4 else predict_proba(ref, v),
                          views_proba(new, v) if v.ndim == 4 else predict_proba(new, v), truth)
            for name, v in data.items()}


def main():
    assert not tf.config.list_physical_devices("GPU"), "GPU visible; this script is CPU only"
    repo = find_root()
    os.chdir(repo)
    watched = sorted({*ORIGINAL_EXPORTS, *(str(p) for f in FAMILIES.values() for p in Path(f).glob("seed-*.keras"))})
    before = {p: sha(p) for p in watched}

    _, letters = load_data(repo / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == SPLIT, split.fingerprint()
    truth = encode_labels(letters)[split.val]
    settings = "_".join(str(v).replace(" ", "") for v in PHASE_PARAMS.values())
    cached = cache_dir() / f"sources_val_{SPLIT}_{settings}.npz"
    assert cached.exists(), f"no cached validation sources at {cached}; refusing to run a new retrieval"
    with np.load(cached) as c:
        ordinary = c["sources"]
    with np.load(VIEWS) as v:
        assert list(v["seeds"]) == [0, 1, 2]
        views = v["sources"]
    assert ordinary.shape == (len(truth), 32, 32) and views.shape == (3, len(truth), 32, 32)
    data = {"ordinary_sources": ordinary, "three_views_averaged": views}

    record = {"purpose": __doc__.splitlines()[0], "split": SPLIT, "n_val": int(len(truth)),
              "data": {"ordinary_sources": str(cached.relative_to(repo)), "three_views": VIEWS,
                       "note": "cached sources only, no new retrieval; validation part only, test never read"},
              "changes": ["180-degree turn: keras.ops flip + roll(1) per axis instead of two frozen 32x32 "
                          "permutation Dense layers (2,048 stored values removed)",
                          "Conv2D+BatchNorm+ReLU folded into Conv2D(bias, relu) via "
                          "scripts/benchmark_fused_inference.py fold(), one folded trunk per model shared by "
                          "both orientations", "Dropout dropped (identity at inference)",
                          "standardising LayerNormalization (no weights) and softmax Dense weights reused"],
              "near_tie_threshold": NEAR_TIE, "per_seed": {}, "exports": {}}

    originals = {}
    for fam, folder in FAMILIES.items():
        record["per_seed"][fam] = {}
        for s in SEEDS:
            path = Path(folder) / f"seed-{s}.keras"
            if not path.exists():
                record["per_seed"][fam][str(s)] = {"status": "missing", "file": str(path)}
                print(f"{fam} seed {s}: missing ({path})", flush=True)
                continue
            orig = keras.models.load_model(path, compile=False)
            originals[(fam, s)] = orig
            mini = build_min([orig], f"source_{fam}_seed{s}_min")
            entry = {"status": "checked", "file": str(path), "sha256": before[str(path)],
                     "params_original": params(orig), "params_min": params(mini),
                     **evaluate(orig, mini, data, truth)}
            record["per_seed"][fam][str(s)] = entry
            print(f"{fam} seed {s}: params {entry['params_original']['total']} -> {entry['params_min']['total']}; "
                  + "; ".join(f"{k}: dis {entry[k]['label_disagreements']}, acc {entry[k]['acc_original']:.4%} -> "
                              f"{entry[k]['acc_min']:.4%}, max|dp| {entry[k]['max_abs_prob_diff']:.2e}"
                              for k in data), flush=True)

    # ---- exports: build, save, reload with safe_mode=True, compare reload against the trained original --------
    pair_ref = keras.models.load_model("exports/source_w16_seed19_20.keras", compile=False)
    jobs = {"source_w16_min.keras": ([("w16", 19)], originals[("w16", 19)]),
            "source_w16_pair_min.keras": ([("w16", 19), ("w16", 20)], pair_ref),
            "source_w32_min.keras": ([("w32", 19)], originals[("w32", 19)])}
    for fname, (members, reference) in jobs.items():
        out = Path("exports") / fname
        model = build_min([originals[m] for m in members], out.stem)
        model.save(out)
        loaded = keras.models.load_model(out, compile=False, safe_mode=True)
        layer_types = sorted({type(l).__name__ for l in loaded._flatten_layers(include_self=False)})
        assert not {"Lambda", "TFOpLambda"} & set(layer_types), layer_types
        assert "BatchNormalization" not in layer_types and "Dropout" not in layer_types, layer_types
        same = all(np.array_equal(predict_proba(model, v[:512] if v.ndim == 3 else v[0, :512]),
                                  predict_proba(loaded, v[:512] if v.ndim == 3 else v[0, :512]))
                   for v in data.values())
        entry = {"file": str(out), "sha256": sha(out), "size_kb": round(out.stat().st_size / 1e3, 1),
                 "members": [f"{f} seed {s}" for f, s in members], "reference": reference.name,
                 "reference_file": ("exports/source_w16_seed19_20.keras" if len(members) > 1
                                    else f"{FAMILIES[members[0][0]]}/seed-{members[0][1]}.keras"),
                 "params": params(loaded), "params_reference": params(reference),
                 "safe_mode_reload": True, "reload_bitwise_equal_to_in_memory_first512": bool(same),
                 "layer_types": layer_types, "optimizer_in_file": getattr(loaded, "optimizer", None) is not None,
                 **evaluate(reference, loaded, data, truth)}
        record["exports"][fname] = entry
        print(f"{fname}: params {entry['params']} (reference {entry['params_reference']['total']}); "
              + "; ".join(f"{k}: dis {entry[k]['label_disagreements']}, acc {entry[k]['acc_min']:.4%}"
                          for k in data), flush=True)

    # ---- incumbent context (spectrum CNN on raw validation spectra, same 4,500 images) --------------------------
    X, _ = load_data(repo / "student_dataset.npz")
    inc = keras.models.load_model(INCUMBENT, compile=False)
    inc_ok = predict_proba(inc, X[split.val]).argmax(1) == truth
    w32 = record["exports"]["source_w32_min.keras"]
    record["incumbent"] = {"file": INCUMBENT, "params": params(inc), "correct": int(inc_ok.sum()),
                           "acc": float(inc_ok.mean())}
    record["w32_min_vs_incumbent"] = {
        "params_total_min": w32["params"]["total"], "params_total_incumbent": params(inc)["total"],
        "below_incumbent_total": w32["params"]["total"] < params(inc)["total"],
        "acc_ordinary_min": w32["ordinary_sources"]["acc_min"],
        "acc_three_views_min": w32["three_views_averaged"]["acc_min"], "acc_incumbent": float(inc_ok.mean()),
        "higher_accuracy_ordinary": bool(w32["ordinary_sources"]["acc_min"] > inc_ok.mean()),
        "higher_accuracy_three_views": bool(w32["three_views_averaged"]["acc_min"] > inc_ok.mean()),
        "note": "the source model's accuracy excludes phase-retrieval cost, which adds no parameters"}

    after = {p: sha(p) for p in watched}
    record["originals_intact"] = {"files": watched, "unchanged": bool(before == after)}
    assert before == after, "an original file changed"
    record["environment"] = {"python": platform.python_version(), "keras": keras.__version__,
                             "tensorflow": tf.__version__, "device": "CPU", "intra_op_threads": 4,
                             "inter_op_threads": 1}
    res = Path("results/source-inference-exports.json")
    res.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record["w32_min_vs_incumbent"], indent=1))
    print(f"wrote {res}")


if __name__ == "__main__":
    sys.exit(main())
