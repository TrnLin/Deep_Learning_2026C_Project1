"""Digit classifier on the phase-recovered source images, alone and in an equal-weight ensemble with the incumbent.

Run from the project root with PYTHONPATH=src (one GPU; GPU 1 in the run that wrote the results):

    python3 scripts/evaluate_source_classifier.py train <gpu> <seed>   # 100-epoch cosine, final weights kept
    python3 scripts/evaluate_source_classifier.py evaluate <gpu>       # validation, paired comparison, timings
    python3 scripts/evaluate_source_classifier.py train <gpu> <seed> 16  # compact variant

Idea. Every spectrum is minmax(log1p|FFT(s)|) of a small non-negative digit s (p1.phase). Phase retrieval (HIO)
rebuilds s up to a shift and a 180° turn, so a classifier can read the digit itself. Centring removes the shift;
the 180° turn is removed by construction: one shared CNN trunk sees the source and its 180° turn, the two
flattened 4x4 feature grids are averaged, then dropout and one softmax layer. So p(s) == p(rot180(s)) exactly.

Fixed before any validation result was seen:
* data: the junk-cleaned training split (p1.junk, threshold 0.5; 18,785 images) of the 70/15/15 split
  ce1ae4ceb3b1, their cached centred sources (cache/sources_*); validation sources from cache/sources_val_*.
  The test part is never read.
* model: p1.models.cnn._stages at width 32 (the incumbent's conv stages) as the shared trunk, per-image
  standardisation (LayerNormalization over the 32x32 grid, no learned scale) in front, Flatten head; the
  180° turn is a frozen permutation (Dense + Permute), so the .keras file holds built-in layers only.
* training: the incumbent's protocol: AdamW 1e-3, weight decay 1e-4, label smoothing 0.05, batch 128,
  100-epoch cosine to 0, final weights kept; seeds 19, 20, 21.
* augmentation: the incumbent's source-domain settings (rotate 12, shear 0.2, scale 0.08, aspect 0.08,
  elastic 1; p1.augment.redraw) applied directly to the recovered digit, redrawn afresh every epoch; images
  whose reconstruction is not trusted (round-trip error > p1.phase.MAX_ROUND_TRIP) stay as recovered.
* primary comparison: per seed, source classifier vs the same-seed incumbent (runs/<member>/model.keras),
  paired on the 4,500 validation images; the candidate ensemble is the equal-weight mean of the two
  probability vectors of the same seed. 3-seed averages are reported for context only.
Writes runs/source_cnn/seed-<s>.keras + history, results/source-classifier-validation.json.
"""
import json
import math
import sys
import time
from pathlib import Path

from p1.config import select_gpu

STAGE = sys.argv[1]
if STAGE not in ("train", "evaluate"):
    raise SystemExit("expected train or evaluate")
select_gpu(int(sys.argv[2]))

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, PHASE_PARAMS  # noqa: E402

SOURCE = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
MEMBERS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
           21: "20261120-172956_cnn_base_3b2c2f83"}
SEEDS = (19, 20, 21)
EPOCHS, BATCH, WIDTH = 100, 128, 32
OUT = Path("runs/source_cnn")
RESULT = Path("results/source-classifier-validation.json")


# ---- model ---------------------------------------------------------------------------------------------------
def turn_180(x, name):
    """(N, 32, 32) -> the image turned 180° about pixel (16, 16): out[i, j] = x[-i % 32, -j % 32].

    That is the point a centred source is turned about (p1.phase.centre). Frozen permutation matrices
    applied on each axis (Dense on the last axis, Permute in between), built-in layers only.
    """
    perm = np.zeros((32, 32), np.float32)
    perm[(-np.arange(32)) % 32, np.arange(32)] = 1.0

    def frozen(label):
        return layers.Dense(32, use_bias=False, trainable=False, name=f"{name}_{label}",
                            kernel_initializer=keras.initializers.Constant(perm))

    x = frozen("cols")(x)
    x = layers.Permute((2, 1), name=f"{name}_t1")(x)
    x = frozen("rows")(x)
    return layers.Permute((2, 1), name=f"{name}_t2")(x)


def source_cnn(width=WIDTH, dropout=0.3):
    """Centred source (N, 32, 32) -> 9 class probabilities, invariant to the 180° turn of the source."""
    from p1.models.cnn import _stages

    trunk_in = keras.Input((32, 32))
    trunk_out = layers.Flatten()(_stages(layers.Reshape((32, 32, 1))(trunk_in), width, (2, 2, 1)))
    trunk = keras.Model(trunk_in, trunk_out, name="shared_trunk")
    inputs = keras.Input((32, 32), name="source")
    x = layers.LayerNormalization(axis=(1, 2), center=False, scale=False, epsilon=1e-6, name="standardise")(inputs)
    features = layers.Average(name="orientations")([trunk(x), trunk(turn_180(x, "turn"))])
    outputs = layers.Dense(len(CLASSES), activation="softmax")(layers.Dropout(dropout)(features))
    return keras.Model(inputs, outputs, name=f"source_cnn_w{width}")


# ---- inference path: spectrum -> letters ---------------------------------------------------------------------
from p1.source_predict import spectra_to_sources  # noqa: E402


from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import sources_for_part  # noqa: E402

X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
labels = encode_labels(letters)
junk = junk_scores_for_split(X, letters, split)


# ---- training ------------------------------------------------------------------------------------------------
def source_batches(digits, trusted, y, seed):
    """Endless batches: each epoch, shuffle and redraw every trusted digit on the GPU (p1.augment.redraw)."""
    from p1.augment import redraw

    digits_t = tf.constant(digits, tf.float32)

    @tf.function(jit_compile=True)
    def redraw_chunk(g, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=8)
        return tf.where(use[:, None, None], redraw(g, seeds[:7], SOURCE), g)

    def batches():
        rng = np.random.default_rng(seed)
        epoch = 0
        while True:
            order = rng.permutation(len(digits))
            parts = []
            for i, start in enumerate(range(0, len(order), 2048)):
                rows = order[start:start + 2048]
                parts.append(redraw_chunk(tf.gather(digits_t, rows), tf.constant(trusted[rows]),
                                          tf.constant([seed, epoch * 1000 + i], tf.int64)).numpy())
            x_epoch, y_epoch = np.concatenate(parts), y[order]
            for start in range(0, len(order), BATCH):
                yield x_epoch[start:start + BATCH], y_epoch[start:start + BATCH]
            epoch += 1

    signature = (tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, len(CLASSES)], tf.float32))
    return tf.data.Dataset.from_generator(batches, output_signature=signature).prefetch(4)


if STAGE == "train":
    from p1.locks import EpochGate
    from p1.train import compile_model, set_seeds

    seed = int(sys.argv[3])
    width = int(sys.argv[4]) if len(sys.argv) > 4 else WIDTH
    if width < 1:
        raise ValueError("width must be positive")
    if width != WIDTH:
        OUT = Path(f"runs/source_cnn_w{width}")
    found = sources_for_part(X, split, "train")
    keep = junk["train"] <= JUNK_THRESHOLD
    digits, trusted = found["sources"][keep], found["error"][keep] <= MAX_ROUND_TRIP
    y = keras.utils.to_categorical(labels[split.train][keep], len(CLASSES)).astype(np.float32)
    print(f"seed {seed}: {len(digits)} training digits, {int((~trusted).sum())} untrusted (not augmented)", flush=True)
    set_seeds(seed)
    model = source_cnn(width)
    steps = math.ceil(len(digits) / BATCH)
    compile_model(model, keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=EPOCHS * steps, alpha=0.0),
                  1e-4, label_smoothing=0.05)
    val = sources_for_part(X, split, "val")["sources"]  # curves only; decides nothing (final weights kept)
    val_y = keras.utils.to_categorical(labels[split.val], len(CLASSES))
    t0 = time.perf_counter()
    fit = model.fit(source_batches(digits, trusted, y, seed), steps_per_epoch=steps, epochs=EPOCHS,
                    validation_data=(val, val_y), callbacks=[EpochGate()], verbose=2)
    seconds = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    model.save(OUT / f"seed-{seed}.keras")
    history = {k: [float(v) for v in vals] for k, vals in fit.history.items()}
    (OUT / f"seed-{seed}-history.json").write_text(json.dumps({
        "width": width, "seed": seed, "train_seconds": seconds, "n_train": int(len(digits)), "augment": SOURCE,
        "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "history": history}, indent=1))
    print(f"seed {seed}: trained in {seconds:.0f} s, final train acc {history['accuracy'][-1]:.4f}", flush=True)
    raise SystemExit

# ---- evaluation ----------------------------------------------------------------------------------------------
from p1.locks import timing_exclusive  # noqa: E402
from p1.measure import count_macs, environment_info  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

images, truth = X[split.val], labels[split.val]
clean = junk["val"] <= JUNK_THRESHOLD
val_found = sources_for_part(X, split, "val")
val_sources = val_found["sources"]
trusted_val = val_found["error"] <= MAX_ROUND_TRIP


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b and c."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score(pred, reference=None):
    ok = pred == truth
    out = {"correct": int(ok.sum()), "acc_all": float(ok.mean()), "acc_nonjunk": float(ok[clean].mean()),
           "acc_junk": float(ok[~clean].mean()), "acc_trusted": float(ok[trusted_val].mean())}
    if reference is not None:
        ref_ok = reference == truth
        fixed, lost = int((ok & ~ref_ok).sum()), int((~ok & ref_ok).sum())
        out.update({"fixed_vs_incumbent": fixed, "lost_vs_incumbent": lost, "net_vs_incumbent": fixed - lost,
                    "mcnemar_p": mcnemar_p(fixed, lost),
                    "nonjunk_fixed": int((ok & ~ref_ok & clean).sum()),
                    "nonjunk_lost": int((~ok & ref_ok & clean).sum())})
    return out


incumbent, source, results = {}, {}, {"per_seed": {}}
for s in SEEDS:
    run = Path("runs") / MEMBERS[s]
    model = keras.models.load_model(run / "model.keras", compile=False)
    incumbent[s] = predict_proba(model, images)
    stored = np.load(run / "val_pred.npy")
    # A few near ties can change with device or batch size. Compare both candidates on this device.
    reload_disagreements = int((incumbent[s].argmax(1) != stored).sum())
    source[s] = predict_proba(keras.models.load_model(OUT / f"seed-{s}.keras", compile=False), val_sources)
    np.savez_compressed(OUT / f"validation-probs-{s}.npz", spectrum=incumbent[s], source=source[s])
    ref = incumbent[s].argmax(1)
    results["per_seed"][s] = {
        "incumbent": score(ref),
        "incumbent_vs_logged_label_disagreements": reload_disagreements,
        "source_cnn": score(source[s].argmax(1), ref),
        "ensemble_equal_weight": score((0.5 * (source[s] + incumbent[s])).argmax(1), ref),
        "source_vs_incumbent_agreement": float((source[s].argmax(1) == ref).mean()),
    }
    r = results["per_seed"][s]
    print(f"seed {s}: incumbent {r['incumbent']['acc_all']:.2%}  source {r['source_cnn']['acc_all']:.2%} "
          f"(net {r['source_cnn']['net_vs_incumbent']:+d})  ensemble {r['ensemble_equal_weight']['acc_all']:.2%} "
          f"(fixed {r['ensemble_equal_weight']['fixed_vs_incumbent']}, lost {r['ensemble_equal_weight']['lost_vs_incumbent']}, "
          f"p {r['ensemble_equal_weight']['mcnemar_p']:.3g})", flush=True)

summary = {}
for name in ("incumbent", "source_cnn", "ensemble_equal_weight"):
    accs = np.array([results["per_seed"][s][name]["acc_all"] for s in SEEDS])
    nonjunk = np.array([results["per_seed"][s][name]["acc_nonjunk"] for s in SEEDS])
    summary[name] = {"acc_all_mean": float(accs.mean()), "acc_all_sd": float(accs.std(ddof=1)),
                     "acc_nonjunk_mean": float(nonjunk.mean())}
    if name != "incumbent":
        diffs = accs - np.array([results["per_seed"][s]["incumbent"]["acc_all"] for s in SEEDS])
        summary[name]["paired_diff_mean_points"] = float(100 * diffs.mean())
        summary[name]["paired_diff_points_per_seed"] = [float(100 * d) for d in diffs]
results["summary_over_seeds"] = summary
three_inc = np.mean(list(incumbent.values()), axis=0)
three_src = np.mean(list(source.values()), axis=0)
results["context_three_seed_averages"] = {
    "incumbent_3": score(three_inc.argmax(1)),
    "source_3": score(three_src.argmax(1), three_inc.argmax(1)),
    "incumbent_3_plus_source_3_equal": score((0.5 * (three_inc + three_src)).argmax(1), three_inc.argmax(1)),
}
for name, v in results["context_three_seed_averages"].items():
    print(f"context {name}: {v['acc_all']:.2%} non-junk {v['acc_nonjunk']:.2%}", flush=True)

# ---- inference path check + cost ----------------------------------------------------------------------------
s19_source = keras.models.load_model(OUT / "seed-19.keras", compile=False)
s19_spectrum = keras.models.load_model(Path("runs") / MEMBERS[19] / "model.keras", compile=False)
s19_source.save("exports/source_cnn_w32_seed19.keras")
with timing_exclusive():
    t0 = time.perf_counter()
    fresh, fresh_error = spectra_to_sources(images)
    retrieval_s = time.perf_counter() - t0
    p_src = predict_proba(s19_source, fresh)
    pred_src = np.asarray(CLASSES)[p_src.argmax(1)]
    path_src_s = time.perf_counter() - t0
    p_ens = 0.5 * (p_src + predict_proba(s19_spectrum, images))
    pred_ens = np.asarray(CLASSES)[p_ens.argmax(1)]
    path_ens_s = time.perf_counter() - t0
    from p1.measure import time_inference
    from p1.predict import make_predict_fn
    spectrum_only = time_inference(make_predict_fn(s19_spectrum), images)
    classifier_only = time_inference(make_predict_fn(s19_source), val_sources)
cached_pred_src = np.asarray(CLASSES)[source[19].argmax(1)]
cached_pred_ens = np.asarray(CLASSES)[(0.5 * (source[19] + incumbent[19])).argmax(1)]
path = {
    "check": "seed 19: fresh phase retrieval of the 4,500 validation spectra vs the cached sources used above",
    "max_abs_source_diff": float(np.abs(fresh - val_sources).max()),
    "max_round_trip_error_diff": float(np.abs(fresh_error - val_found["error"]).max()),
    "label_disagreements_source": int((pred_src != cached_pred_src).sum()),
    "label_disagreements_ensemble": int((pred_ens != cached_pred_ens).sum()),
    "path_acc_source": float((pred_src == np.asarray(CLASSES)[truth]).mean()),
    "path_acc_ensemble": float((pred_ens == np.asarray(CLASSES)[truth]).mean()),
    "timing_protocol": "Single cold run: one reconstruction of raw images, then source CNN, then spectrum CNN for the blend. Times are cumulative.",
    "gpu_retrieval_seconds_4500": retrieval_s,
    "gpu_full_path_seconds_4500_source": path_src_s,
    "gpu_full_path_seconds_4500_ensemble": path_ens_s,
    "gpu_spectrum_cnn_only": spectrum_only,
    "gpu_source_classifier_forward_only": classifier_only,
    "retrieval_work": f"{round((PHASE_PARAMS['coarse'][1]-PHASE_PARAMS['coarse'][0]) / PHASE_PARAMS['coarse'][2]) + 1} coarse + "
                      f"{2 * len(PHASE_PARAMS['refine'])} refine log ranges x {PHASE_PARAMS['restarts']} restarts x "
                      f"{PHASE_PARAMS['n_hio'] + PHASE_PARAMS['n_er']} iterations (2 FFTs each) per image",
}
print(json.dumps({k: v for k, v in path.items() if not isinstance(v, dict)}, indent=1), flush=True)
results["inference_path"] = path

results["model"] = {
    "params_total_source_cnn": int(s19_source.count_params()),
    "params_total_incumbent": int(s19_spectrum.count_params()),
    "params_trainable_source_cnn": int(sum(np.prod(w.shape) for w in s19_source.trainable_weights)),
    "params_trainable_incumbent": int(sum(np.prod(w.shape) for w in s19_spectrum.trainable_weights)),
    "params_trainable_ensemble": int(sum(np.prod(w.shape) for w in s19_source.trainable_weights))
                                 + int(sum(np.prod(w.shape) for w in s19_spectrum.trainable_weights)),
    # Count the shared trunk twice and the two 32x32 matrix permutations along their 32 rows.
    "macs_source_cnn": int(2 * count_macs(s19_source.get_layer("shared_trunk"))
                           + np.prod(s19_source.layers[-1].kernel.shape) + 2 * 32**3),
    "macs_incumbent": int(count_macs(s19_spectrum)),
}
histories = {s: json.loads((OUT / f"seed-{s}-history.json").read_text()) for s in SEEDS}
assert all(len(h["history"]["loss"]) == EPOCHS for h in histories.values())
results["training"] = {s: {"epochs_run": len(h["history"]["loss"]), "train_seconds": h["train_seconds"], "n_train": h["n_train"],
                           "final_train_acc": h["history"]["accuracy"][-1],
                           "final_val_acc_curve_only": h["history"]["val_accuracy"][-1]} for s, h in histories.items()}
results.update({"split": split.fingerprint(), "n_val": int(len(truth)), "n_val_nonjunk": int(clean.sum()),
                "n_val_untrusted_sources": int((~trusted_val).sum()), "members": MEMBERS, "augment": SOURCE,
                "protocol": "100-epoch cosine, AdamW 1e-3, wd 1e-4, label smoothing 0.05, batch 128, final weights, "
                            "junk-cleaned train split; test part never read",
                "candidate": "equal-weight mean of source_cnn and same-seed incumbent probabilities (prespecified)",
                "env": environment_info()})
RESULT.write_text(json.dumps(results, indent=2, default=str) + "\n")
print(f"wrote {RESULT}")
