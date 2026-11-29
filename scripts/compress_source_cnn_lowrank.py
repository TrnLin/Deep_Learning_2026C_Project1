"""Compress the width-32 source classifier below 100k stored parameters with no training (low-rank, output PCA).

Run from the project root, CPU only (no GPU is made visible; thread counts are fixed below):

    PYTHONPATH=src .venv/bin/python3 scripts/compress_source_cnn_lowrank.py 19 20 21

Input: runs/source_cnn/seed-<s>.keras (scripts/evaluate_source_classifier.py: 100-epoch cosine, final weights).
Those files are only read. Output: runs/source_cnn_lowrank/seed-<s>.keras for every seed given,
exports/source_cnn_lowrank_r32_seed19.keras (a copy of seed 19), results/source-cnn-lowrank-validation.json.

Method, all fixed before any validation number was seen (one setting, no sweep):
* The two largest convolutions of the shared trunk, 3x3 64->64 (36,864 weights) and 3x3 64->128 (73,728),
  each followed by BatchNormalization and ReLU, become a 3x3 conv to RANK=32 channels (no bias) and a 1x1
  conv back to the original width (with bias), then the same ReLU. Every other layer keeps its weights.
* BatchNorm (inference statistics) is folded into the conv first: z = (a * W) * x + b with
  a = gamma / sqrt(var + eps), b = beta - a * mean. So the stored model has no BatchNorm for these blocks.
* Output PCA on calibration data: Z = the folded pre-ReLU outputs at every position, m = mean of Z,
  U = top-RANK eigenvectors of the covariance of Z (closed-form, numpy eigh, float64). Then
  Z ~ m + U U^T (Z - m) = U ((U^T a W) * x) + (m + U U^T (b - m)): 3x3 kernel U^T a W, 1x1 kernel U,
  1x1 bias m + U U^T (b - m). Exact at full rank (checked below on the calibration images).
* Calibration: CALIB_N=2048 junk-cleaned TRAINING sources (p1.junk threshold 0.5), drawn once with
  numpy default_rng(CALIB_SEED=0) from the cached centred sources, not augmented. Each enters the trunk
  twice, as the model does: standardised, and standardised then turned 180 degrees. Sequential: the second
  block's PCA uses activations of the already compressed first block. Validation and test are never used
  for calibration; the test part is never read.
* Architecture kept: per-image standardisation, the frozen 180-degree permutation, ONE shared trunk applied
  to both orientations and averaged (so p(s) == p(rot180(s)) still holds exactly), dropout, softmax head.
  Built-in Keras layers only; the saved file is reloaded with keras.models.load_model and compared.
* Parameters counted as stored: model.count_params(), trainable plus non-trainable, which includes the two
  frozen 32x32 permutation matrices (2,048 constants) and the remaining BatchNorm statistics.
* Validation: the 4,500 validation spectra -> cached reconstructed sources (p1.phase), per seed paired with
  the same-seed uncompressed source CNN and the same-seed historical spectrum CNN (runs/<member>/model.keras),
  exact McNemar on the discordant pairs.

Caveat: the reference was trained for 100 epochs; the compressed model is that model plus one train-only
calibration pass (forward passes and an eigendecomposition, no gradient step).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: never contend for the GPUs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
THREADS = 8
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
    os.environ[var] = str(THREADS)
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import tensorflow as tf  # noqa: E402

tf.config.threading.set_intra_op_parallelism_threads(THREADS)
tf.config.threading.set_inter_op_parallelism_threads(2)

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import layers  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part  # noqa: E402
from p1.predict import predict_proba  # noqa: E402

RANK = 32
CALIB_N, CALIB_SEED = 2048, 0
SRC = Path("runs/source_cnn")
OUT = Path("runs/source_cnn_lowrank")
EXPORT = Path("exports/source_cnn_lowrank_r32_seed19.keras")
RESULT = Path("results/source-cnn-lowrank-validation.json")
MEMBERS = {19: "20261120-172448_cnn_base_7abc102c", 20: "20261120-172956_cnn_base_7921e7e5",
           21: "20261120-172956_cnn_base_3b2c2f83"}


# ---- compression -----------------------------------------------------------------------------------------------
def fold_bn(conv, bn):
    """Conv (no bias) + inference BatchNorm -> kernel a*W and bias b, float64."""
    W = conv.get_weights()[0].astype(np.float64)
    gamma, beta, mean, var = (w.astype(np.float64) for w in bn.get_weights())
    a = gamma / np.sqrt(var + bn.epsilon)
    return W * a, beta - a * mean


def conv_outputs(x, kernel, bias):
    """Pre-ReLU outputs of a 3x3 'same' conv as rows (positions, channels), float64."""
    z = tf.nn.conv2d(tf.constant(x, tf.float32), tf.constant(kernel, tf.float32), 1, "SAME").numpy()
    return z.reshape(-1, kernel.shape[-1]).astype(np.float64) + bias


def output_pca(Z, rank):
    m = Z.mean(0)
    cov = (Z - m).T @ (Z - m) / len(Z)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return m, vecs[:, :rank], float(vals[:rank].sum() / vals.sum())


def factors(kernel, bias, Z, rank):
    """(3x3 kernel to rank, 1x1 kernel, 1x1 bias, retained variance) from the output PCA of Z."""
    m, U, kept = output_pca(Z, rank)
    low = np.einsum("hwio,or->hwir", kernel, U)
    expand = U.T[None, None]  # (1, 1, rank, out)
    b = m + U @ (U.T @ (bias - m))
    return low.astype(np.float32), expand.astype(np.float32), b.astype(np.float32), kept


def trunk_blocks(trunk):
    """[(conv, bn)] of the trunk in order."""
    convs = [l for l in trunk.layers if isinstance(l, layers.Conv2D)]
    bns = [l for l in trunk.layers if isinstance(l, layers.BatchNormalization)]
    assert len(convs) == len(bns) == 5
    return list(zip(convs, bns))


def compress(original, calib, rank=RANK, check_full_rank=False):
    """Return the compressed model and per-block calibration facts. calib: (n, 32, 32) cleaned train sources."""
    trunk = original.get_layer("shared_trunk")
    blocks = trunk_blocks(trunk)
    sizes = [int(np.prod(c.kernel.shape)) for c, _ in blocks]
    targets = sorted(np.argsort(sizes)[-2:].tolist())  # the two largest: 64->64 and 64->128
    assert [tuple(blocks[i][0].kernel.shape) for i in targets] == [(3, 3, 64, 64), (3, 3, 64, 128)]

    # trunk inputs exactly as in the model: standardised source and its 180-degree turn
    views = keras.Model(original.input, [original.get_layer("standardise").output,
                                         original.get_layer("turn_t2").output])
    a, b = views.predict_on_batch(calib)
    trunk_inputs = np.concatenate([np.asarray(a), np.asarray(b)]).astype(np.float32)

    # new shared trunk: walk the original trunk's layers in order and rebuild them
    t_in = keras.Input((32, 32), name="trunk_input")
    x = t_in
    copied, factor_layers, block = {}, {}, 0
    tensor_before, skip_bn_relu = {}, 0
    for layer in trunk.layers[1:]:
        if isinstance(layer, layers.Conv2D):
            if block in targets:
                tensor_before[block] = x
                low = layers.Conv2D(rank, 3, padding="same", use_bias=False, name=f"block{block}_lowrank3x3")
                exp = layers.Conv2D(layer.filters, 1, use_bias=True, name=f"block{block}_expand1x1")
                x = exp(low(x))
                factor_layers[block] = (low, exp)
                skip_bn_relu = 1  # drop the BatchNorm (folded); keep the ReLU
            else:
                new = layer.__class__.from_config(layer.get_config())
                x = new(x)
                copied[new.name] = layer
            block += 1
            continue
        if isinstance(layer, layers.BatchNormalization) and skip_bn_relu:
            skip_bn_relu = 0
            continue
        new = layer.__class__.from_config(layer.get_config())
        x = new(x)
        if layer.weights:
            copied[new.name] = layer
    new_trunk = keras.Model(t_in, x, name="shared_trunk")
    for name, old in copied.items():
        new_trunk.get_layer(name).set_weights(old.get_weights())

    facts = {}
    for i in targets:
        conv, bn = blocks[i]
        upstream = keras.Model(t_in, tensor_before[i])
        feats = np.asarray(upstream.predict(trunk_inputs, batch_size=512, verbose=0))
        kernel, bias = fold_bn(conv, bn)
        Z = conv_outputs(feats, kernel, bias)
        low_w, exp_w, exp_b, kept = factors(kernel, bias, Z, rank)
        low, exp = factor_layers[i]
        low.set_weights([low_w])
        exp.set_weights([exp_w, exp_b])
        facts[f"block{i}"] = {
            "shape": list(conv.kernel.shape), "rank": rank, "calibration_rows": int(len(Z)),
            "retained_output_variance_train_calib": kept,
            "params_before": int(np.prod(conv.kernel.shape)) + int(sum(np.prod(w.shape) for w in bn.weights)),
            "params_after": int(low_w.size + exp_w.size + exp_b.size)}
        if check_full_rank:  # exactness of the fold + factorisation at full rank, calibration data only
            lw, ew, eb, _ = factors(kernel, bias, Z, kernel.shape[-1])
            z_full = tf.nn.conv2d(tf.nn.conv2d(feats[:64], lw, 1, "SAME"), ew, 1, "SAME").numpy() + eb
            z_ref = np.asarray(bn(conv(feats[:64]), training=False))
            facts[f"block{i}"]["full_rank_max_abs_err"] = float(np.abs(z_full - z_ref).max())

    # outer model: same layers as the original, the new trunk shared by both orientations
    inputs = keras.Input((32, 32), name="source")
    std = layers.LayerNormalization.from_config(original.get_layer("standardise").get_config())(inputs)
    turned = std
    for name in ("turn_cols", "turn_t1", "turn_rows", "turn_t2"):
        old = original.get_layer(name)
        new = old.__class__.from_config(old.get_config())
        turned = new(turned)
        if old.weights:
            new.set_weights(old.get_weights())
    features = layers.Average(name="orientations")([new_trunk(std), new_trunk(turned)])
    drop = original.get_layer("dropout")
    head = original.get_layer("dense")
    new_head = layers.Dense.from_config(head.get_config())
    outputs = new_head(layers.Dropout.from_config(drop.get_config())(features))
    new_head.set_weights(head.get_weights())
    model = keras.Model(inputs, outputs, name=f"{original.name}_lowrank_r{rank}")
    return model, facts


# ---- data ------------------------------------------------------------------------------------------------------
X, letters = load_data("student_dataset.npz")
split = make_split(letters)
assert split.fingerprint() == "ce1ae4ceb3b1", split.fingerprint()
labels = encode_labels(letters)
junk = junk_scores_for_split(X, letters, split)

train_sources = sources_for_part(X, split, "train")["sources"]
clean_train = np.flatnonzero(junk["train"] <= JUNK_THRESHOLD)
calib_rows = np.sort(np.random.default_rng(CALIB_SEED).choice(clean_train, CALIB_N, replace=False))
calib = train_sources[calib_rows].astype(np.float32)
calib_hash = hashlib.sha256(split.train[calib_rows].tobytes()).hexdigest()[:12]

images, truth = X[split.val], labels[split.val]
clean = junk["val"] <= JUNK_THRESHOLD
val_found = sources_for_part(X, split, "val")
val_sources = val_found["sources"]
trusted_val = val_found["error"] <= MAX_ROUND_TRIP


def mcnemar_p(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def score(pred):
    ok = pred == truth
    return {"correct": int(ok.sum()), "acc_all": float(ok.mean()), "acc_nonjunk": float(ok[clean].mean()),
            "acc_junk": float(ok[~clean].mean()), "acc_trusted": float(ok[trusted_val].mean())}


def paired(pred, ref):
    ok, ref_ok = pred == truth, ref == truth
    fixed, lost = int((ok & ~ref_ok).sum()), int((~ok & ref_ok).sum())
    return {"fixed": fixed, "lost": lost, "net": fixed - lost, "diff_points": 100 * (fixed - lost) / len(truth),
            "mcnemar_p": mcnemar_p(fixed, lost), "label_agreement": float((pred == ref).mean()),
            "nonjunk_fixed": int((ok & ~ref_ok & clean).sum()), "nonjunk_lost": int((~ok & ref_ok & clean).sum())}


def params(model):
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    return {"total_stored": total, "trainable": trainable, "non_trainable": total - trainable}


# ---- run -------------------------------------------------------------------------------------------------------
seeds = [int(s) for s in sys.argv[1:]] or [19]
OUT.mkdir(parents=True, exist_ok=True)
results = {"per_seed": {}}
for s in seeds:
    t0 = time.perf_counter()
    original = keras.models.load_model(SRC / f"seed-{s}.keras", compile=False)
    model, facts = compress(original, calib, check_full_rank=True)
    calib_seconds = time.perf_counter() - t0
    path = OUT / f"seed-{s}.keras"
    model.save(path)
    reloaded = keras.models.load_model(path, compile=False)

    p_orig = predict_proba(original, val_sources)
    p_comp = predict_proba(reloaded, val_sources)
    p_mem = predict_proba(model, val_sources)
    p_rot = predict_proba(reloaded, np.roll(val_sources[:, ::-1, ::-1], 1, axis=(1, 2)))  # 180 deg about (16,16)
    spectrum = keras.models.load_model(Path("runs") / MEMBERS[s] / "model.keras", compile=False)
    p_spec = predict_proba(spectrum, images)
    logged = np.load(Path("runs") / MEMBERS[s] / "val_pred.npy")

    pred_o, pred_c, pred_s = p_orig.argmax(1), p_comp.argmax(1), p_spec.argmax(1)
    ens_o, ens_c = (0.5 * (p_orig + p_spec)).argmax(1), (0.5 * (p_comp + p_spec)).argmax(1)
    eps = 1e-7
    kl = float(np.mean(np.sum(p_orig * (np.log(p_orig + eps) - np.log(p_comp + eps)), 1)))
    r = {
        "params_original": params(original), "params_compressed": params(reloaded),
        "keras_file_bytes": path.stat().st_size, "blocks": facts, "calibration_seconds_cpu": calib_seconds,
        "reload_max_abs_prob_diff": float(np.abs(p_comp - p_mem).max()),
        "rot180_max_abs_prob_diff": float(np.abs(p_comp - p_rot).max()),
        "spectrum_vs_logged_label_disagreements": int((pred_s != logged).sum()),
        "source_uncompressed": score(pred_o), "source_lowrank": score(pred_c), "spectrum_incumbent": score(pred_s),
        "lowrank_vs_uncompressed": paired(pred_c, pred_o),
        "lowrank_vs_spectrum": paired(pred_c, pred_s),
        "uncompressed_vs_spectrum": paired(pred_o, pred_s),
        "mean_kl_uncompressed_to_lowrank": kl,
        "context_equal_weight_ensemble_with_spectrum": {
            "uncompressed": score(ens_o), "lowrank": score(ens_c), "lowrank_vs_uncompressed": paired(ens_c, ens_o)},
    }
    results["per_seed"][s] = r
    lr = r["lowrank_vs_uncompressed"]
    print(f"seed {s}: params {r['params_original']['total_stored']:,} -> {r['params_compressed']['total_stored']:,}; "
          f"source {r['source_uncompressed']['acc_all']:.2%} -> lowrank {r['source_lowrank']['acc_all']:.2%} "
          f"(fixed {lr['fixed']}, lost {lr['lost']}, p {lr['mcnemar_p']:.3g}); spectrum "
          f"{r['spectrum_incumbent']['acc_all']:.2%}; retained var "
          f"{[round(f['retained_output_variance_train_calib'], 4) for f in facts.values()]}; "
          f"full-rank err {[f['full_rank_max_abs_err'] for f in facts.values()]}", flush=True)
    if s == 19:
        EXPORT.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, EXPORT)

if len(seeds) > 1:
    summary = {}
    for name in ("source_uncompressed", "source_lowrank", "spectrum_incumbent"):
        accs = np.array([results["per_seed"][s][name]["acc_all"] for s in seeds])
        summary[name] = {"acc_all_mean": float(accs.mean()), "acc_all_sd": float(accs.std(ddof=1)),
                         "acc_nonjunk_mean": float(np.mean([results["per_seed"][s][name]["acc_nonjunk"]
                                                            for s in seeds]))}
    for name in ("lowrank_vs_uncompressed", "lowrank_vs_spectrum", "uncompressed_vs_spectrum"):
        summary[name] = {"diff_points_per_seed": [results["per_seed"][s][name]["diff_points"] for s in seeds],
                         "diff_points_mean": float(np.mean([results["per_seed"][s][name]["diff_points"]
                                                            for s in seeds]))}
    results["summary_over_seeds"] = summary

results.update({
    "command": "PYTHONPATH=src .venv/bin/python3 scripts/compress_source_cnn_lowrank.py " + " ".join(map(str, seeds)),
    "method": "BN folded into conv; output PCA (centred, mean/bias folded into the 1x1 bias) of the two largest "
              "3x3 convs (64->64, 64->128) at rank 32: 3x3 conv to 32 channels + 1x1 expansion; no gradient step",
    "rank": RANK, "calibration": {"n_sources": CALIB_N, "rng_seed": CALIB_SEED, "part": "train",
                                  "filter": f"junk score <= {JUNK_THRESHOLD}", "augmented": False,
                                  "orientations": "both (as the shared trunk sees them)",
                                  "train_index_sha256_12": calib_hash},
    "validation": "4,500 validation spectra -> cached reconstructed sources; test part never read",
    "device": f"CPU only, {THREADS} intra-op / 2 inter-op threads",
    "caveat": "reference trained 100 epochs; compressed model = that model + one train-only calibration pass "
              "(forward passes + eigendecomposition, no gradient training)",
    "split": split.fingerprint(), "n_val": int(len(truth)), "members": {s: MEMBERS[s] for s in seeds},
    "export_seed19": str(EXPORT),
})
RESULT.write_text(json.dumps(results, indent=2, default=str) + "\n")
print(f"wrote {RESULT}")
