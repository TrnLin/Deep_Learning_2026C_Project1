"""Strict 100-Epoch Apples-to-Apples 3-Seed Evaluation (ADR-fixed-budget-100-epochs).

Compares our candidate models under the EXACT 100-epoch budget against the logged 100-epoch baseline
`cnn_base` width 32 (seeds 19, 20, 21: 87.30% all / 95.87% non-junk, 157,609 params, ~600 ms CPU),
cleanly separating architecture, training recipe (EMA + warmup + thin-axis filter), LUPI, and epochs:
  - a1_exact_protocol:   cnn_base_phys_w32, exact p1.runner.PROTOCOL (100 ep, no EMA/LUPI/thin/noise)
  - a2_exact_protocol:   cnn_phys_polar_fast_w28, exact p1.runner.PROTOCOL (100 ep, no EMA/LUPI/thin/noise)
  - base_w32_100ep_ema:  cnn_base_w32, 100 ep + EMA + warmup + thin filter
  - base_w32_200ep_ema:  cnn_base_w32, 200 ep + EMA + warmup + thin filter
  - a1_base_phys_100ep:  cnn_base_phys_w32, 100 ep + EMA + warmup + thin filter
  - a2_nolu_noise_100ep: cnn_phys_polar_fast_w28, 100 ep + EMA + warmup + thin + 12% digit noise (NO LUPI)
  - a2_rob_lupi_100ep:   cnn_phys_polar_fast_w28, 100 ep + EMA + warmup + thin + 12% digit noise + LUPI (T=1.0)
  - b2_nhio_153k_100ep:  NeuroHIO v3_153k_pro + LUPI (100 ep Stage-1 & 100 ep Stage-3)
  - b3_nhio_225k_100ep:  NeuroHIO v3_225k_pro + LUPI (100 ep Stage-1 & 100 ep Stage-3)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

for _i, _a in enumerate(sys.argv):
    if _a == "--gpu" and _i + 1 < len(sys.argv):
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[_i + 1]
        break
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import ARCHITECTURES
from neuro_physics_hio import (
    PRESETS,
    StaticMultiStartHIOLayer,
    assemble_neuro_hio_model,
    build_compact_init,
    build_dual_hio_classifier,
)
from phase4b_fast_init import InitTrainer, make_init_dataset

from p1.augment import redraw, source_dataset
from p1.config import CLASSES, JUNK_THRESHOLD
from p1.data import encode_labels, load_data, make_split
from p1.junk import junk_scores_for_split
from p1.locks import results_lock
from p1.measure import count_params
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum
from p1.predict import predict_proba
from p1.train import set_seeds


def thin_axis(g):
    rows, cols = np.mgrid[0:32, 0:32].astype(np.float32)
    mass = np.maximum(g.sum(axis=(1, 2)), 1e-12)
    mr = (g * rows).sum(axis=(1, 2)) / mass
    mc = (g * cols).sum(axis=(1, 2)) / mass
    dr, dc = rows[None] - mr[:, None, None], cols[None] - mc[:, None, None]
    a = (g * dr * dr).sum(axis=(1, 2)) / mass
    b = (g * dc * dc).sum(axis=(1, 2)) / mass
    c = (g * dr * dc).sum(axis=(1, 2)) / mass
    disc = np.maximum((a + b) ** 2 / 4 - (a * b - c ** 2), 0.0)
    return np.sqrt(np.maximum((a + b) / 2 - np.sqrt(disc), 0.0))


def load_2_teachers():
    t_dir = Path("cache/privileged_teachers")
    t_models = [
        keras.models.load_model(t_dir / n, compile=False)
        for n in ("oracle_cnn_swish_s19.keras", "oracle_seresnet_s20.keras")
    ]
    for tm in t_models:
        tm.trainable = False

    @tf.function(jit_compile=True)
    def eval_t(g):
        g_flip = tf.reverse(g, axis=[1, 2])
        acc = tf.zeros([tf.shape(g)[0], 9], tf.float32)
        for tm in t_models:
            acc += 0.5 * (tm(g, training=False) + tm(g_flip, training=False))
        q = acc / float(len(t_models))
        q_clean = tf.maximum(q - 0.004, 1e-5)
        return q_clean / tf.reduce_sum(q_clean, axis=-1, keepdims=True)

    return eval_t


def eval_and_log(tag, model_name, epochs, seed, probs, yv, clean_v, hidden_v, params_tr, train_s, out_log):
    pred = probs.argmax(1)
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")
    wrong = clean_v & (pred != yv)
    fk = wrong & ~hidden_v & (((yv == f_idx) & (pred == k_idx)) | ((yv == k_idx) & (pred == f_idx)))
    oth = wrong & ~hidden_v & ~fk
    ce_nj = float(-np.log(np.clip(probs[clean_v, yv[clean_v]], 1e-7, 1.0)).mean())
    row = {
        "tag": tag, "model": model_name, "epochs": int(epochs), "seed": int(seed),
        "params_trainable": int(params_tr),
        "acc_all": float((pred == yv).mean()), "correct_all": int((pred == yv).sum()),
        "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()), "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
        "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
        "ce_nonjunk": ce_nj, "errs_total": int(wrong.sum()), "errs_fk": int(fk.sum()), "errs_other": int(oth.sum()),
        "train_seconds": round(train_s, 1),
    }
    with results_lock(), Path(out_log).open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(
        f"{tag:22s} s={seed} (ep={epochs:3d}, {train_s:5.1f}s) | p={params_tr:7,d} | "
        f"all={row['acc_all']*100:5.2f}% ({row['correct_all']}) | nj={row['acc_nonjunk']*100:5.2f}% ({row['correct_nonjunk']}) | "
        f"no_h1={row['acc_no_h1']*100:5.2f}% | ce={ce_nj:.4f} | errs={row['errs_total']:3d} (fk={row['errs_fk']:2d}, oth={row['errs_other']:2d})",
        flush=True,
    )
    return row


def run_exact_protocol(tag, arch_name, seed, X, y, split, junk, tr_src, thin_va, out_log, use_noise=False):
    """Exact p1.runner.PROTOCOL recipe: 100 ep cosine (1e-3->0), AdamW wd=1e-4, ls=0.05, junk<=0.5, standard redraw."""
    keep_tr = junk["train"] <= JUNK_THRESHOLD
    tr_idx, va_idx = split.train[keep_tr], split.val
    X_tr, X_va, y_va = X[tr_idx], X[va_idx], y[va_idx]
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)

    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    model = ARCHITECTURES[arch_name]()
    BS, EPOCHS = 128, 100
    steps = math.ceil(len(tr_idx) / BS)
    lr = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=EPOCHS * steps, alpha=0.0)
    opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(
        optimizer=opt,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
        jit_compile=True,
    )

    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    y_oh = keras.utils.to_categorical(y[tr_idx], 9).astype(np.float32)
    if not use_noise:
        sources = {"sources": tr_src["sources"][keep_tr], "trusted": tr_src["error"][keep_tr] <= MAX_ROUND_TRIP}
        ds = source_dataset(X_tr, y_oh, aug, BS, seed, sources).prefetch(4)
    else:
        digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
        x_tr_tf = tf.constant(X_tr, tf.float32)
        trust_tf = tf.constant(tr_src["error"][keep_tr] <= MAX_ROUND_TRIP, tf.bool)

        @tf.function(jit_compile=True)
        def chunk_p(g, x, use, cseed):
            seeds = tf.random.experimental.stateless_split(cseed, num=11)
            b = tf.shape(g)[0]
            g_new = redraw(g, seeds[:7], aug)
            add_n = tf.logical_and(use, tf.random.stateless_uniform([b], seeds[7]) < 0.12)
            sig = tf.random.stateless_uniform([b, 1, 1], seeds[8], 0.005, 0.045)
            g_noisy = tf.maximum(g_new + tf.random.stateless_normal(tf.shape(g_new), seeds[9]) * sig, 0.0)
            g_for_x = tf.where(add_n[:, None, None], g_noisy, g_new)
            return tf.where(use[:, None, None], spectrum(g_for_x), x)

        def gen_p():
            rng = np.random.default_rng(seed)
            ep = 0
            while True:
                order = rng.permutation(len(tr_idx))
                parts = []
                for i, st in enumerate(range(0, len(tr_idx), 2048)):
                    rows = order[st:st + 2048]
                    parts.append(chunk_p(tf.gather(digits_tf, rows), tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([seed, ep * 1000 + i], tf.int64)).numpy())
                xe = np.concatenate(parts)
                ye = y_oh[order]
                for st in range(0, len(tr_idx), BS):
                    yield xe[st:st + BS], ye[st:st + BS]
                ep += 1

        ds = tf.data.Dataset.from_generator(gen_p, output_signature=(tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 9], tf.float32))).prefetch(4)

    t0 = time.perf_counter()
    model.fit(ds, steps_per_epoch=steps, epochs=EPOCHS, verbose=0)
    dt = time.perf_counter() - t0

    out_dir = Path(f"runs/research/fair100_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    probs = predict_proba(model, X_va, batch_size=512)
    np.save(out_dir / "val_probs.npy", probs)
    eval_and_log(tag, arch_name, EPOCHS, seed, probs, y_va, clean_v, hidden_v, count_params(model)["params_trainable"], dt, out_log)


def run_track_a(tag, arch_name, epochs, seed, use_lupi, use_noise, X, y, split, junk, tr_src, thin_tr, thin_va, out_log):
    keep_tr = (junk["train"] <= JUNK_THRESHOLD) & (thin_tr >= 1.45)
    tr_idx, va_idx = split.train[keep_tr], split.val
    X_tr, X_va, y_va = X[tr_idx], X[va_idx], y[va_idx]
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)

    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    teacher_fn = load_2_teachers() if use_lupi else None
    model = ARCHITECTURES[arch_name]()
    BS = 128
    steps = math.ceil(len(tr_idx) / BS)
    lr = keras.optimizers.schedules.CosineDecay(1e-4, epochs * steps, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps)
    opt = keras.optimizers.AdamW(lr, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.0 if use_lupi else 0.05)
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"], jit_compile=True)

    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
    y_oh = keras.utils.to_categorical(y[tr_idx], 9).astype(np.float32)
    y_smooth = (y_oh * 0.97 + 0.03 / 9.0).astype(np.float32)
    digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
    x_tr_tf = tf.constant(X_tr, tf.float32)
    trust_tf = tf.constant(tr_src["error"][keep_tr] <= MAX_ROUND_TRIP, tf.bool)

    @tf.function(jit_compile=True)
    def chunk_fn(g, x, use, cseed):
        seeds = tf.random.experimental.stateless_split(cseed, num=14)
        b = tf.shape(g)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.10
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw(g, seeds[:7], aug)
        if use_noise:
            add_n = tf.logical_and(do_aug, tf.random.stateless_uniform([b], seeds[11]) < 0.12)
            sig = tf.random.stateless_uniform([b, 1, 1], seeds[12], 0.005, 0.045)
            g_noisy = tf.maximum(g_new + tf.random.stateless_normal(tf.shape(g_new), seeds[13]) * sig, 0.0)
            g_for_x = tf.where(add_n[:, None, None], g_noisy, g_new)
        else:
            g_for_x = g_new
        x_out = tf.where(do_aug[:, None, None], spectrum(g_for_x), x)
        if teacher_fn is not None:
            g_clean_t = tf.where(do_aug[:, None, None], g_new, g)
            return x_out, teacher_fn(g_clean_t)
        return x_out, tf.zeros([b, 9], tf.float32)

    def gen():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(tr_idx))
            xs, qs = [], []
            for i, st in enumerate(range(0, len(tr_idx), 2048)):
                rows = order[st:st + 2048]
                xc, qc = chunk_fn(tf.gather(digits_tf, rows), tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([seed, ep * 1000 + i], tf.int64))
                xs.append(xc.numpy())
                if use_lupi:
                    qs.append(qc.numpy())
            xe = np.concatenate(xs)
            ye = (0.55 * y_smooth[order] + 0.45 * np.concatenate(qs)) if use_lupi else y_oh[order]
            for st in range(0, len(tr_idx), BS):
                yield xe[st:st + BS], ye[st:st + BS]
            ep += 1

    ds = tf.data.Dataset.from_generator(gen, output_signature=(tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 9], tf.float32))).prefetch(4)
    t0 = time.perf_counter()
    model.fit(ds, steps_per_epoch=steps, epochs=epochs, verbose=0)
    opt.finalize_variable_values(model.trainable_variables)
    dt = time.perf_counter() - t0

    out_dir = Path(f"runs/research/fair100_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    probs = predict_proba(model, X_va, batch_size=512)
    np.save(out_dir / "val_probs.npy", probs)
    eval_and_log(tag, arch_name, epochs, seed, probs, y_va, clean_v, hidden_v, count_params(model)["params_trainable"], dt, out_log)


def run_track_b(tag, preset_name, seed, X, y, split, junk, tr_src, thin_tr, thin_va, out_log):
    cfg = PRESETS[preset_name]
    keep_tr = (junk["train"] <= JUNK_THRESHOLD) & (thin_tr >= 1.45)
    trusted_all = tr_src["error"] <= MAX_ROUND_TRIP
    tr_init_idx, tr_cls_idx, va_idx = split.train[trusted_all], split.train[keep_tr], split.val
    X_tr, X_va, y_va = X[tr_cls_idx], X[va_idx], y[va_idx]
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)

    BS, EPOCHS = 128, 100
    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0, "src_keep": 0.20}

    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    t0 = time.perf_counter()
    init_net = build_compact_init(**cfg["init_cfg"], name=f"init_{tag}")
    steps_i = math.ceil(len(tr_init_idx) / BS)
    lr_i = keras.optimizers.schedules.CosineDecay(2e-4, EPOCHS * steps_i, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps_i)
    opt_i = keras.optimizers.AdamW(lr_i, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt_i.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    it = InitTrainer(init_net, w_m=5.0, w_phys=2.0)
    it.compile(optimizer=opt_i, jit_compile=True)
    ds_i = make_init_dataset(X[tr_init_idx], tr_src["sources"][trusted_all], np.ones(len(tr_init_idx), bool), tr_src["log_range"][trusted_all], aug, BS, seed)
    it.fit(ds_i, steps_per_epoch=steps_i, epochs=EPOCHS, verbose=0)
    opt_i.finalize_variable_values(init_net.trainable_variables)
    orig_t = [l.trainable for l in init_net.layers]
    init_net.trainable = False

    hio = StaticMultiStartHIOLayer(name=f"hio_{tag}", **cfg["hio_cfg"])
    @tf.function(jit_compile=True)
    def run12(xb):
        io = init_net(xb, training=False)
        return hio([xb, io["s0"], io["log_range"]])

    s_parts, e_parts = [], []
    for st in range(0, len(X_tr), 1024):
        sb, eb = run12(tf.constant(X_tr[st:st + 1024]))
        s_parts.append(sb.numpy()); e_parts.append(eb.numpy())
    s_hio_tf = tf.constant(np.concatenate(s_parts), tf.float32)
    e_hio_tf = tf.constant(np.concatenate(e_parts), tf.float32)

    set_seeds(seed, deterministic=False)
    teacher_fn = load_2_teachers()
    cls_net = build_dual_hio_classifier(**cfg["cls_cfg"], name=f"cls_{tag}")
    steps_c = math.ceil(len(tr_cls_idx) / BS)
    lr_c = keras.optimizers.schedules.CosineDecay(1e-4, EPOCHS * steps_c, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps_c)
    opt_c = keras.optimizers.AdamW(lr_c, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_c.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    cls_net.compile(optimizer=opt_c, loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"], jit_compile=True)

    y_oh = keras.utils.to_categorical(y[tr_cls_idx], 9).astype(np.float32)
    y_smooth = (y_oh * 0.97 + 0.03 / 9.0).astype(np.float32)
    digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
    x_tr_tf = tf.constant(X_tr, tf.float32)
    trust_tf = tf.constant(tr_src["error"][keep_tr] <= MAX_ROUND_TRIP, tf.bool)
    aug_cls = {k: v for k, v in aug.items() if k != "src_keep"}

    @tf.function(jit_compile=True)
    def chunk_b(g_clean, g_hio, e_hio, x_real, use, cseed):
        seeds = tf.random.experimental.stateless_split(cseed, num=14)
        b = tf.shape(g_clean)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.25
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw(g_clean, seeds[:7], aug_cls)
        x_new = spectrum(g_new)
        e_clean = tf.random.stateless_uniform([b, 1], seeds[12], 0.002, 0.006)
        g_out = tf.where(do_aug[:, None, None], g_new, g_hio)
        x_out = tf.where(do_aug[:, None, None], x_new, x_real)
        e_out = tf.where(do_aug[:, None], e_clean, e_hio)
        flip = tf.random.stateless_uniform([b], seeds[9]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        g_t = tf.where(do_aug[:, None, None], g_new, g_clean)
        return g_out, x_out, e_out, teacher_fn(g_t)

    def gen_b():
        rng = np.random.default_rng(100 + seed)
        ep = 0
        while True:
            order = rng.permutation(len(tr_cls_idx))
            gs, xs, es, qs = [], [], [], []
            for i, st in enumerate(range(0, len(tr_cls_idx), 2048)):
                rows = order[st:st + 2048]
                gc, xc, ec, qc = chunk_b(tf.gather(digits_tf, rows), tf.gather(s_hio_tf, rows), tf.gather(e_hio_tf, rows),
                                         tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([100 + seed, ep * 1000 + i], tf.int64))
                gs.append(gc.numpy()); xs.append(xc.numpy()); es.append(ec.numpy()); qs.append(qc.numpy())
            ge, xe, ee, qe = np.concatenate(gs), np.concatenate(xs), np.concatenate(es), np.concatenate(qs)
            ye = 0.55 * y_smooth[order] + 0.45 * qe
            for st in range(0, len(tr_cls_idx), BS):
                yield (ge[st:st + BS], xe[st:st + BS], ee[st:st + BS]), ye[st:st + BS]
            ep += 1

    sig_b = ((tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 1], tf.float32)), tf.TensorSpec([None, 9], tf.float32))
    cls_net.fit(tf.data.Dataset.from_generator(gen_b, output_signature=sig_b).prefetch(4), steps_per_epoch=steps_c, epochs=EPOCHS, verbose=0)
    opt_c.finalize_variable_values(cls_net.trainable_variables)
    dt = time.perf_counter() - t0

    init_net.trainable = True
    for l, wt in zip(init_net.layers, orig_t):
        l.trainable = wt
    full = assemble_neuro_hio_model(init_net, cls_net, cfg["hio_cfg"], name=f"nhio_fair100_{preset_name}")
    out_dir = Path(f"runs/research/fair100_{tag}_s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    full.save(out_dir / "model.keras")
    probs = predict_proba(full, X_va, batch_size=512)
    np.save(out_dir / "val_probs.npy", probs)
    eval_and_log(tag, preset_name, EPOCHS, seed, probs, y_va, clean_v, hidden_v, count_params(full)["params_trainable"], dt, out_log)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    parser.add_argument("--out", type=str, default="results/research_100ep_fair.jsonl")
    args = parser.parse_args()
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[GPU={os.environ.get('CUDA_VISIBLE_DEVICES')}] Visible GPUs: {gpus}", flush=True)
    assert gpus, "No GPU visible! Refusing to run on CPU."
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr, thin_va = thin_axis(tr_src["sources"]), thin_axis(va_src["sources"])

    for job in args.jobs:
        for seed in args.seeds:
            if job == "a1_exact_protocol":
                run_exact_protocol(job, "cnn_base_phys_w32", seed, X, y, split, junk, tr_src, thin_va, args.out)
            elif job == "a2_exact_protocol":
                run_exact_protocol(job, "cnn_phys_polar_fast_w28", seed, X, y, split, junk, tr_src, thin_va, args.out)
            elif job == "a1_proto_noise":
                run_exact_protocol(job, "cnn_base_phys_w32", seed, X, y, split, junk, tr_src, thin_va, args.out, use_noise=True)
            elif job == "a2_proto_noise":
                run_exact_protocol(job, "cnn_phys_polar_fast_w28", seed, X, y, split, junk, tr_src, thin_va, args.out, use_noise=True)
            elif job == "base_w32_100ep_ema":
                run_track_a(job, "cnn_base_w32", 100, seed, False, False, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "base_w32_200ep_ema":
                run_track_a(job, "cnn_base_w32", 200, seed, False, False, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "a1_base_phys_100ep":
                run_track_a(job, "cnn_base_phys_w32", 100, seed, False, False, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "a2_nolu_noise_100ep":
                run_track_a(job, "cnn_phys_polar_fast_w28", 100, seed, False, True, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "a2_rob_lupi_100ep":
                run_track_a(job, "cnn_phys_polar_fast_w28", 100, seed, True, True, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "b2_nhio_153k_100ep":
                run_track_b(job, "v3_153k_pro", seed, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            elif job == "b3_nhio_225k_100ep":
                run_track_b(job, "v3_225k_pro", seed, X, y, split, junk, tr_src, thin_tr, thin_va, args.out)
            else:
                raise ValueError(job)


if __name__ == "__main__":
    main()
