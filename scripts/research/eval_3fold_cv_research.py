"""100% Leak-Free 3-Fold Cross-Validation on the 25,500 Development Images (train + val).

Matches `scripts/evaluate_source_augmentation_cv.py` EXACTLY:
- Same dev indices (`np.sort(np.concatenate([split.train, split.val]))`, hold-out test NEVER read!)
- Same StratifiedKFold(3, shuffle=True, random_state=19)
- Junk detector refitted strictly on each fold's training set (17,000 imgs -> 8,500 val imgs per fold)
- Phase retrieval digits are label-free per image (cached in cache/ for train and val)
- For Track A (pure feed-forward): trains from scratch per fold (no cross-fold teacher leakage!)
- For Track B (NeuroPhysicsHIONet): trains Stage 1 InitNet AND Stage 3 DualHIOClassifier strictly
  on each fold's training split (no cross-fold teacher leakage!)

Compares directly against the baseline CV numbers in `results/source-augmentation-cv.jsonl`:
  baseline cnn_base w32 + source aug (3 folds pooled): 87.02% all / 95.92% non-junk!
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
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import ARCHITECTURES  # noqa: E402
from neuro_physics_hio import (  # noqa: E402
    PRESETS,
    StaticMultiStartHIOLayer,
    assemble_neuro_hio_model,
    build_compact_init,
    build_dual_hio_classifier,
)
from phase1_recipe_ablations import make_dataset_v2, redraw_v2, thin_axis  # noqa: E402
from phase4b_fast_init import InitTrainer, make_init_dataset  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD, SEED  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import JUNK_PARAMS, fit_junk_detector  # noqa: E402
from p1.locks import results_lock  # noqa: E402
from p1.measure import accuracy_report  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum  # noqa: E402
from p1.predict import predict_proba  # noqa: E402
from p1.train import set_seeds  # noqa: E402


def run_fold_track_a(model_name, X, y, sources, trusted, tr, va, train_junk, val_junk, epochs=200, seed=SEED):
    thin_tr = thin_axis(sources[tr])
    keep = (train_junk <= JUNK_THRESHOLD) & (thin_tr >= 1.45)
    tr_clean = tr[keep]
    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0, "src_keep": 0.10}

    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    model = ARCHITECTURES[model_name]()
    BS = 128
    steps = math.ceil(len(tr_clean) / BS)
    lr = keras.optimizers.schedules.CosineDecay(1e-4, epochs * steps, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps)
    opt = keras.optimizers.AdamW(lr, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=opt, loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"], jit_compile=True)

    y_oh = keras.utils.to_categorical(y[tr_clean], 9)
    ds = make_dataset_v2(X[tr_clean], y_oh, aug, BS, seed, sources[tr_clean], trusted[tr_clean])
    t0 = time.perf_counter()
    model.fit(ds, steps_per_epoch=steps, epochs=epochs, verbose=0)
    opt.finalize_variable_values(model.trainable_variables)
    dt = time.perf_counter() - t0
    pred = predict_proba(model, X[va], batch_size=512).argmax(axis=1)
    return pred, dt, len(tr_clean)


def run_fold_track_b(preset_name, X, y, sources, trusted, log_ranges, tr, va, train_junk, val_junk,
                     init_epochs=120, cls_epochs=180, seed=SEED):
    cfg = PRESETS[preset_name]
    thin_tr = thin_axis(sources[tr])
    keep_cls = (train_junk <= JUNK_THRESHOLD) & (thin_tr >= 1.45)
    tr_cls = tr[keep_cls]
    tr_init = tr[trusted[tr]]
    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0, "src_keep": 0.20}
    BS = 128

    t0 = time.perf_counter()
    keras.backend.clear_session()
    set_seeds(seed, deterministic=False)
    init_net = build_compact_init(**cfg["init_cfg"], name=f"cv_init_{preset_name}")
    steps_i = math.ceil(len(tr_init) / BS)
    lr_i = keras.optimizers.schedules.CosineDecay(2e-4, init_epochs * steps_i, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps_i)
    opt_i = keras.optimizers.AdamW(lr_i, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt_i.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    it = InitTrainer(init_net, w_m=5.0, w_phys=2.0)
    it.compile(optimizer=opt_i, jit_compile=True)
    ds_i = make_init_dataset(X[tr_init], sources[tr_init], np.ones(len(tr_init), bool), log_ranges[tr_init], aug, BS, seed)
    it.fit(ds_i, steps_per_epoch=steps_i, epochs=init_epochs, verbose=0)
    opt_i.finalize_variable_values(init_net.trainable_variables)
    orig_t = [l.trainable for l in init_net.layers]
    init_net.trainable = False

    hio = StaticMultiStartHIOLayer(name="cv_hio", **cfg["hio_cfg"])
    @tf.function(jit_compile=True)
    def run12(xb):
        io = init_net(xb, training=False)
        return hio([xb, io["s0"], io["log_range"]])

    s_parts, e_parts = [], []
    for st in range(0, len(tr_cls), 1024):
        sb, eb = run12(tf.constant(X[tr_cls[st:st + 1024]]))
        s_parts.append(sb.numpy()); e_parts.append(eb.numpy())
    s_hio_tr, e_hio_tr = np.concatenate(s_parts), np.concatenate(e_parts)

    set_seeds(seed, deterministic=False)
    cls_net = build_dual_hio_classifier(**cfg["cls_cfg"], name=f"cv_cls_{preset_name}")
    steps_c = math.ceil(len(tr_cls) / BS)
    lr_c = keras.optimizers.schedules.CosineDecay(1e-4, cls_epochs * steps_c, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps_c)
    opt_c = keras.optimizers.AdamW(lr_c, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_c.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    cls_net.compile(optimizer=opt_c, loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"], jit_compile=True)

    y_oh = keras.utils.to_categorical(y[tr_cls], 9)
    digits_tf = tf.constant(sources[tr_cls], tf.float32)
    s_hio_tf, e_hio_tf = tf.constant(s_hio_tr, tf.float32), tf.constant(e_hio_tr, tf.float32)
    x_tr_tf = tf.constant(X[tr_cls], tf.float32)
    trust_tf = tf.constant(trusted[tr_cls], tf.bool)
    aug_cls = {k: v for k, v in aug.items() if k != "src_keep"}

    @tf.function(jit_compile=True)
    def chunk_fn(g_clean, g_hio, e_hio, x_real, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=14)
        b = tf.shape(g_clean)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.25
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g_clean, seeds[:10], aug_cls)
        x_new = spectrum(g_new)
        e_clean = tf.random.stateless_uniform([b, 1], seeds[12], 0.002, 0.006)
        g_out = tf.where(do_aug[:, None, None], g_new, g_hio)
        x_out = tf.where(do_aug[:, None, None], x_new, x_real)
        e_out = tf.where(do_aug[:, None], e_clean, e_hio)
        flip = tf.random.stateless_uniform([b], seeds[9]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        return g_out, x_out, e_out

    def gen():
        rng = np.random.default_rng(seed + 100)
        ep = 0
        while True:
            order = rng.permutation(len(tr_cls))
            gs, xs, es = [], [], []
            for i, st in enumerate(range(0, len(tr_cls), 2048)):
                rows = order[st:st + 2048]
                gc, xc, ec = chunk_fn(tf.gather(digits_tf, rows), tf.gather(s_hio_tf, rows), tf.gather(e_hio_tf, rows),
                                      tf.gather(x_tr_tf, rows), tf.gather(trust_tf, rows), tf.constant([seed + 100, ep * 1000 + i], tf.int64))
                gs.append(gc.numpy()); xs.append(xc.numpy()); es.append(ec.numpy())
            ge, xe, ee = np.concatenate(gs), np.concatenate(xs), np.concatenate(es)
            ye = y_oh[order]
            for st in range(0, len(tr_cls), BS):
                yield (ge[st:st + BS], xe[st:st + BS], ee[st:st + BS]), ye[st:st + BS]
            ep += 1

    sig = ((tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 1], tf.float32)), tf.TensorSpec([None, 9], tf.float32))
    cls_net.fit(tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4), steps_per_epoch=steps_c, epochs=cls_epochs, verbose=0)
    opt_c.finalize_variable_values(cls_net.trainable_variables)

    init_net.trainable = True
    for l, wt in zip(init_net.layers, orig_t):
        l.trainable = wt
    full = assemble_neuro_hio_model(init_net, cls_net, cfg["hio_cfg"], name=f"cv_nhio_{preset_name}")
    dt = time.perf_counter() - t0
    pred = predict_proba(full, X[va], batch_size=512).argmax(axis=1)
    return pred, dt, len(tr_cls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--track", choices=["a", "b"], required=True)
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--out", type=str, default="results/research_3fold_cv.jsonl")
    args = parser.parse_args()

    X, letters = load_data("student_dataset.npz")
    y = encode_labels(letters)
    split = make_split(letters)
    dev = np.sort(np.concatenate([split.train, split.val]))
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(dev, letters[dev]))

    sources = np.zeros_like(X)
    trusted = np.zeros(len(X), bool)
    log_ranges = np.zeros(len(X), np.float32)
    for part in ("train", "val"):
        found = sources_for_part(X, split, part)
        rows = getattr(split, part)
        sources[rows], trusted[rows], log_ranges[rows] = found["sources"], found["error"] <= MAX_ROUND_TRIP, found["log_range"]

    for f in args.folds:
        tr, va = dev[folds[f][0]], dev[folds[f][1]]
        oof_j, det = fit_junk_detector(X[tr], letters[tr], SEED, **JUNK_PARAMS)
        val_j = det.score(X[va])
        if args.track == "a":
            pred, dt, n_tr = run_fold_track_a(args.name, X, y, sources, trusted, tr, va, oof_j, val_j, epochs=args.epochs)
        else:
            pred, dt, n_tr = run_fold_track_b(args.name, X, y, sources, trusted, log_ranges, tr, va, oof_j, val_j, cls_epochs=args.epochs)
        rep = accuracy_report(y[va], pred, val_j > JUNK_THRESHOLD)
        row = {
            "fold": f, "track": args.track, "name": args.name, "epochs": args.epochs, "seed": SEED,
            "n_train": int(n_tr), "n_val": int(len(va)), "n_val_nonjunk": int((val_j <= JUNK_THRESHOLD).sum()),
            "correct": int((pred == y[va]).sum()),
            "correct_nonjunk": int((pred == y[va])[val_j <= JUNK_THRESHOLD].sum()),
            "acc_all": rep["acc_all"], "acc_nonjunk": rep["acc_nonjunk"],
            "recall_nonjunk": rep["recall_nonjunk"], "seconds": round(dt, 1),
        }
        with results_lock(), Path(args.out).open("a") as fp:
            fp.write(json.dumps(row) + "\n")
        print(f"CV fold {f} ({args.track}:{args.name}) | all={row['acc_all']*100:.2f}% ({row['correct']}/{row['n_val']}) | nj={row['acc_nonjunk']*100:.2f}% ({row['correct_nonjunk']}/{row['n_val_nonjunk']}) ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
