"""Re-run B2 stages 1 and 2 (seed 19) exactly as eval_100ep_fair.run_track_b, with a log after every epoch.

The original 100 + 100-epoch run kept no history, so this re-run exists only to draw the learning curves. It does not
save into runs/research and does not replace any model; its final scores differ by a few images from the original
(HIO amplifies float rounding). Run from the research worktree (it holds cache/ and the teachers):

    cd <research worktree>
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:scripts/research <main checkout>/.venv/bin/python3 <this file> <out.json>

Logged with the EMA weights (keras.callbacks.SwapEMAWeights), as the saved model uses them:
  stage 1 (Guesser): training losses; fit error of the Fixer rebuild (median) and M error, on 4,500 training spectra
                     and on the 4,500 validation spectra.
  stage 2 (Reader):  soft-target loss/accuracy on the augmented stream; accuracy and loss on the real training spectra
                     (their real Fixer rebuilds) and on validation (all, non-junk).
Validation part only; the hold-out is never touched.
"""
import json
import math
import sys
import time

import keras
import numpy as np
import tensorflow as tf

import eval_100ep_fair as E

SEED, TAG, PRESET = 19, "b2_logged", "v3_153k_pro"


def main():
    out_path = sys.argv[1]
    gpus = tf.config.list_physical_devices("GPU")
    assert gpus
    tf.config.experimental.set_memory_growth(gpus[0], True)
    X, letters = E.load_data("student_dataset.npz")
    split = E.make_split(letters)
    y = E.encode_labels(letters)
    junk = E.junk_scores_for_split(X, letters, split)
    tr_src = E.sources_for_part(X, split, "train")
    va_src = E.sources_for_part(X, split, "val")
    thin_tr = E.thin_axis(tr_src["sources"])

    cfg = E.PRESETS[PRESET]
    seed = SEED
    keep_tr = (junk["train"] <= E.JUNK_THRESHOLD) & (thin_tr >= 1.45)
    trusted_all = tr_src["error"] <= E.MAX_ROUND_TRIP
    tr_init_idx, tr_cls_idx, va_idx = split.train[trusted_all], split.train[keep_tr], split.val
    X_tr, X_va, y_va = X[tr_cls_idx], X[va_idx].astype(np.float32), y[va_idx]
    y_tr = y[tr_cls_idx]
    clean_v = junk["val"] <= E.JUNK_THRESHOLD
    BS, EPOCHS = 128, 100
    aug = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0, "src_keep": 0.20}
    log = {"seed": seed, "stage1": [], "stage2": []}

    # fixed probe sets for stage 1: 4,500 trusted training spectra vs the 4,500 validation spectra
    rng = np.random.default_rng(0)
    probe_tr = rng.choice(np.flatnonzero(trusted_all), 4500, replace=False)
    xs_tr, m_tr = X[split.train[probe_tr]].astype(np.float32), tr_src["log_range"][probe_tr]
    m_va = va_src["log_range"]

    keras.backend.clear_session()
    E.set_seeds(seed, deterministic=False)
    t0 = time.perf_counter()
    init_net = E.build_compact_init(**cfg["init_cfg"], name=f"init_{TAG}")
    steps_i = math.ceil(len(tr_init_idx) / BS)
    lr_i = keras.optimizers.schedules.CosineDecay(2e-4, EPOCHS * steps_i, alpha=0.0, warmup_target=2e-3, warmup_steps=5 * steps_i)
    opt_i = keras.optimizers.AdamW(lr_i, weight_decay=1e-4, use_ema=True, ema_momentum=0.995)
    opt_i.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    it = E.InitTrainer(init_net, w_m=5.0, w_phys=2.0)
    it.compile(optimizer=opt_i, jit_compile=True)
    ds_i = E.make_init_dataset(X[tr_init_idx], tr_src["sources"][trusted_all], np.ones(len(tr_init_idx), bool),
                               tr_src["log_range"][trusted_all], aug, BS, seed)
    hio = E.StaticMultiStartHIOLayer(name=f"hio_{TAG}", **cfg["hio_cfg"])

    @tf.function(jit_compile=True)
    def run12(xb):
        io = init_net(xb, training=False)
        s, e = hio([xb, io["s0"], io["log_range"]])
        return s, e, io["log_range"]

    def probe(x):
        es, ms = [], []
        for st in range(0, len(x), 1024):
            idx = np.arange(st, st + 1024).clip(max=len(x) - 1)
            n = min(1024, len(x) - st)
            _, e, m = run12(tf.constant(x[idx]))
            es.append(e.numpy()[:n, 0]); ms.append(m.numpy()[:n, 0])
        return np.concatenate(es), np.concatenate(ms)

    class Stage1Log(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            row = {"epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()}, "lr": float(opt_i.learning_rate)}
            if epoch % 2 == 1 or epoch < 6:
                e_tr, mh_tr = probe(xs_tr)
                e_va, mh_va = probe(X_va)
                row.update({"fit_err_train": float(np.median(e_tr)), "fit_err_val": float(np.median(e_va)),
                            "m_mae_train": float(np.mean(np.abs(mh_tr - m_tr))), "m_mae_val": float(np.mean(np.abs(mh_va - m_va)))})
            log["stage1"].append(row)
            print("s1", json.dumps(row), flush=True)

    it.fit(ds_i, steps_per_epoch=steps_i, epochs=EPOCHS, verbose=0,
           callbacks=[keras.callbacks.SwapEMAWeights(swap_on_epoch=True), Stage1Log()])
    opt_i.finalize_variable_values(init_net.trainable_variables)
    init_net.trainable = False
    t1 = time.perf_counter()

    s_parts, e_parts = [], []
    for st in range(0, len(X_tr), 1024):
        sb, eb, _ = run12(tf.constant(X_tr[st:st + 1024]))
        s_parts.append(sb.numpy()); e_parts.append(eb.numpy())
    s_hio, e_hio = np.concatenate(s_parts), np.concatenate(e_parts)
    s_hio_tf, e_hio_tf = tf.constant(s_hio, tf.float32), tf.constant(e_hio, tf.float32)
    g_va, e_va = [], []
    for st in range(0, len(X_va), 1024):
        idx = np.arange(st, st + 1024).clip(max=len(X_va) - 1)
        n = min(1024, len(X_va) - st)
        sb, eb, _ = run12(tf.constant(X_va[idx]))
        g_va.append(sb.numpy()[:n]); e_va.append(eb.numpy()[:n])
    g_va, e_va = np.concatenate(g_va), np.concatenate(e_va)

    E.set_seeds(seed, deterministic=False)
    teacher_fn = E.load_2_teachers()
    cls_net = E.build_dual_hio_classifier(**cfg["cls_cfg"], name=f"cls_{TAG}")
    steps_c = math.ceil(len(tr_cls_idx) / BS)
    lr_c = keras.optimizers.schedules.CosineDecay(1e-4, EPOCHS * steps_c, alpha=0.0, warmup_target=1e-3, warmup_steps=5 * steps_c)
    opt_c = keras.optimizers.AdamW(lr_c, weight_decay=2e-4, use_ema=True, ema_momentum=0.995)
    opt_c.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    cls_net.compile(optimizer=opt_c, loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"], jit_compile=True)

    y_oh = keras.utils.to_categorical(y[tr_cls_idx], 9).astype(np.float32)
    y_smooth = (y_oh * 0.97 + 0.03 / 9.0).astype(np.float32)
    digits_tf = tf.constant(tr_src["sources"][keep_tr], tf.float32)
    x_tr_tf = tf.constant(X_tr, tf.float32)
    trust_tf = tf.constant(tr_src["error"][keep_tr] <= E.MAX_ROUND_TRIP, tf.bool)
    aug_cls = {k: v for k, v in aug.items() if k != "src_keep"}

    @tf.function(jit_compile=True)
    def chunk_b(g_clean, g_hio, e_hio, x_real, use, cseed):
        seeds = tf.random.experimental.stateless_split(cseed, num=14)
        b = tf.shape(g_clean)[0]
        keep = tf.random.stateless_uniform([b], seeds[10]) < 0.25
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = E.redraw(g_clean, seeds[:7], aug_cls)
        x_new = E.spectrum(g_new)
        e_clean = tf.random.stateless_uniform([b, 1], seeds[12], 0.002, 0.006)
        g_out = tf.where(do_aug[:, None, None], g_new, g_hio)
        x_out = tf.where(do_aug[:, None, None], x_new, x_real)
        e_out = tf.where(do_aug[:, None], e_clean, e_hio)
        flip = tf.random.stateless_uniform([b], seeds[9]) < 0.5
        g_out = tf.where(flip[:, None, None], tf.reverse(g_out, axis=[1, 2]), g_out)
        g_t = tf.where(do_aug[:, None, None], g_new, g_clean)
        return g_out, x_out, e_out, teacher_fn(g_t)

    def gen_b():
        rng_b = np.random.default_rng(100 + seed)
        ep = 0
        while True:
            order = rng_b.permutation(len(tr_cls_idx))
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

    @tf.function(jit_compile=True)
    def read(g, x, e):
        return cls_net([g, x, e], training=False)

    def acc_ce(g, x, e, yy):
        P = []
        for st in range(0, len(x), 1024):
            idx = np.arange(st, st + 1024).clip(max=len(x) - 1)
            n = min(1024, len(x) - st)
            P.append(read(tf.constant(g[idx]), tf.constant(x[idx]), tf.constant(e[idx])).numpy()[:n])
        P = np.concatenate(P)
        ok = P.argmax(1) == yy
        ce = -np.log(np.clip(P[np.arange(len(yy)), yy], 1e-12, 1))
        return ok, ce

    class Stage2Log(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            row = {"epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()}, "lr": float(opt_c.learning_rate)}
            ok, ce = acc_ce(s_hio, X_tr, e_hio, y_tr)
            row.update({"train_acc": float(ok.mean()), "train_ce": float(ce.mean())})
            ok, ce = acc_ce(g_va, X_va, e_va, y_va)
            row.update({"val_acc": float(ok.mean()), "val_ce": float(ce.mean()), "val_acc_nj": float(ok[clean_v].mean()),
                        "val_ce_nj": float(ce[clean_v].mean())})
            log["stage2"].append(row)
            print("s2", json.dumps(row), flush=True)

    sig_b = ((tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 32, 32], tf.float32), tf.TensorSpec([None, 1], tf.float32)),
             tf.TensorSpec([None, 9], tf.float32))
    cls_net.fit(tf.data.Dataset.from_generator(gen_b, output_signature=sig_b).prefetch(4), steps_per_epoch=steps_c, epochs=EPOCHS,
                verbose=0, callbacks=[keras.callbacks.SwapEMAWeights(swap_on_epoch=True), Stage2Log()])
    log["seconds"] = {"stage1": t1 - t0, "stage2": time.perf_counter() - t1}
    log["n"] = {"stage1_train": int(len(tr_init_idx)), "stage2_train": int(len(tr_cls_idx)), "probe_train": 4500, "val": int(len(va_idx))}
    with open(out_path, "w") as f:
        json.dump(log, f, indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
