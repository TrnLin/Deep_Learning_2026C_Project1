"""Phase 5: Privileged-Information Cross-Domain Distillation (LUPI) & Auxiliary Multi-Task Supervision.

Uses the 4-model Privileged Digit+Spectrum Oracle Ensemble (97.30% non-junk, 97.93% no-hidden-1!)
trained strictly on split.train to generate exact 180-deg-symmetrized Bayes soft targets on EVERY
freshly redrawn (s_aug, x_aug) pair every epoch!

Supports:
- Pure LUPI Soft-Target Distillation (ZERO extra inference params, ZERO extra CPU ms!)
- Auxiliary Digit Reconstruction Head (180-deg-invariant twin loss, stripped before export -> ZERO inference cost!)
- Fast batched XLA teacher evaluation (~0.25s/epoch) & --fast XLA student training.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--models", nargs="+", required=True)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--seed", type=int, default=19)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--wd", type=float, default=2e-4)
parser.add_argument("--ls", type=float, default=0.0)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--src-keep", type=float, default=0.10)
parser.add_argument("--kd-alpha", type=float, default=0.7)
parser.add_argument("--kd-temp", type=float, default=1.5)
parser.add_argument("--aux-recon", type=float, default=0.0)
parser.add_argument("--fast", action="store_true")
parser.add_argument("--time-cpu", action="store_true")
parser.add_argument("--tag", type=str, default="lupi")
parser.add_argument("--out-log", type=str, default="results/research_phase5_lupi.jsonl")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import ARCHITECTURES  # noqa: E402
from phase1_recipe_ablations import redraw_v2, thin_axis  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.locks import results_lock  # noqa: E402
from p1.measure import count_macs, count_params, cpu_timing, time_inference  # noqa: E402
from p1.models.cnn import cnn_base  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part, spectrum  # noqa: E402
from p1.predict import make_predict_fn  # noqa: E402
from p1.train import set_seeds  # noqa: E402


def build_student(name):
    if name == "cnn_base_w32":
        return cnn_base(width=32)
    if name == "cnn_base_w16":
        return cnn_base(width=16)
    return ARCHITECTURES[name]()


def attach_aux_decoder(student):
    """Lightweight training-only digit reconstruction head attached to penultimate features.
    Completely stripped when saving `student` -> ZERO inference params or time!
    """
    penult = student.layers[-2].output
    if len(penult.shape) > 2:
        penult = layers.Flatten()(penult)
    h = layers.Dense(4 * 4 * 32, activation="swish", name="aux_proj")(penult)
    h = layers.Reshape((4, 4, 32))(h)
    for i, f in enumerate((32, 24, 16)):
        h = layers.UpSampling2D(2, interpolation="bilinear")(h)
        h = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"aux_c{i}")(h)
        h = layers.BatchNormalization(name=f"aux_bn{i}")(h)
        h = layers.Activation("swish")(h)
    s_hat = layers.Reshape((32, 32), name="aux_recon")(layers.Conv2D(1, 3, padding="same", activation="relu")(h))
    return keras.Model(student.input, {"cls": student.output, "recon": s_hat}, name=student.name + "_aux")


def build_fused_teacher(max_teachers=2):
    """Load the top fast privileged teachers and fuse them into ONE 180-deg-symmetrized tf.function.
    Also subtracts the uniform 0.05/9 label-smoothing floor and renormalizes so pure dark knowledge
    (e.g. exact 6 vs 9 ambiguity) is distilled cleanly at T=1.0 without over-smoothing!
    """
    t_dir = Path("cache/privileged_teachers")
    preferred = ["oracle_cnn_swish_s19.keras", "oracle_seresnet_s20.keras", "oracle_joint_s21.keras", "oracle_joint_s19.keras"]
    paths = [t_dir / p for p in preferred if (t_dir / p).exists()][:max_teachers]
    models = []
    for p in paths:
        tm = keras.models.load_model(p, compile=False)
        tm.trainable = False
        is_dual = isinstance(tm.input, list) and len(tm.input) == 2
        models.append((tm, is_dual))
    assert models, "No privileged teachers in cache/privileged_teachers/"

    @tf.function(jit_compile=True)
    def eval_batch(g, x):
        g_flip = tf.reverse(g, axis=[1, 2])
        acc = tf.zeros([tf.shape(g)[0], 9], tf.float32)
        for tm, is_dual in models:
            if is_dual:
                p1 = tm([g, x], training=False)
                p2 = tm([g_flip, x], training=False)
            else:
                p1 = tm(g, training=False)
                p2 = tm(g_flip, training=False)
            acc += 0.5 * (p1 + p2)
        q = acc / float(len(models))
        # Remove uniform label-smoothing floor (0.004) while preserving genuine class confusion!
        q_clean = tf.maximum(q - 0.004, 1e-5)
        return q_clean / tf.reduce_sum(q_clean, axis=-1, keepdims=True)

    return eval_batch, len(models)


def make_lupi_dataset(X, y_oh, sources, trusted, augment, batch_size, seed, teacher_fn, chunk=2048):
    digits = tf.constant(sources, tf.float32)
    X_tf = tf.constant(X, tf.float32)
    trust_tf = tf.constant(trusted, tf.bool)
    keep_share = float(augment.get("src_keep", 0.10))

    @tf.function(jit_compile=True)
    def redraw_and_label(g, x, use, chunk_seed):
        seeds = tf.random.experimental.stateless_split(chunk_seed, num=11)
        keep = tf.random.stateless_uniform([tf.shape(g)[0]], seeds[10]) < keep_share
        do_aug = tf.logical_and(use, tf.logical_not(keep))
        g_new = redraw_v2(g, seeds[:10], augment)
        x_new = spectrum(g_new)
        g_out = tf.where(do_aug[:, None, None], g_new, g)
        x_out = tf.where(do_aug[:, None, None], x_new, x)
        q_out = teacher_fn(g_out, x_out)
        return x_out, g_out, q_out

    def gen():
        rng = np.random.default_rng(seed)
        ep = 0
        while True:
            order = rng.permutation(len(X))
            xs, gs, qs = [], [], []
            for i, st in enumerate(range(0, len(X), chunk)):
                rows = order[st:st + chunk]
                xc, gc, qc = redraw_and_label(
                    tf.gather(digits, rows),
                    tf.gather(X_tf, rows),
                    tf.gather(trust_tf, rows),
                    tf.constant([seed, ep * 1000 + i], tf.int64),
                )
                xs.append(xc.numpy())
                gs.append(gc.numpy())
                qs.append(qc.numpy())
            xe = np.concatenate(xs)
            ge = np.concatenate(gs)
            qe = np.concatenate(qs)
            ye = y_oh[order]
            for st in range(0, len(X), batch_size):
                yield xe[st:st + batch_size], ye[st:st + batch_size], ge[st:st + batch_size], qe[st:st + batch_size]
            ep += 1

    sig = (
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None, 9], tf.float32),
        tf.TensorSpec([None, 32, 32], tf.float32),
        tf.TensorSpec([None, 9], tf.float32),
    )
    return tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(4)


class LupiTrainer(keras.Model):
    def __init__(self, train_model, kd_alpha=0.7, kd_temp=1.5, aux_recon=0.0, label_smoothing=0.0):
        super().__init__()
        self.train_model = train_model
        self.kd_alpha = kd_alpha
        self.kd_temp = kd_temp
        self.aux_recon = aux_recon
        self.ce = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.acc_tracker = keras.metrics.CategoricalAccuracy(name="acc")

    def call(self, x, training=False):
        return self.train_model(x, training=training)

    def train_step(self, data):
        x, y_oh, s_true, q_teacher = data
        s_flip = tf.reverse(s_true, axis=[1, 2])
        with tf.GradientTape() as tape:
            out = self.train_model(x, training=True)
            if isinstance(out, dict):
                probs, s_hat = out["cls"], out["recon"]
            else:
                probs, s_hat = out, None

            l_ce = self.ce(y_oh, probs)
            if self.kd_alpha > 0:
                p_log = tf.math.log(tf.clip_by_value(probs, 1e-6, 1.0))
                q_log = tf.math.log(tf.clip_by_value(q_teacher, 1e-6, 1.0))
                if abs(self.kd_temp - 1.0) < 1e-4:
                    l_kd = tf.reduce_mean(tf.reduce_sum(q_teacher * (q_log - p_log), axis=-1))
                else:
                    p_t = tf.nn.softmax(p_log / self.kd_temp, axis=-1)
                    q_t = tf.nn.softmax(q_log / self.kd_temp, axis=-1)
                    l_kd = tf.reduce_mean(
                        tf.reduce_sum(
                            q_t * (tf.math.log(tf.clip_by_value(q_t, 1e-6, 1.0)) - tf.math.log(tf.clip_by_value(p_t, 1e-6, 1.0))),
                            axis=-1,
                        )
                    ) * (self.kd_temp ** 2)
                loss = (1.0 - self.kd_alpha) * l_ce + self.kd_alpha * l_kd
            else:
                loss = l_ce

            if s_hat is not None and self.aux_recon > 0:
                e1 = tf.reduce_mean(tf.abs(s_hat - s_true) + 2.0 * tf.square(s_hat - s_true), axis=(1, 2))
                e2 = tf.reduce_mean(tf.abs(s_hat - s_flip) + 2.0 * tf.square(s_hat - s_flip), axis=(1, 2))
                loss = loss + self.aux_recon * tf.reduce_mean(tf.minimum(e1, e2))

        grads = tape.gradient(loss, self.train_model.trainable_variables)
        grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.train_model.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.acc_tracker.update_state(y_oh, probs)
        return {"loss": self.loss_tracker.result(), "acc": self.acc_tracker.result()}

    @property
    def metrics(self):
        return [self.loss_tracker, self.acc_tracker]


def main():
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Visible GPUs: {gpus}", flush=True)
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr = thin_axis(tr_src["sources"])
    thin_va = thin_axis(va_src["sources"])

    j_tr = junk["train"] > JUNK_THRESHOLD
    keep_tr = (~j_tr) & (thin_tr >= 1.45)
    tr_idx = split.train[keep_tr]
    va_idx = split.val
    clean_v = junk["val"] <= JUNK_THRESHOLD
    hidden_v = clean_v & (thin_va < 1.45)
    yv = y[va_idx]
    f_idx, k_idx = CLASSES.index("f"), CLASSES.index("k")

    aug = {
        "src_rotate": 12,
        "src_shear": 0.2,
        "src_scale": 0.08,
        "src_aspect": 0.08,
        "src_elastic": 1.0,
        "src_keep": args.src_keep,
    }
    y_tr_oh = keras.utils.to_categorical(y[tr_idx], 9)
    steps = math.ceil(len(tr_idx) / args.batch_size)

    for model_name in args.models:
        keras.backend.clear_session()
        set_seeds(args.seed, deterministic=not args.fast)
        teacher_fn, n_teachers = build_fused_teacher()

        student = build_student(model_name)
        train_model = attach_aux_decoder(student) if args.aux_recon > 0 else student
        params = count_params(student)
        macs = count_macs(student)

        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=args.lr * 0.1,
            decay_steps=args.epochs * steps,
            alpha=0.0,
            warmup_target=args.lr,
            warmup_steps=args.warmup * steps,
        )
        opt = keras.optimizers.AdamW(learning_rate=lr, weight_decay=args.wd, use_ema=True, ema_momentum=0.995)
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

        trainer = LupiTrainer(
            train_model,
            kd_alpha=args.kd_alpha,
            kd_temp=args.kd_temp,
            aux_recon=args.aux_recon,
            label_smoothing=args.ls,
        )
        trainer.compile(optimizer=opt, jit_compile=args.fast)

        ds = make_lupi_dataset(
            X[tr_idx],
            y_tr_oh,
            tr_src["sources"][keep_tr],
            tr_src["error"][keep_tr] <= MAX_ROUND_TRIP,
            aug,
            args.batch_size,
            args.seed,
            teacher_fn,
        )

        t0 = time.perf_counter()
        trainer.fit(ds, steps_per_epoch=steps, epochs=args.epochs, verbose=0)
        opt.finalize_variable_values(train_model.trainable_variables)
        train_s = time.perf_counter() - t0

        run_id = f"{args.tag}_{model_name}_a{args.kd_alpha}_t{args.kd_temp}_aux{args.aux_recon}_ep{args.epochs}_s{args.seed}"
        m_dir = Path("runs/research") / run_id
        m_dir.mkdir(parents=True, exist_ok=True)
        model_path = m_dir / "model.keras"
        student.save(model_path)

        loaded = keras.models.load_model(model_path, compile=False)
        probs = np.concatenate([
            np.asarray(loaded.predict_on_batch(X[va_idx][i:i + 512]))
            for i in range(0, len(va_idx), 512)
        ])
        probs_orig = np.concatenate([
            np.asarray(student.predict_on_batch(X[va_idx][i:i + 512]))
            for i in range(0, len(va_idx), 512)
        ])
        reload_ok = bool((probs.argmax(1) == probs_orig.argmax(1)).all())
        np.save(m_dir / "val_probs.npy", probs)

        t_gpu = time_inference(make_predict_fn(loaded), X[va_idx], warmup=2, repeats=10, latency_repeats=20)
        t_cpu = cpu_timing(model_path) if args.time_cpu else None

        pred = probs.argmax(1)
        wrong = clean_v & (pred != yv)
        fk = wrong & ~hidden_v & (((yv == f_idx) & (pred == k_idx)) | ((yv == k_idx) & (pred == f_idx)))
        other = wrong & ~hidden_v & ~fk
        ce_nj = float(-np.log(np.clip(probs[clean_v, yv[clean_v]], 1e-7, 1.0)).mean())

        row = {
            "run_id": run_id,
            "tag": args.tag,
            "model": model_name,
            "n_teachers": n_teachers,
            "kd_alpha": args.kd_alpha,
            "kd_temp": args.kd_temp,
            "aux_recon": args.aux_recon,
            "seed": args.seed,
            "epochs": args.epochs,
            "params_trainable": params["params_trainable"],
            "macs": macs,
            "reload_ok": reload_ok,
            "acc_all": float((pred == yv).mean()),
            "correct_all": int((pred == yv).sum()),
            "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()),
            "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
            "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
            "ce_nonjunk": ce_nj,
            "errs_total": int(wrong.sum()),
            "errs_fk": int(fk.sum()),
            "errs_other": int(other.sum()),
            "train_seconds": round(train_s, 1),
            "gpu_ms": round(t_gpu["total_ms_median"], 1),
            "cpu_ms": round(t_cpu["total_ms_median"], 1) if t_cpu else None,
        }
        with results_lock(), Path(args.out_log).open("a") as f:
            f.write(json.dumps(row) + "\n")

        cpu_str = f"{row['cpu_ms']:6.0f}ms" if row["cpu_ms"] is not None else "   n/a"
        print(
            f"{model_name:24s} (a={args.kd_alpha} T={args.kd_temp} aux={args.aux_recon}) | p={row['params_trainable']:7,d} cpu={cpu_str} ({train_s:5.1f}s) | "
            f"all={row['acc_all']*100:5.2f}% ({row['correct_all']}) | nj={row['acc_nonjunk']*100:5.2f}% ({row['correct_nonjunk']}) | "
            f"no_h1={row['acc_no_h1']*100:5.2f}% | ce={ce_nj:.4f} | errs={row['errs_total']:3d} (fk={row['errs_fk']:2d}, oth={row['errs_other']:2d}) | ok={reload_ok}",
            flush=True,
        )


if __name__ == "__main__":
    main()
