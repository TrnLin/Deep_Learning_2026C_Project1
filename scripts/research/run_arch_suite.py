"""Phase 2 & 3 Architecture Benchmark Runner.

Usage:
    PYTHONPATH=src:scripts/research python -u scripts/research/run_arch_suite.py \
        --gpu 0 --models cnn_modern_w32 dual_logac_w24 ... \
        --epochs 200 --seed 19 --src-keep 0.15 --drop-hidden1 --use-ema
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
parser.add_argument("--ls", type=float, default=0.05)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--src-keep", type=float, default=0.15)
parser.add_argument("--drop-hidden1", action="store_true")
parser.add_argument("--use-ema", action="store_true")
parser.add_argument("--redraw-v2", action="store_true")
parser.add_argument("--time-cpu", action="store_true")
parser.add_argument("--fast", action="store_true", help="Non-deterministic + XLA jit_compile for 3x faster exploration sweeps")
parser.add_argument("--tag", type=str, default="arch_sweep")
parser.add_argument("--out-log", type=str, default="results/research_arch_sweep.jsonl")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import ARCHITECTURES  # noqa: E402
from phase1_recipe_ablations import make_dataset_v2, thin_axis  # noqa: E402

from p1.config import CLASSES, JUNK_THRESHOLD  # noqa: E402
from p1.data import encode_labels, load_data, make_split  # noqa: E402
from p1.junk import junk_scores_for_split  # noqa: E402
from p1.locks import results_lock  # noqa: E402
from p1.measure import count_macs, count_params, cpu_timing, time_inference  # noqa: E402
from p1.phase import MAX_ROUND_TRIP, sources_for_part  # noqa: E402
from p1.predict import make_predict_fn  # noqa: E402
from p1.train import set_seeds  # noqa: E402


def main():
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Visible GPUs (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}): {gpus}", flush=True)
    if args.gpu and not gpus:
        raise RuntimeError("GPU requested but none visible!")
    X, letters = load_data("student_dataset.npz")
    split = make_split(letters)
    y = encode_labels(letters)
    junk = junk_scores_for_split(X, letters, split)
    tr_src = sources_for_part(X, split, "train")
    va_src = sources_for_part(X, split, "val")
    thin_tr = thin_axis(tr_src["sources"])
    thin_va = thin_axis(va_src["sources"])

    j_tr = junk["train"] > JUNK_THRESHOLD
    keep_tr = (~j_tr) & (thin_tr >= 1.45) if args.drop_hidden1 else (~j_tr)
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
    if args.redraw_v2:
        aug.update({"src_subshift": 0.5, "src_gain_jitter": 0.25, "src_stroke": 0.03})

    y_tr_oh = keras.utils.to_categorical(y[tr_idx], 9)
    steps = math.ceil(len(tr_idx) / args.batch_size)
    out_dir = Path("runs/research")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.out_log)

    for model_name in args.models:
        keras.backend.clear_session()
        set_seeds(args.seed, deterministic=not args.fast)
        model = ARCHITECTURES[model_name]()
        params = count_params(model)
        macs = count_macs(model)

        if args.warmup > 0:
            lr = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=args.lr * 0.1,
                decay_steps=args.epochs * steps,
                alpha=0.0,
                warmup_target=args.lr,
                warmup_steps=args.warmup * steps,
            )
        else:
            lr = keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=args.epochs * steps, alpha=0.0)

        opt = keras.optimizers.AdamW(
            learning_rate=lr,
            weight_decay=args.wd,
            use_ema=args.use_ema,
            ema_momentum=0.995 if args.use_ema else 0.99,
        )
        opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
        model.compile(
            optimizer=opt,
            loss=keras.losses.CategoricalCrossentropy(label_smoothing=args.ls),
            metrics=["accuracy"],
            jit_compile=args.fast,
        )

        ds = make_dataset_v2(
            X[tr_idx],
            y_tr_oh,
            aug,
            args.batch_size,
            args.seed,
            tr_src["sources"][keep_tr],
            tr_src["error"][keep_tr] <= MAX_ROUND_TRIP,
        )
        t0 = time.perf_counter()
        model.fit(ds, steps_per_epoch=steps, epochs=args.epochs, verbose=0)
        if args.use_ema:
            opt.finalize_variable_values(model.trainable_variables)
        train_s = time.perf_counter() - t0

        run_id = f"{args.tag}_{model_name}_ep{args.epochs}_s{args.seed}"
        m_dir = out_dir / run_id
        m_dir.mkdir(parents=True, exist_ok=True)
        model_path = m_dir / "model.keras"
        model.save(model_path)

        loaded = keras.models.load_model(model_path, compile=False)
        probs = np.concatenate([
            np.asarray(loaded.predict_on_batch(X[va_idx][i:i + 512]))
            for i in range(0, len(va_idx), 512)
        ])
        probs_orig = np.concatenate([
            np.asarray(model.predict_on_batch(X[va_idx][i:i + 512]))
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
            "seed": args.seed,
            "epochs": args.epochs,
            "src_keep": args.src_keep,
            "drop_hidden1": args.drop_hidden1,
            "use_ema": args.use_ema,
            "redraw_v2": args.redraw_v2,
            "wd": args.wd,
            "ls": args.ls,
            "params_trainable": params["params_trainable"],
            "params_total": params["params_total"],
            "macs": macs,
            "reload_ok": reload_ok,
            "acc_all": float((pred == yv).mean()),
            "correct_all": int((pred == yv).sum()),
            "acc_nonjunk": float((pred[clean_v] == yv[clean_v]).mean()),
            "correct_nonjunk": int((pred[clean_v] == yv[clean_v]).sum()),
            "acc_no_h1": float((pred[clean_v & ~hidden_v] == yv[clean_v & ~hidden_v]).mean()),
            "ce_nonjunk": ce_nj,
            "errs_total": int(wrong.sum()),
            "errs_h1": int((wrong & hidden_v).sum()),
            "errs_fk": int(fk.sum()),
            "errs_other": int(other.sum()),
            "train_seconds": round(train_s, 1),
            "gpu_ms": round(t_gpu["total_ms_median"], 1),
            "cpu_ms": round(t_cpu["total_ms_median"], 1) if t_cpu else None,
        }
        with results_lock(), log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

        cpu_str = f"{row['cpu_ms']:6.0f}ms" if row["cpu_ms"] is not None else "   n/a"
        print(
            f"{model_name:24s} | p={row['params_trainable']:7,d} M={macs/1e6:5.1f} cpu={cpu_str} ({train_s:5.1f}s) | "
            f"all={row['acc_all']*100:5.2f}% ({row['correct_all']}) | nj={row['acc_nonjunk']*100:5.2f}% ({row['correct_nonjunk']}) | "
            f"no_h1={row['acc_no_h1']*100:5.2f}% | ce={ce_nj:.4f} | errs={row['errs_total']:3d} (fk={row['errs_fk']:2d}, oth={row['errs_other']:2d}) | ok={reload_ok}",
            flush=True,
        )


if __name__ == "__main__":
    main()
