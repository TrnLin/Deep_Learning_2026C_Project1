"""Dual-view CNN (spectrum + approximate source autocorrelation), trained like the incumbent final model.

Every setting except the model is copied from exports/final_model.json (read only): source-domain augmentation,
label smoothing, 100-epoch cosine (p1.runner.PROTOCOL), the junk-cleaned training split, split seed 19. The runs
go through p1.runner, so validation accuracy is logged on all 4,500 images and on the non-junk subset, the
hold-out test split is never read, and nothing under exports/ is written.

    # checks only: graph vs NumPy FFT, save/reload, contract, parameter count; no training, nothing logged
    PYTHONPATH=src .venv/bin/python scripts/run_dual_autocorr.py --check

    # the three protocol seeds on two GPUs (skips seeds already in results/runs.jsonl)
    PYTHONPATH=src .venv/bin/python scripts/run_dual_autocorr.py --seeds 19 20 21 --gpus 0 1
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def incumbent():
    final = json.loads((ROOT / "exports" / "final_model.json").read_text())
    assert final["model"] == "cnn_base" and final["epochs"] == 100 and final["schedule"] == "cosine"
    return {"augment": final["augment"], "label_smoothing": final["label_smoothing"]}


def configs(seeds, model_args):
    from p1.runner import PROTOCOL, ExperimentConfig

    return [ExperimentConfig("cnn_dual_ac", dict(model_args), seed=s, **PROTOCOL, **incumbent(),
                             tags=["dual_view:autocorr", "novel:2026-11-28"],
                             notes="spectrum + approximate source autocorrelation, two cnn_base stacks, "
                                   "flatten heads concatenated; incumbent augmentation and label smoothing")
            for s in seeds]


def check(model_args):
    """Cheap verification on CPU: no training, nothing logged."""
    from p1.config import select_gpu

    select_gpu(None)
    import tempfile

    import keras
    import numpy as np

    from p1.config import find_root
    from p1.data import load_data, make_split
    from p1.measure import count_params
    from p1.models import build_model
    from p1.models.cnn import AUTOCORR_LOG_RANGE, autocorrelation_view

    X, letters = load_data(find_root() / "student_dataset.npz")
    split = make_split(letters)
    x = X[split.train[:64]]

    # 1. The frozen-Dense autocorrelation equals the NumPy one (before standardisation).
    inp = keras.Input((32, 32))
    view = autocorrelation_view(inp)
    transform = keras.Model(inp, view)
    raw = keras.Model(inp, transform.get_layer("autocorr_lags").output)
    got = raw.predict(x, verbose=0)
    magnitude = np.expm1(AUTOCORR_LOG_RANGE * x.astype(np.float64))
    want = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(magnitude ** 2, axes=(1, 2))).real, axes=(1, 2)) * 1024
    rel = np.abs(got - want).max() / np.abs(want).max()
    print(f"autocorrelation vs numpy: max relative error {rel:.2e}")
    assert rel < 1e-4, rel
    centre = got[:, 16, 16]
    assert np.all(centre >= got.reshape(len(got), -1).max(axis=1) * (1 - 1e-5)), "zero lag must be the peak"

    # 2. Contract, parameters, save/reload identity.
    model = build_model("cnn_dual_ac", **model_args)
    print(model.name, count_params(model))
    p = model.predict(x, verbose=0)
    assert p.shape == (64, 9) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.keras"
        model.save(path)
        again = keras.models.load_model(path, compile=False)  # safe_mode default: built-in layers only
        assert np.array_equal(again.predict(x, verbose=0), p), "reload changed predictions"
    print("configs that a run would log:")
    for cfg in configs((19, 20, 21), model_args):
        print(" ", cfg.config_hash(), cfg.seed, cfg.model_args, cfg.augment, cfg.label_smoothing, cfg.epochs,
              cfg.schedule, "junk_threshold", cfg.junk_threshold)
    print("check OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--ac-width", type=int, default=16)
    parser.add_argument("--check", action="store_true", help="verify the model; no training")
    parser.add_argument("--dry-run", action="store_true", help="print the per-GPU plan; no training")
    args = parser.parse_args()
    model_args = {"width": args.width, "ac_width": args.ac_width}
    if args.check:
        check(model_args)
        return
    from p1.parallel import plan, run_parallel

    cfgs = configs(args.seeds, model_args)
    if args.dry_run:
        for g, share in plan(cfgs, tuple(args.gpus)).items():
            print(f"GPU {g}:", [(c.seed, c.config_hash()) for c in share])
        return
    codes = run_parallel(cfgs, gpus=tuple(args.gpus))
    print("worker exit codes:", codes)
    sys.exit(max(codes.values(), default=0))


if __name__ == "__main__":
    main()
