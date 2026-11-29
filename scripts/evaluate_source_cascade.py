"""Time the fixed 0.25-margin cascade on raw validation spectra, including phase retrieval.

Run after training the source models: PYTHONPATH=src python scripts/evaluate_source_cascade.py --gpu 0
The reference checkpoints live in runs/ under the IDs in hybrid_cnn_source.json.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from p1.config import select_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    select_gpu(args.gpu)

    import keras
    import numpy as np

    from p1.locks import timing_exclusive
    from p1.predict import predict_proba
    from p1.runner import prepare_data
    from p1.source_predict import predict_cascade

    data = prepare_data()
    images, truth = data.X[data.split.val], data.y[data.split.val]
    clean = ~data.val_junk_flags()
    manifest = json.loads(Path("results/hybrid_cnn_source.json").read_text())
    assert data.split.fingerprint() == manifest["split"]
    required = [Path(f"runs/source_cnn/seed-{s}.keras") for s in (19, 20, 21)]
    required.extend(Path("runs") / run / "model.keras" for run in manifest["member_run_ids"].values())
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing trained model(s): " + ", ".join(missing))
    rows = []
    for seed in (19, 20, 21):
        run_id = manifest["member_run_ids"][str(seed)]
        spectrum = keras.models.load_model(Path("runs") / run_id / "model.keras", compile=False)
        source = keras.models.load_model(f"runs/source_cnn/seed-{seed}.keras", compile=False)
        base_ok = predict_proba(spectrum, images).argmax(1) == truth
        with timing_exclusive():
            start = perf_counter()
            p, routed = predict_cascade(images, spectrum, source)
            seconds = perf_counter() - start
        ok = p.argmax(1) == truth
        assert np.array_equal(ok[~routed], base_ok[~routed])
        rows.append(dict(seed=seed, incumbent_run=run_id, routed=int(routed.sum()),
                         incumbent_correct=int(base_ok.sum()), correct=int(ok.sum()), clean_correct=int(ok[clean].sum()),
                         fixed=int((ok & ~base_ok).sum()), lost=int((~ok & base_ok).sum()), seconds=seconds))
        print(rows[-1], flush=True)
    result = dict(split=manifest["split"], margin=0.25, n=len(images), n_clean=int(clean.sum()), rows=rows,
                  timing="Single end-to-end call on validation per model. Spectrum model warmed, includes subset-specific reconstruction and source CNN tracing.")
    Path("results/source-cascade-validation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
