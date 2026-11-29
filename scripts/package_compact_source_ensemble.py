"""Package two fixed width-16 source classifiers and score them with a shared reconstruction.

From the project root, run PYTHONPATH=src python scripts/package_compact_source_ensemble.py SOURCE_RUNS --gpu 0
after training width-16 seeds 19 and 20. SRC contains seed-19.keras and seed-20.keras. Inputs to the
exported network are centred sources. Use p1.source_predict.make_spectrum_predict_fn(model) for raw spectra.
"""
import argparse
import json
from pathlib import Path

from p1.config import select_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_runs", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    select_gpu(args.gpu)

    import keras
    import numpy as np
    from scipy.stats import binomtest

    from p1.data import encode_labels
    from p1.locks import timing_exclusive
    from p1.measure import count_params
    from p1.predict import predict_proba
    from p1.runner import prepare_data
    from p1.source_predict import make_spectrum_predict_fn

    data = prepare_data()
    assert data.split.fingerprint() == "ce1ae4ceb3b1"
    images, truth = data.X[data.split.val], data.y[data.split.val]
    clean = ~data.val_junk_flags()
    source = keras.Input((32, 32), name="centred_source")
    members = []
    for seed in (19, 20):
        net = keras.models.load_model(args.source_runs / f"seed-{seed}.keras", compile=False)
        net.name = f"source_w16_seed{seed}"
        members.append(net(source, training=False))
    ensemble = keras.Model(source, keras.layers.Average()(members), name="source_w16_seed19_20")
    assert ensemble.count_params() <= 100000
    output = Path("exports/source_w16_seed19_20.keras")
    ensemble.save(output)
    loaded = keras.models.load_model(output, compile=False)
    incumbent = keras.models.load_model("exports/s4043097_project1_model.keras", compile=False)
    base_ok = predict_proba(incumbent, images).argmax(1) == truth
    print(f"Scoring {loaded.count_params():,} parameters on {len(images):,} raw spectra", flush=True)
    with timing_exclusive():
        pred = encode_labels(make_spectrum_predict_fn(loaded)(images))
    print("Finished reconstruction and classification", flush=True)
    ok = pred == truth
    fixed, lost = int((ok & ~base_ok).sum()), int((base_ok & ~ok).sum())
    # Empirical paired bootstrap. Counts of -1, 0, +1 reproduce resampling validation images together.
    rng = np.random.default_rng(19)
    draws = rng.multinomial(len(ok), [lost / len(ok), 1 - (lost + fixed) / len(ok), fixed / len(ok)], 20000)
    delta_interval = np.quantile(100 * (draws[:, 2] - draws[:, 0]) / len(ok), [0.025, 0.975])
    result = dict(model=str(output), seeds=[19, 20], epochs_per_member=100,
                  preprocessing="Fresh phase retrieval from raw validation spectra, once per image for both members.",
                  split=data.split.fingerprint(), n=len(ok), correct=int(ok.sum()), acc_all=float(ok.mean()),
                  n_nonjunk=int(clean.sum()), acc_nonjunk=float(ok[clean].mean()), **count_params(loaded),
                  reference="submitted seed-19 spectrum CNN", reference_correct=int(base_ok.sum()),
                  fixed=fixed, lost=lost, delta_points=float(100*(ok.mean()-base_ok.mean())),
                  paired_bootstrap_ci95_points=delta_interval.tolist(),
                  mcnemar_p=float(binomtest(fixed, fixed+lost).pvalue) if fixed+lost else 1.0)
    Path("results/compact-source-pair-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
