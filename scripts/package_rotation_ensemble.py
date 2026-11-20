"""Package and benchmark the three rotation-trained CNNs. Run with PYTHONPATH=src.

Usage: python scripts/package_rotation_ensemble.py PROJECT_WITH_RUNS
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "cnn_w32_rotation_ensemble.keras"


def package(project, staging):
    import keras
    import numpy as np

    from evaluate_rotation_ensemble import RUNS
    from p1.data import decode_labels, load_data, make_split
    from p1.predict import predict_proba

    images, letters = load_data(project / "student_dataset.npz")
    split = make_split(letters)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    images, letters = images[split.val], letters[split.val]
    inputs = keras.Input((32, 32), name="spectrum")
    outputs, probabilities = [], []
    for seed, run in RUNS.items():
        member = keras.models.load_model(project / "runs" / run / "model.keras", compile=False)
        member.name = f"cnn_seed_{seed}"
        probabilities.append(predict_proba(member, images, 128))
        outputs.append(member(inputs, training=False))
        if seed == 21:
            member.save(staging / "single.keras")
    ensemble = keras.Model(inputs, keras.layers.Average()(outputs), name="rotation_ensemble")
    ensemble.save(staging / NAME)
    (staging / "members.json").write_text(json.dumps(RUNS))
    reference = np.mean(probabilities, axis=0)
    np.savez(staging / "validation.npz", images=images, labels=letters, reference=reference)
    assert np.sum(decode_labels(reference.argmax(axis=1)) == letters) == 3916


def benchmark(staging):
    # Execute Cell 2 before loading validation data or importing project modules.
    import runpy
    cell = runpy.run_path(str(staging / "ensemble_cell2.py"))

    import keras
    import numpy as np
    from p1.data import decode_labels
    from p1.measure import environment_info, time_inference
    from p1.predict import make_predict_fn, predict_proba

    with np.load(staging / "validation.npz") as val:
        images, letters, reference = val["images"], val["labels"], val["reference"]
    result = {"environment": environment_info(),
              "tf_threads": {k: os.environ.get(k) for k in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")}}
    for name, file in [("single", "single.keras"), ("ensemble", NAME)]:
        if name == "ensemble":
            model = cell["model"]
        else:
            model = keras.models.load_model(staging / file, compile=False)
        predict = make_predict_fn(model, 128)
        timing = time_inference(predict, images)
        timing["batch_size"] = 128  # time_inference defaults its metadata to the project batch of 1024.
        predictions = predict(images)
        result[name] = dict(bytes=(staging / file).stat().st_size, parameters=model.count_params(),
                            correct=int(np.sum(predictions == letters)), timing=timing)
        if name == "ensemble":
            actual = predict_proba(model, images, 128)
            error = float(np.max(np.abs(actual - reference)))
            disagreements = int(np.sum(predictions != decode_labels(reference.argmax(axis=1))))
            result[name].update(max_abs_probability_error=error, label_disagreements=disagreements)
            standalone = cell["predict_fn"](images)
            np.testing.assert_array_equal(standalone, predictions)
            assert standalone.shape == (4500,) and standalone.dtype.kind == "U"
            assert cell["predict_fn"](images[:0]).shape == (0,)
            members = [model.get_layer(f"cnn_seed_{seed}") for seed in (19, 20, 21)]
            local_mean = np.mean([predict_proba(m, images, 128) for m in members], axis=0)
            np.testing.assert_allclose(actual, local_mean, atol=1e-5, rtol=1e-5)
            np.testing.assert_array_equal(actual.argmax(axis=1), local_mean.argmax(axis=1))
            result[name]["same_device_max_abs_error"] = float(np.abs(actual - local_mean).max())
            if result["environment"]["gpu"]:
                np.testing.assert_allclose(actual, reference, atol=1e-5, rtol=1e-5)
                assert disagreements == 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        staging = Path(folder)
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TF_CPP_MIN_LOG_LEVEL="3",
                   TF_FORCE_GPU_ALLOW_GROWTH="true")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        script = str(Path(__file__).resolve())
        subprocess.run([sys.executable, script, "--build", args.project.resolve(), staging],
                       env=dict(env, CUDA_VISIBLE_DEVICES=gpu), check=True)
        shutil.copyfile(ROOT / "exports/ensemble_cell2.py", staging / "ensemble_cell2.py")
        results = {"split": "ce1ae4ceb3b1", "run_ids": json.loads((staging / "members.json").read_text()), "warmup": 2,
                   "batch_repeats": 20, "latency_repeats": 50}
        for device, visible in [("gpu", gpu), ("cpu", "")]:
            raw = subprocess.check_output([sys.executable, script, "--measure", staging],
                                         env=dict(env, CUDA_VISIBLE_DEVICES=visible),
                                         cwd=staging, text=True)
            result = json.loads(raw)
            if bool(result["environment"]["gpu"]) != (device == "gpu"):
                raise RuntimeError(f"unexpected device for {device} benchmark")
            results[device] = result
        shutil.copyfile(staging / NAME, ROOT / "exports" / NAME)
        (ROOT / "results/ensemble-package-validation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--build"]:
        package(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1:2] == ["--measure"]:
        print(json.dumps(benchmark(Path(sys.argv[2]))))
    else:
        main()
