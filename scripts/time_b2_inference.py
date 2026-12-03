"""Time the submitted B2 file under the timing settings that Section 7.5 of the report compares.

    python3 scripts/time_b2_inference.py            # every setting, each in its own fresh process

Each setting runs second_proposal_hio.predict_fn on the 4,500 validation images in a new process:
the first call (cold start, includes graph tracing and, on the GPU, XLA compilation) is recorded on its own, one
more warm-up call follows, then the median and interquartile range of the timed calls; single-image latency is the
median of 50 calls after 2 warm-up calls. CPU settings hide the GPU and either keep TensorFlow's default threads
(as p1.measure does for every Section 6 CPU time) or fix the intra-op threads (inter-op 2).
The labels of the first timed call are scored, because B2's labels depend on device and batch size.
Only the validation part is read. Results go to results/b2-inference-timing.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "submission" / "s4043097_project1_model.keras"
OUT = REPO / "results" / "b2-inference-timing.json"
SETTINGS = {  # name: (device, batch size, intra-op threads or None, timed calls)
    "gpu_b1024": ("gpu", 1024, None, 20),
    "gpu_b128": ("gpu", 128, None, 20),
    "cpu_default_b1024": ("cpu", 1024, None, 10),  # TensorFlow's default threads, as p1.measure (Section 6)
    "cpu64_b1024": ("cpu", 1024, 64, 10),
    "cpu12_b128": ("cpu", 128, 12, 10),
}


def worker(name):
    device, batch, threads, repeats = SETTINGS[name]
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if device == "gpu" else ""
    if threads:
        os.environ["TF_NUM_INTRAOP_THREADS"] = str(threads)
        os.environ["TF_NUM_INTEROP_THREADS"] = "2"
        os.environ["OMP_NUM_THREADS"] = str(threads)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "exports" / "second_proposal_model")]
    import keras
    import numpy as np
    import tensorflow as tf

    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    import second_proposal_hio
    from p1.data import load_data, make_split
    from p1.measure import environment_info

    X, y = load_data(REPO / "student_dataset.npz")
    split = make_split(y)
    assert split.fingerprint() == "ce1ae4ceb3b1"
    Xv, yv = X[split.val].astype(np.float32), np.asarray(y)[split.val]
    model = keras.models.load_model(MODEL, compile=False)
    run = lambda images: second_proposal_hio.predict_fn(model, images, batch_size=batch)  # noqa: E731

    t0 = time.perf_counter()
    run(Xv)
    first = time.perf_counter() - t0
    run(Xv)
    calls, letters = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = run(Xv)
        calls.append(time.perf_counter() - t0)
        letters = out if letters is None else letters
    one = Xv[:1]
    for _ in range(2):
        run(one)
    single = []
    for _ in range(50):
        t0 = time.perf_counter()
        run(one)
        single.append(time.perf_counter() - t0)
    q1, med, q3 = np.percentile(calls, [25, 50, 75])
    env = environment_info()
    return {"device": env["gpu"] if device == "gpu" else env["cpu"], "batch_size": batch,
            "intra_op_threads": threads, "inter_op_threads": 2 if threads else None,
            "n_images": len(Xv), "warmup_calls": 2, "timed_calls": repeats,
            "first_call_s": round(first, 3), "total_s_median": round(float(med), 4),
            "total_s_iqr": round(float(q3 - q1), 4), "ms_per_image": round(1000 * float(med) / len(Xv), 4),
            "latency_ms_median": round(1000 * float(np.median(single)), 2), "latency_calls": 50,
            "correct": int((letters == yv).sum()), "keras": env["keras"], "tensorflow": env["tensorflow"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", choices=sorted(SETTINGS))
    parser.add_argument("--only", nargs="+", choices=sorted(SETTINGS), help="run these settings, keep the others")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker)))
        return
    out = {"what": __doc__.strip().splitlines()[0], "model": str(MODEL.relative_to(REPO)),
           "protocol": " ".join(__doc__.split("\n\n")[1].split()), "settings": {}}
    if args.only and OUT.exists():
        out["settings"] = json.loads(OUT.read_text())["settings"]
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
    for name in args.only or SETTINGS:  # one at a time, so no two settings share the machine
        res = subprocess.run([sys.executable, __file__, "--worker", name], env=env, capture_output=True, text=True)
        if res.returncode:
            sys.exit(res.stderr[-3000:])
        out["settings"][name] = json.loads(res.stdout.strip().splitlines()[-1])
        print(name, out["settings"][name])
    out["settings"] = {k: out["settings"][k] for k in SETTINGS if k in out["settings"]}
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
