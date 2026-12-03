"""Record the software and hardware behind the B2 results, for report Section 8.4 (Table T8.2).

Run with the project venv:  .venv/bin/python scripts/record_environment.py
Writes results/b2-environment.json. Reads versions and hashes only: no model is run and no data is loaded.
"""

import datetime
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # build info only; do not take a GPU
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "b2-environment.json"
PACKAGES = [
    "tensorflow", "keras", "numpy", "scikit-learn", "scipy", "matplotlib", "pandas", "seaborn", "h5py",
    "nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12", "nvidia-cublas-cu12", "nvidia-cufft-cu12", "nvidia-cusolver-cu12",
    "jupyterlab", "ipykernel", "nbconvert",
]
HASHED = ["submission/s4043097_project1_model.keras", "submission/s4043097_project1_reduced_notebook.ipynb",
          "requirements.txt"]


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def os_release():
    fields = dict(line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
    return fields.get("PRETTY_NAME", "").strip('"')


def cpu():
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    mem_kb = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal")))
    return {"model": model, "logical_cpus": os.cpu_count(), "ram_gib": round(mem_kb / 2**20, 1)}


def gpus():
    query = "--query-gpu=name,driver_version,memory.total,compute_cap"
    try:
        out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    keys = ["name", "driver", "memory", "compute_capability"]
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in out.strip().splitlines()]


def main():
    import tensorflow as tf

    record = {
        "what": "Software and hardware behind the B2 results (report Section 8.4, Table T8.2). Versions are read "
                "from the environment that ran this script; the GPU and driver from nvidia-smi.",
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "packages": {name: version(name) for name in PACKAGES},
        "tensorflow_build": {k: v for k, v in tf.sysconfig.get_build_info().items()
                             if k in ("cuda_version", "cudnn_version", "is_cuda_build")},
        "os": {"name": os_release(), "kernel": platform.release()},
        "cpu": cpu(),
        "gpus": gpus(),
        "sha256": {path: sha256(path) for path in HASHED},
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
