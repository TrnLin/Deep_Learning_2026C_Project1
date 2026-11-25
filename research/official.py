"""Finalists through the project's own pipeline (p1.runner: deterministic, logged in results/runs.jsonl, timed).
Usage: official.py --gpu G --tag t --width W --cps 2,1,1 --epochs E --seed S   (--tag is only for the scheduler)"""
import argparse, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); os.chdir(ROOT)
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int); ap.add_argument("--tag"); ap.add_argument("--width", type=int, default=32)
ap.add_argument("--cps", default="2,2,1"); ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--seed", type=int, default=19)
a = ap.parse_args()
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
from p1.config import select_gpu
select_gpu(a.gpu)
from p1.runner import ExperimentConfig, prepare_data, run_once
SRC = {"src_rotate": 12, "src_shear": 0.2, "src_scale": 0.08, "src_aspect": 0.08, "src_elastic": 1.0}
args = {"width": a.width}
if a.cps != "2,2,1":
    args["convs_per_stage"] = [int(c) for c in a.cps.split(",")]
cfg = ExperimentConfig("cnn_base", args, seed=a.seed, schedule="cosine", epochs=a.epochs, label_smoothing=0.05,
                       augment=SRC, tags=["overnight-search", f"epochs:{a.epochs}"],
                       notes="Overnight search finalist (research/NOTES.md): longer training and/or fewer convolutions.")
row = run_once(cfg, prepare_data())
print(row["run_id"], row["val"]["acc_all"], row["params_trainable"], row["timing_cpu"]["total_ms_median"])
