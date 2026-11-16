"""Run a list of configurations on several GPUs at once: one worker process per GPU.

Each worker sees one GPU and calls run_once() on its share, so configurations already in the results log are
skipped. Timings stay clean because measuring takes p1.locks.timing_exclusive(), which pauses the other
workers at their next epoch boundary. Configurations are shared out longest first to the least-loaded GPU,
by epoch budget (epochs take about the same time for every model in this project).

    from p1.parallel import run_parallel
    run_parallel(configs, gpus=(0, 1))   # blocks until every worker has finished; logs in runs/_parallel/

TensorFlow reserves all memory of a GPU it uses, so call this from a process that has not trained on those
GPUs (a notebook that only reads results is fine; one that has trained on GPU 0 should use gpus=(1,)).
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .config import find_root, runs_dir


def _cost(cfg):
    return cfg.epochs * (0.5 if cfg.model == "mlp" else 1.0)


def plan(configs, gpus):
    """Configurations still to run, shared out across `gpus`: {gpu: [config, ...]}."""
    from .runner import find_run, prepare_data

    data = prepare_data()
    pending = [c for c in configs if find_run(c, data) is None]
    shares, load = {g: [] for g in gpus}, {g: 0.0 for g in gpus}
    for cfg in sorted(pending, key=_cost, reverse=True):
        g = min(gpus, key=lambda k: load[k])
        shares[g].append(cfg)
        load[g] += _cost(cfg)
    return shares


def run_parallel(configs, gpus=(0, 1), log_dir=None):
    """Run every configuration not yet logged, spread over `gpus`. Returns {gpu: worker exit code}."""
    shares = plan(configs, gpus)
    log_dir = Path(log_dir or runs_dir() / "_parallel")
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    src = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    env.pop("CUDA_VISIBLE_DEVICES", None)  # each worker selects its own GPU
    workers = {}
    for g, share in shares.items():
        if not share:
            continue
        jobs = log_dir / f"{stamp}_gpu{g}.json"
        jobs.write_text(json.dumps([asdict(c) for c in share]))
        log = open(log_dir / f"{stamp}_gpu{g}.log", "w")
        workers[g] = subprocess.Popen([sys.executable, "-u", "-m", "p1.parallel", str(g), str(jobs)],
                                      cwd=find_root(), env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"GPU {g}: {len(share)} runs, log {log.name}")
    if not workers:
        print("nothing to run: every configuration is already logged")
    return {g: w.wait() for g, w in workers.items()}


if __name__ == "__main__":  # worker: python -m p1.parallel <gpu> <jobs.json>
    from .config import select_gpu

    gpu, jobs = int(sys.argv[1]), Path(sys.argv[2])
    select_gpu(gpu)
    from .runner import ExperimentConfig, prepare_data, run_once

    data = prepare_data()
    configs = [ExperimentConfig(**d) for d in json.loads(jobs.read_text())]
    for i, cfg in enumerate(configs, 1):
        t0 = time.perf_counter()
        row = run_once(cfg, data)
        print(f"[gpu{gpu} {i}/{len(configs)}] {cfg.model} {cfg.model_args} seed={cfg.seed} {cfg.schedule}/{cfg.epochs}: "
              f"{row['val']['acc_all']:.2%} / {row['val']['acc_nonjunk']:.2%}, {time.perf_counter() - t0:.0f}s",
              flush=True)
    print(f"[gpu{gpu}] DONE", flush=True)
