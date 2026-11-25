from p1.parallel import run_parallel
from p1.runner import PROTOCOL, PROTOCOL_SEEDS, ExperimentConfig

GRID = [("resnet_small", {}, "C6"), ("resnet_small", {"blocks_per_stage": [3, 3, 3]}, "C6")]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v2", "tier2"], **PROTOCOL) for m, a, t in GRID for s in PROTOCOL_SEEDS]
print(run_parallel(configs, gpus=(0, 1)))
