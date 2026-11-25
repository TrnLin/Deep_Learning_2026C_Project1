from p1.parallel import run_parallel
from p1.runner import PROTOCOL, PROTOCOL_SEEDS, ExperimentConfig

GRID = [("mini_xception", {}, "C7"), ("mini_xception", {"width": 16}, "C7")]
configs = [ExperimentConfig(m, a, seed=s, tags=[t, "protocol:v3", "tier2"], **PROTOCOL) for m, a, t in GRID for s in PROTOCOL_SEEDS]
print(run_parallel(configs, gpus=(0, 1)))
