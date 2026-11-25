from p1.parallel import run_parallel
from p1.runner import PROTOCOL, PROTOCOL_SEEDS, ExperimentConfig

FT = {"after": 20, "learning_rate": 1e-4}
configs = [ExperimentConfig("mobilenetv3s", {}, seed=s, fine_tune=ft, tags=["P1", "protocol:v3", "tier2"], **PROTOCOL)
           for ft in (None, FT) for s in PROTOCOL_SEEDS]
print(run_parallel(configs, gpus=(0, 1)))
