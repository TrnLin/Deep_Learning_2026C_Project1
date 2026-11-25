from p1.parallel import run_parallel
from p1.runner import PROTOCOL, PROTOCOL_SEEDS, ExperimentConfig

FT = {"after": 20, "learning_rate": 1e-4}
GRID = [("resnet50", FT, "P3"), ("efficientnetb0", FT, "P2"), ("efficientnetb0", None, "P2")]  # P3: fine-tuned only (plan)
configs = [ExperimentConfig(m, {}, seed=s, fine_tune=ft, tags=[t, "protocol:v3", "tier2"], **PROTOCOL)
           for m, ft, t in GRID for s in PROTOCOL_SEEDS]
print(run_parallel(configs, gpus=(0, 1)))
