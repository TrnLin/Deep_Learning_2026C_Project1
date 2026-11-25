"""CPU inference time, parameters and MACs of saved models: timing.py name [name ...] (files in research/out)."""
import sys
from common import *
setup(None)
import keras
from p1.measure import count_macs, count_params, cpu_timing
res = {}
for name in sys.argv[1:]:
    path = OUT / f"{name}.keras"
    m = keras.models.load_model(path, compile=False)
    t = [cpu_timing(path)["total_ms_median"] for _ in range(3)]
    res[name] = {"trainable": count_params(m)["params_trainable"], "macs": count_macs(m), "cpu_ms": sorted(t)[1], "cpu_ms_all": t}
    print(name, res[name], flush=True)
save("timing", res)
