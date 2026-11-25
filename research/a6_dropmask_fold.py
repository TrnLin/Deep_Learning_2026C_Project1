"""Per-fold version of a5_dropmask.py: rejected labels among one CV fold's training digits (that fold's
validation images are never involved). Usage: a6_dropmask_fold.py <fold>"""
import sys
from common import *
setup(None)
f = int(sys.argv[1])
d = load_fold(f); y = d["ytr"]; n = len(y)
P = np.zeros((n, 9)); cnt = np.zeros(n)
for k in range(3):
    for s in (19, 20):
        z = np.load(OUT / f"oof{k}_f{f}_s{s}_oof.npz"); P[z["rows"]] += z["probs"]; cnt[z["rows"]] += 1
assert cnt.min() == 2 and cnt.max() == 2
P /= 2; pl = P[np.arange(n), y]; pred = P.argmax(1)
swap = np.isin(y, [5, 8]) & np.isin(pred, [5, 8])
for t, name in ((0.05, "p05"), (0.10, "p10")):
    m = (pl < t) & ~swap
    np.save(OUT / f"drop_{name}_f{f}.npy", m); print(f"fold {f} {name}: {m.sum()} of {n} dropped ({m.mean():.2%})")
