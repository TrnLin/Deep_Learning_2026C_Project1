"""Training digits whose label the out-of-fold models reject: mean OOF probability of the given label < 0.05,
6<->9 swaps left in (those are hard, not wrong). Training split only."""
from common import *
setup(None)
d = load(); y = d["ytr"]; n = len(y)
P = np.zeros((n, 9)); cnt = np.zeros(n)
for k in range(3):
    for s in (19, 20):
        z = np.load(OUT / f"oof{k}_fv_s{s}_oof.npz"); P[z["rows"]] += z["probs"]; cnt[z["rows"]] += 1
assert cnt.min() == 2
P /= 2; pl = P[np.arange(n), y]; pred = P.argmax(1)
swap = np.isin(y, [5, 8]) & np.isin(pred, [5, 8])
print("OOF accuracy on cleaned training digits", (pred == y).mean(), "errors", (pred != y).sum())
for t in (0.02, 0.05, 0.1, 0.2):
    m = (pl < t) & ~swap; print(f"p_label < {t}: {m.sum()} flagged ({m.mean():.2%}); incl. swaps {(pl < t).sum()}")
m = (pl < 0.05) & ~swap
np.save(OUT / "drop_p05.npy", m)
np.save(OUT / "drop_p05_all.npy", pl < 0.05)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = np.flatnonzero(m)[:150]; D = "023456789"
fig, ax = plt.subplots(10, 15, figsize=(16.5, 13.5))
for a in ax.ravel(): a.axis("off")
for a, i in zip(ax.ravel(), rows):
    a.imshow(d["Str"][i][5:27, 5:27], cmap="gray_r"); a.set_title(f"L{D[y[i]]} p{D[pred[i]]}", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "dropped_train.png", dpi=60)
np.save(OUT / "drop_p10.npy", (pl < 0.1) & ~swap)
