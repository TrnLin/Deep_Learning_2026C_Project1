"""Do the junk labels depend on anything usable (neighbours in file order, position)? Development images only."""
from common import *
setup(None)
from p1.runner import prepare_data
d = prepare_data(); y = d.y; sp = d.split
junk = np.zeros(len(y), bool); score = np.zeros(len(y))
junk[sp.train] = d.junk["train"] > 0.5; junk[sp.val] = d.junk["val"] > 0.5
dev = np.zeros(len(y), bool); dev[sp.train] = True; dev[sp.val] = True
J = np.flatnonzero(junk & dev); J = J[(J > 2) & (J < len(y) - 3)]
print("junk dev images", len(J), "label counts", np.bincount(y[J], minlength=9))
for off in (-2, -1, 1, 2):
    ok = dev[J + off]
    print(f"label == label of neighbour {off:+d}: {(y[J[ok]] == y[J[ok] + off]).mean():.4f} (chance ~0.111, n={ok.sum()})")
for m in (9, 10):
    print(f"label vs index mod {m}: best agreement {max(((J + k) % 9 == y[J]).mean() for k in range(9)):.4f}")
# runs of junk: do consecutive junk images share labels?
nxt = J[1:][np.diff(J) == 1]
print("adjacent junk pairs", len(nxt), "same label", (y[nxt] == y[nxt - 1]).mean() if len(nxt) else None)
