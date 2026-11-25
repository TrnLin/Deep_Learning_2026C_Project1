"""Would shifting the f-vs-k decision threshold help? Cross-fitted on the CV folds (base_e300, 2 seeds):
the shift is chosen on two folds and applied to the third."""
from common import *
setup(None)
F, K = 5, 8
data = {}
for f in range(3):
    d = load_fold(f)
    for s in (19, 20):
        data[(f, s)] = (np.load(OUT / f"base_e300_f{f}_s{s}_probs.npy"), d["yva"], d["junk_va"])
grid = np.linspace(-1.5, 1.5, 61)
def correct(p, y, b):
    q = np.log(p + 1e-9).copy(); q[:, F] += b; return (q.argmax(1) == y).sum()
tot0 = tot1 = n = 0
for f in range(3):
    for s in (19, 20):
        others = [data[(g, s)] for g in range(3) if g != f]
        best = grid[np.argmax([sum(correct(p, y, b) for p, y, _ in others) for b in grid])]
        p, y, j = data[(f, s)]
        c0, c1 = correct(p, y, 0.0), correct(p, y, best); tot0 += c0; tot1 += c1; n += len(y)
        pr = p.argmax(1)
        print(f"fold {f} seed {s}: shift chosen {best:+.2f}; correct {c0} -> {c1}; f->k {((y==F)&(pr==K)&~j).sum()} k->f {((y==K)&(pr==F)&~j).sum()}")
print(f"pooled: {100*tot0/n:.3f}% -> {100*tot1/n:.3f}%")
