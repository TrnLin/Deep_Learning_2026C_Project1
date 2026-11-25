"""Paired comparison of two tags on the same validation images: cmp.py A B [fold-set: v | cv]."""
import json, glob, sys, re
import numpy as np
from scipy import stats
A, B = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "v"
sys.path.insert(0, "."); from common import *
setup(None)
folds = ["v"] if mode == "v" else ["0", "1", "2"]
tot = {"a": 0, "b": 0, "n": 0, "fix": 0, "lost": 0}; diffs = []
for f in folds:
    d = load_fold(-1 if f == "v" else int(f)); y = d["yva"]
    for pa in sorted(glob.glob(str(OUT / f"{A}_f{f}_s*_probs.npy"))):
        s = re.search(r"_s(\d+)_probs", pa).group(1); pb = str(OUT / f"{B}_f{f}_s{s}_probs.npy")
        if not os.path.exists(pb): continue
        a, b = np.load(pa).argmax(1) == y, np.load(pb).argmax(1) == y
        tot["a"] += a.sum(); tot["b"] += b.sum(); tot["n"] += len(y); tot["fix"] += (~a & b).sum(); tot["lost"] += (a & ~b).sum()
        diffs.append(100 * (b.mean() - a.mean()))
        print(f"fold {f} seed {s}: {A} {a.sum()}  {B} {b.sum()}  diff {b.sum() - a.sum():+d}")
diffs = np.array(diffs)
print(f"pooled: {A} {100*tot['a']/tot['n']:.2f}%  {B} {100*tot['b']/tot['n']:.2f}%  B-A {diffs.mean():+.2f} pts", end="")
if len(diffs) > 1:
    h = stats.t.ppf(0.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
    print(f"  95% t-interval [{diffs.mean() - h:+.2f}, {diffs.mean() + h:+.2f}] over {len(diffs)} pairs", end="")
print(f"\nimages fixed by B {tot['fix']}, lost {tot['lost']}; sign test p = {stats.binomtest(int(tot['fix']), int(tot['fix'] + tot['lost'])).pvalue:.4f}")
