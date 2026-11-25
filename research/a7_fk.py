"""f/k (6 vs 9) errors on the validation split for single models and ensembles (saved probabilities only)."""
import glob
from common import *
setup(None)
d = load(); y, junk = d["yva"], d["junk_va"]
F, K = 5, 8
fk = np.isin(y, [F, K]) & ~junk
print("non-junk f images", ((y == F) & ~junk).sum(), "k images", ((y == K) & ~junk).sum())
def stats(p):
    pr = p.argmax(1); ok = pr == y
    f2k = ((y == F) & (pr == K) & ~junk).sum(); k2f = ((y == K) & (pr == F) & ~junk).sum()
    return ok.sum(), f2k, k2f, (~ok & ~junk).sum() - f2k - k2f
def load_tag(tag): return [np.load(f) for f in sorted(glob.glob(str(OUT / f"{tag}_fv_s*_probs.npy")))]
rows = []
print(f"{'model':34s} {'n':>2s} {'correct':>8s} {'f->k':>6s} {'k->f':>6s} {'f/k tot':>8s} {'other nonjunk':>13s}")
for tag in ("base", "base_nd", "base_e300", "base_e1000", "clean10_e300", "s_c211_e300", "w48_e300", "d_x6_e300", "timg", "timg_w48", "s_w16_e300"):
    P = load_tag(tag)
    if not P: continue
    s = np.mean([stats(p) for p in P], axis=0)
    print(f"{tag:34s} {len(P):2d} {s[0]:8.1f} {s[1]:6.1f} {s[2]:6.1f} {s[1]+s[2]:8.1f} {s[3]:13.1f}")
    rows.append({"tag": tag, "n": len(P), "correct": float(s[0]), "fk": float(s[1] + s[2]), "other": float(s[3])})
    e = stats(np.mean(P, axis=0))
    print(f"{'  ensemble of those':34s} {'':2s} {e[0]:8d} {e[1]:6d} {e[2]:6d} {e[1]+e[2]:8d} {e[3]:13d}")
big = load_tag("base_e300") + load_tag("clean10_e300") + load_tag("s_c211_e300") + load_tag("w48_e300")
e = stats(np.mean(big, axis=0)); rows.append({"tag": "ens_spec", "n": len(big), "correct": int(e[0]), "fk": int(e[1] + e[2]), "other": int(e[3])}); print(f"{'ensemble of 21 spectrum models':34s} {len(big):2d} {e[0]:8d} {e[1]:6d} {e[2]:6d} {e[1]+e[2]:8d} {e[3]:13d}")
img = load_tag("timg") + load_tag("timg_w48")
e = stats((np.mean(big, axis=0) + np.mean(img, axis=0)) / 2); rows.append({"tag": "ens_all", "n": len(big) + len(img), "correct": int(e[0]), "fk": int(e[1] + e[2]), "other": int(e[3])}); print(f"{'  + 5 digit-domain models':34s} {'':2s} {e[0]:8d} {e[1]:6d} {e[2]:6d} {e[1]+e[2]:8d} {e[3]:13d}")
# how confident is the big ensemble on the f/k images it gets wrong, and how often do single models agree?
p = np.mean(big, axis=0); pr = p.argmax(1)
wrong = fk & (pr != y) & np.isin(pr, [F, K])
votes = np.mean([(q.argmax(1) == y) for q in big], axis=0)
print("f/k images:", fk.sum(), "| wrong for the big ensemble:", wrong.sum(), "| of those, single models right <10% of the time:", (votes[wrong] < 0.1).sum(), ", 10-50%:", ((votes[wrong] >= 0.1) & (votes[wrong] < 0.5)).sum())
print("f/k images every one of the 21 models gets wrong:", (fk & (votes == 0)).sum(), "| at least one model wrong:", (fk & (votes < 1)).sum())
pm = p[:, [F, K]].max(1) / p[:, [F, K]].sum(1)
print("ensemble confidence (within the f/k pair) on its f/k errors: median", np.median(pm[wrong]).round(3), "| share above 0.9:", (pm[wrong] > 0.9).mean().round(2))
np.save(OUT / "fk_wrong_big.npy", np.flatnonzero(wrong))

save("fk_summary", {"rows": rows, "n_fk": int(fk.sum()), "all_wrong": int((fk & (votes == 0)).sum()), "ens_conf_median": float(np.median(pm[wrong]))})
