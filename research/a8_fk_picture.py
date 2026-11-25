"""Picture: validation 6s and 9s, all turned so the loop is at the bottom (a 6 as written, a 9 upside down)."""
from common import *
setup(None)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = load(); y, junk, S = d["yva"], d["junk_va"], d["Sva"]
F, K = 5, 8
wrong = np.load(OUT / "fk_wrong_big.npy")
def six_like(s):
    rows = np.flatnonzero(s.max(1) > 0.25 * s.max())
    mid = (rows[0] + rows[-1]) / 2
    return s if mid < 16 else s[::-1, ::-1].copy()  # stem above the centre of mass
rng = np.random.default_rng(0)
ok = np.setdiff1d(np.flatnonzero(np.isin(y, [F, K]) & ~junk & d["trusted_va"]), wrong)
groups = [("true 6, classified correctly (as written)", rng.choice(ok[y[ok] == F], 20, replace=False)),
          ("true 9, classified correctly (shown upside down)", rng.choice(ok[y[ok] == K], 20, replace=False)),
          ("true 6 that 26 models together call 9 (as written)", wrong[y[wrong] == F][:40]),
          ("true 9 that 26 models together call 6 (shown upside down)", wrong[y[wrong] == K][:20])]
nrows = sum(int(np.ceil(len(g) / 20)) for _, g in groups)
fig, ax = plt.subplots(nrows, 20, figsize=(20, nrows * 1.25)); r = 0
for a in ax.ravel(): a.axis("off")
for title, g in groups:
    for k, i in enumerate(g):
        a = ax[r + k // 20, k % 20]; a.imshow(six_like(S[i])[5:27, 5:27], cmap="gray_r")
    ax[r, 0].set_title(title, fontsize=11, loc="left")
    r += int(np.ceil(len(g) / 20))
fig.tight_layout(); fig.savefig(OUT / "fk_picture.png", dpi=62)
