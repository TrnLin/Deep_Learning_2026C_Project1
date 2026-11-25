import sys, glob
from common import *
setup(None)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = load()
y, junk = d["yva"], d["junk_va"]
run = glob.glob("/localhome/local-lintran/.t3/worktrees/Deep_Learning_2026C_Project1/*/runs/20261120-172448_cnn_base_7abc102c")[0]
spec = np.load(run + "/val_pred.npy")
p_img = np.load(OUT / "e1_probs_w32_s19_e100.npy"); img = p_img.argmax(1)
S = d["Sva"]
# hidden ones: thin-axis std < 1.3 px
def thin(s):
    m = np.maximum(s, 0); m = m / m.sum()
    r, c = np.indices(s.shape); mr, mc = (m * r).sum(), (m * c).sum()
    cov = np.array([[(m * (r - mr) ** 2).sum(), (m * (r - mr) * (c - mc)).sum()], [(m * (r - mr) * (c - mc)).sum(), (m * (c - mc) ** 2).sum()]])
    return np.sqrt(np.linalg.eigvalsh(cov)[0])
thinv = np.array([thin(s) for s in S])
one = (~junk) & (thinv < 1.3)
real = (~junk) & ~one
print("nonjunk", (~junk).sum(), "hidden ones", one.sum(), "real digits", real.sum())
for name, pr in (("spectrum", spec), ("image", img)):
    e = pr != y
    fk = np.isin(y, [5, 8]) & np.isin(pr, [5, 8])
    print(name, "errors nonjunk", (e & ~junk).sum(), "| hidden ones", (e & one).sum(), "| 6/9", (e & real & fk).sum(), "| other", (e & real & ~fk).sum())
es, ei = (spec != y) & real, (img != y) & real
print("real-digit errors: spectrum", es.sum(), "image", ei.sum(), "both", (es & ei).sum(), "either", (es | ei).sum())
print("same wrong answer among both-wrong:", (spec[es & ei] == img[es & ei]).sum())
fk = np.isin(y, [5, 8])
print("excluding f/k true class: spec", (es & ~fk).sum(), "image", (ei & ~fk).sum(), "both", (es & ei & ~fk).sum())
np.save(OUT / "val_hidden_one.npy", one)
D = "023456789"
def grid(rows, title, path):
    rows = rows[:120]; cols = 15; nr = int(np.ceil(len(rows) / cols))
    fig, ax = plt.subplots(nr, cols, figsize=(cols * 1.1, nr * 1.35)); ax = np.atleast_2d(ax)
    for a in ax.ravel(): a.axis("off")
    for k, i in enumerate(rows):
        a = ax[k // cols, k % cols]; a.imshow(S[i][5:27, 5:27], cmap="gray_r")
        a.set_title(f"L{D[y[i]]} s{D[spec[i]]} i{D[img[i]]}", fontsize=8)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=70); plt.close(fig)
grid(np.flatnonzero(es & ei), "both wrong (L=label digit, s=spectrum model, i=image model)", OUT / "err_both.png")
grid(np.flatnonzero(es & ~ei), "only spectrum model wrong", OUT / "err_spec_only.png")
grid(np.flatnonzero(ei & ~es), "only image model wrong", OUT / "err_img_only.png")
