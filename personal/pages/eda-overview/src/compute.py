"""Compute every number and array the EDA page needs; cache to ../cache/results.npz + results.json.
Run: <venv python> compute.py   (CPU only, a few minutes)."""
import os, sys, json, time
import numpy as np
from scipy.stats import chisquare
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import *  # noqa

CACHE = os.path.join(HERE, '..', 'cache')
os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
def log(msg): print(f'[{time.time()-T0:6.1f}s] {msg}', flush=True)

X, y = load()
N = len(X)
yi = np.array([CLASSES.index(c) for c in y])
R = {}      # arrays
J = {}      # json scalars

# ---------------- 1. basics ----------------
counts = np.bincount(yi, minlength=9)
J['N'] = int(N); J['shape'] = list(X.shape); J['dtype'] = str(X.dtype)
J['vmin'] = float(X.min()); J['vmax'] = float(X.max())
J['counts'] = counts.tolist(); J['imbalance'] = float(counts.max() / counts.min())
flat = X.reshape(N, -1)
J['per_image_min_all_zero'] = bool((flat.min(1) == 0).all())
J['per_image_max_all_one'] = bool((flat.max(1) == 1).all())
J['n_max_pixels_eq1'] = np.unique((flat == 1).sum(1)).tolist()
J['n_zero_pixels_hist'] = {int(k): int(v) for k, v in zip(*np.unique((flat == 0).sum(1), return_counts=True))}
J['exact_duplicates'] = int(N - len(np.unique(flat, axis=0)))
# file order shuffled? longest same-label run and label autocorrelation
runs = np.diff(np.flatnonzero(np.r_[True, y[1:] != y[:-1], True]))
J['longest_label_run'] = int(runs.max())
J['same_label_adjacent_frac'] = float((y[1:] == y[:-1]).mean())
J['same_label_adjacent_expected'] = float(((counts / N) ** 2).sum())
R['class_mean_px'] = np.array([X[yi == k].mean() for k in range(9)])
R['img_mean'] = flat.mean(1); R['img_std'] = flat.std(1)
# pixel histograms per class (64 bins)
bins = np.linspace(0, 1, 65)
R['px_bins'] = bins
R['px_hist'] = np.array([np.histogram(X[yi == k], bins, density=True)[0] for k in range(9)])
R['px_hist_all'] = np.histogram(X, bins, density=True)[0]
R['px_quantiles'] = np.quantile(X, [0.01, .05, .25, .5, .75, .95, .99])
log('basics')

# ---------------- 2. Fourier-structure evidence ----------------
I = X[:, 1:, 1:]
sym_err = np.abs(I - I[:, ::-1, ::-1]).reshape(N, -1).max(1)
R['sym_err'] = sym_err
J['sym_err_max'] = float(sym_err.max())
J['sym_err_n_exact'] = int((sym_err == 0).sum())
row0 = X[:, 0, 1:]; col0 = X[:, 1:, 0]
J['nyq_row_selfsym_err'] = float(np.abs(row0 - row0[:, ::-1]).max())
J['nyq_col_selfsym_err'] = float(np.abs(col0 - col0[:, ::-1]).max())
am = flat.argmax(1); r_, c_ = np.divmod(am, 32)
H = np.zeros((32, 32), int); np.add.at(H, (r_, c_), 1); R['argmax_hist'] = H
J['argmax_at_centre_frac'] = float(((r_ == 16) & (c_ == 16)).mean())
amin = flat.argmin(1); r2, c2 = np.divmod(amin, 32)
Hm = np.zeros((32, 32), int); np.add.at(Hm, (r2, c2), 1); R['argmin_hist'] = Hm
J['nyq'] = dict(row0=float(X[:, 0, :].mean()), col0=float(X[:, :, 0].mean()),
                row1=float(X[:, 1, 1:].mean()), row31=float(X[:, 31, 1:].mean()),
                col1=float(X[:, 1:, 1].mean()), col31=float(X[:, 1:, 31].mean()),
                interior=float(I.mean()))
R['row_means'] = X.mean((0, 2)); R['col_means'] = X.mean((0, 1))
J['centre3x3'] = X[:, 15:18, 15:18].mean(0).round(4).tolist()
log('fourier evidence')

# ---------------- 2b. scaling (log?) check by simulation ----------------
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:32, 0:32].astype(float)
def synth(kind):
    if kind == 0:   # gaussian blobs
        img = np.zeros((32, 32))
        for _ in range(rng.integers(1, 6)):
            cx, cy = rng.uniform(4, 28, 2); s = rng.uniform(1, 6)
            img += rng.uniform(.3, 1) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    elif kind == 1:  # windowed grating
        th = rng.uniform(0, np.pi); f = rng.uniform(.05, .4)
        img = (1 + np.cos(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)))) / 2
        img *= np.exp(-((xx - 16) ** 2 + (yy - 16) ** 2) / (2 * rng.uniform(5, 14) ** 2))
    elif kind == 2:  # rings
        r = np.hypot(xx - 16 + rng.normal(0, 2), yy - 16 + rng.normal(0, 2))
        img = (1 + np.cos(2 * np.pi * r / rng.uniform(2.5, 8))) / 2 * (r < rng.uniform(8, 16))
    else:            # smoothed noise (box blur)
        n = rng.random((32, 32)); k = rng.integers(1, 4)
        for _ in range(k): n = (n + np.roll(n, 1, 0) + np.roll(n, -1, 0) + np.roll(n, 1, 1) + np.roll(n, -1, 1)) / 5
        img = n
    img = img - img.min(); img = img / img.max()
    return img + rng.normal(0, 0.02, img.shape).clip(0)    # small sensor noise, non-negative
S_ = np.array([synth(i % 4) for i in range(4000)])
Fm = np.abs(np.fft.fftshift(np.fft.fft2(S_), axes=(1, 2)))
def mm(a):
    a = a.reshape(len(a), -1); lo = a.min(1, keepdims=True); hi = a.max(1, keepdims=True)
    return ((a - lo) / (hi - lo)).reshape(-1, 32, 32)
scal = {'linear |F|': mm(Fm), 'sqrt |F|': mm(np.sqrt(Fm)), 'log |F|': mm(np.log(Fm + 1e-12)), 'log(1+|F|)': mm(np.log1p(Fm))}
R['sim_hist'] = np.array([np.histogram(v, bins, density=True)[0] for v in scal.values()])
J['sim_names'] = list(scal.keys())
sim_stats = {}
def stats(v):
    v = np.asarray(v)
    return dict(median=float(np.median(v)), frac_gt_half=float((v > .5).mean()),
                dc_neigh=float(v[:, 16, 15:18:2].mean()),
                sym=float(np.abs(v[:, 1:, 1:] - v[:, 1:, 1:][:, ::-1, ::-1]).max()),
                argmax_centre=float((v.reshape(len(v), -1).argmax(1) == 16 * 32 + 16).mean()))
for k, v in scal.items(): sim_stats[k] = stats(v)
sim_stats['dataset'] = stats(X[:4000])
J['sim_stats'] = sim_stats
R['sim_examples'] = np.stack([S_[i] for i in range(4)] + [scal[k][i] for k in scal for i in range(4)])
log('scaling simulation')

# ---------------- 3. radial / angular / orientation / handedness ----------------
rad_r, rad = radial_profile(X); R['rad_r'] = rad_r; R['rad'] = rad
theta_m, anis = moment_orientation(X); R['theta_m'] = theta_m; R['anis'] = anis
P = polar(X)                                  # (N, nr, 72)
ang = P[:, (R_POL >= 3) & (R_POL <= 14)].mean(1)           # (N, 72) 5 deg bins
ang = 0.5 * (ang[:, :36] + ang[:, 36:])                     # fold by point symmetry -> 0..175
ang = ang / ang.mean(1, keepdims=True)
shift = np.round(theta_m / 5).astype(int) % 36
idx = (np.arange(36)[None, :] + shift[:, None]) % 36
ang_al = np.take_along_axis(ang, idx, 1)                     # bin 0 = dominant orientation
ang_al = np.roll(ang_al, 18, 1)                              # centre: -90..+85
R['ang_aligned'] = ang_al; R['ang_deg'] = np.arange(-90, 90, 5)
hand = handedness(P); R['hand'] = hand
J['hand_flip_check'] = float(np.abs(handedness(polar(np.roll(X[:200, :, ::-1], 1, axis=2))) + hand[:200]).max())
# calibrate sign with a synthetic spiral whose arm angle increases CCW (display) with radius
phi_img = np.arctan2(-(yy - 16), xx - 16); rr = np.hypot(yy - 16, xx - 16)
spiral_ccw = (1 + np.cos(2 * (phi_img - rr / 2.5))) / 2 * np.exp(-rr / 10)   # arm: phi = r/2.5 + c -> CCW outward
spiral_ccw = mm(spiral_ccw[None])[0]
R['spiral_ccw'] = spiral_ccw
J['hand_of_ccw_spiral'] = float(handedness(polar(spiral_ccw[None]))[0])
log('radial/angular/handedness')

# ---------------- 4. junk single-line detector ----------------
ls = line_scores(X)
best, second, th_line = ls['best'], ls['second'], ls['theta']
t_al, prof = along_line_profile(X, th_line)
mid = np.abs(t_al) >= 3
rough = np.abs(np.diff(prof[:, mid], 2, axis=1)).mean(1)
Rf = rotated_frame(X, th_line)
Rc = Rf - Rf.mean((1, 2), keepdims=True)
sv = np.linalg.svd(Rc, compute_uv=False); r1 = sv[:, 0] ** 2 / (sv ** 2).sum(1)
seed_score = best + 0.44 * r1
Zr = PCA(40, random_state=0).fit_transform(Rf.reshape(N, -1))
Fj = np.c_[Zr, best, second, np.log10(rough), r1]
pos = np.where(seed_score > 0.80)[0]; neg = np.where(seed_score < 0.55)[0]
seed = np.r_[pos, neg]; lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
pj = np.zeros(N); inseed = np.zeros(N, bool); inseed[seed] = True; other = np.where(~inseed)[0]
for tr, te in KFold(5, shuffle=True, random_state=0).split(seed):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight='balanced'))
    clf.fit(Fj[seed[tr]], lab[tr])
    pj[seed[te]] = clf.predict_proba(Fj[seed[te]])[:, 1]
    pj[other] += clf.predict_proba(Fj[other])[:, 1] / 5
THR = 0.5
junk = pj > THR
R.update(line_best=best, line_second=second, line_theta=th_line, line_rough=rough, line_r1=r1,
         seed_score=seed_score, pjunk=pj, junk=junk, Rf_example=Rf[:0])
J['junk'] = dict(threshold=THR, n_seed_pos=int(len(pos)), n_seed_neg=int(len(neg)), n_flag=int(junk.sum()))
for t in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    m = pj > t; c = np.bincount(yi[m], minlength=9); e = counts / N * m.sum()
    J['junk'][f'chi_{t}'] = dict(n=int(m.sum()), per_class=c.tolist(), p=float(chisquare(c, e).pvalue))
thr_grid = np.linspace(0.02, 0.98, 49)
R['thr_grid'] = thr_grid
R['flag_rate'] = np.array([[((pj > t) & (yi == k)).sum() / counts[k] for t in thr_grid] for k in range(9)])
log('junk detector')

# crude detector from the brief, for comparison
def elong(x, t=0.5):
    w = (x > t).astype(float); s = w.sum()
    cxx = (w * (xx - 16) ** 2).sum() / s; cyy = (w * (yy - 16) ** 2).sum() / s; cxy = (w * (xx - 16) * (yy - 16)).sum() / s
    ev = np.linalg.eigvalsh([[cxx, cxy], [cxy, cyy]]); return ev[1] / max(ev[0], 1e-6)
crude = np.array([elong(x) for x in X]); R['crude_elong'] = crude
J['crude'] = {'gt6': int((crude > 6).sum()), 'gt4': int((crude > 4).sum()),
              'sqrt_gt6': int((np.sqrt(crude) > 6).sum()), 'sqrt_gt4': int((np.sqrt(crude) > 4).sum()),
              'overlap_gt4_with_flag': int(((crude > 4) & junk).sum())}
log('crude')

# ---------------- 5. PCA / t-SNE / kNN ----------------
pca_full = PCA(200, random_state=0).fit(flat)
R['pca_evr'] = pca_full.explained_variance_ratio_
Z = pca_full.transform(flat)[:, :50]
J['pca_cum'] = {str(k): float(pca_full.explained_variance_ratio_[:k].sum()) for k in [10, 20, 50, 100, 200]}
# stratified ~5k subsample
sub = np.concatenate([rng.choice(np.where(yi == k)[0], 556, replace=False) for k in range(9)])
tsne = TSNE(2, perplexity=30, init='pca', learning_rate='auto', random_state=0, n_jobs=16)
R['tsne'] = tsne.fit_transform(Z[sub]); R['tsne_idx'] = sub
log('tsne')
K = 10
nn = NearestNeighbors(n_neighbors=K + 1).fit(Z)
_, nb = nn.kneighbors(Z); nb = nb[:, 1:]
agree = (yi[nb] == yi[:, None]).mean(1); R['knn_agree'] = agree
clean = np.where(~junk)[0]
nn2 = NearestNeighbors(n_neighbors=K + 1).fit(Z[clean])
_, nb2 = nn2.kneighbors(Z[clean]); nb2 = clean[nb2[:, 1:]]
M = np.zeros((9, 9))
for k in range(9):
    q = clean[yi[clean] == k]
    pos_ = np.searchsorted(clean, q)
    M[k] = np.bincount(yi[nb2[pos_]].ravel(), minlength=9) / (len(q) * K)
R['nb_matrix'] = M
votes = np.array([np.bincount(yi[r], minlength=9) for r in nb2])
maj = votes.argmax(1); majn = votes.max(1)
own = yi[clean]
sus = (maj != own) & (majn >= 7)
R['sus_idx'] = clean[sus]; R['sus_maj'] = maj[sus]; R['sus_majn'] = majn[sus]
R['clean_agree'] = (votes[np.arange(len(clean)), own] / K)
J['n_suspects'] = int(sus.sum())
pair = np.zeros((9, 9), int); np.add.at(pair, (own[sus], maj[sus]), 1); R['sus_pairs'] = pair
i19 = 19001
if i19 in set(clean.tolist()):
    p19 = np.searchsorted(clean, i19)
    J['idx19001'] = dict(label=y[i19], neighbours=[CLASSES[c] for c in yi[nb2[p19]]], pjunk=float(pj[i19]))
else:
    J['idx19001'] = dict(label=y[i19], neighbours=[CLASSES[c] for c in yi[nb[i19]]], pjunk=float(pj[i19]))
log('knn')

# ---------------- 6. near duplicates (exact raw-pixel L2 NN, also vs mirrored) ----------------
A = flat.astype(np.float32); sq = (A * A).sum(1)
def nn_raw(B, exclude_self=True):
    sqB = (B * B).sum(1); best_d = np.full(N, np.inf, np.float32); best_j = np.zeros(N, int)
    for s0 in range(0, N, 2000):
        D = sq[s0:s0 + 2000, None] + sqB[None, :] - 2 * A[s0:s0 + 2000] @ B.T
        if exclude_self:
            D[np.arange(D.shape[0]), np.arange(s0, s0 + D.shape[0])] = np.inf
        j = D.argmin(1); best_j[s0:s0 + 2000] = j; best_d[s0:s0 + 2000] = D[np.arange(len(j)), j]
    return np.sqrt(np.clip(best_d, 0, None) / 1024), best_j
nd, nj = nn_raw(A)
mir = X[:, :, ::-1].copy()
# mirror about the DC column: flip then roll so DC stays at col 16 (x[:, :, 32-j])
mir = np.roll(mir, 1, axis=2)
mirf = mir.reshape(N, -1).astype(np.float32)
self_mirror = np.sqrt(((A - mirf) ** 2).mean(1)); R['self_mirror'] = self_mirror
ndm, njm = nn_raw(mirf)
R.update(nd=nd, nj=nj, ndm=ndm, njm=njm)
log('near-dup')

# ---------------- 7. baselines ----------------
tr, te = train_test_split(np.arange(N), test_size=0.2, stratify=yi, random_state=0)
R['te_idx'] = te
base = {}
pipe = make_pipeline(StandardScaler(), PCA(50, random_state=0), StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
pipe.fit(flat[tr], yi[tr]); pr = pipe.predict(flat[te])
def summarise(pr, name):
    jt = junk[te]
    base[name] = dict(acc=float(accuracy_score(yi[te], pr)), acc_clean=float(accuracy_score(yi[te][~jt], pr[~jt])),
                      acc_junk=float(accuracy_score(yi[te][jt], pr[jt])), n_te=int(len(te)), n_te_junk=int(jt.sum()))
    R['cm_' + name] = confusion_matrix(yi[te], pr, labels=range(9), normalize='true')
summarise(pr, 'logreg_pca50')
log('baseline 1')
# hand-made features: radial profile, aligned angular profile, orientation, anisotropy, handedness, line features, moments
Fh = np.c_[rad, ang_al, np.sin(np.deg2rad(2 * theta_m)), np.cos(np.deg2rad(2 * theta_m)), anis, hand,
           best, second, np.log10(rough), r1, R['img_mean'], R['img_std']]
pipe2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
pipe2.fit(Fh[tr], yi[tr]); summarise(pipe2.predict(Fh[te]), 'logreg_hand')
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
hgb.fit(Fh[tr], yi[tr]); summarise(hgb.predict(Fh[te]), 'hgb_hand')
J['baselines'] = base
J['n_hand_features'] = int(Fh.shape[1])
log('baselines')

np.savez_compressed(os.path.join(CACHE, 'results.npz'), **R)
with open(os.path.join(CACHE, 'results.json'), 'w') as f:
    json.dump(J, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
log('saved')
