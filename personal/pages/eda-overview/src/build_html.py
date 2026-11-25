"""Build the single-file EDA overview page from ../cache/results.{npz,json}.
Run compute.py first. Output: ../eda_overview.html"""
import os, sys, io, json, base64, html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import load, CLASSES  # noqa

CACHE = os.path.join(HERE, '..', 'cache')
OUT = os.path.join(HERE, '..', 'eda_overview.html')
R = dict(np.load(os.path.join(CACHE, 'results.npz')))
J = json.load(open(os.path.join(CACHE, 'results.json')))
X, y = load()
N = len(X)
yi = np.array([CLASSES.index(c) for c in y])
junk = R['junk'].astype(bool); pj = R['pjunk']
counts = np.array(J['counts'])

# ---------------- style (dataviz reference palette, light mode) ----------------
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#898781'; GRID = '#e1e0d9'; AXIS = '#c3c2b7'
REF = '#c3c2b7'
# 8 documented categorical slots in fixed order + neutral ink for the 9th class (no generated hue)
CC = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948', '#52514e']
BLUE = CC[0]
SEQ = LinearSegmentedColormap.from_list('seqblue', [SURF, '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div', ['#1c5cab', '#86b6ef', '#f0efec', '#f0a3a3', '#b83232'])
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'], 'font.size': 10,
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
    'axes.titlesize': 10.5, 'axes.titleweight': 'regular', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.7, 'axes.axisbelow': True,
    'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'lines.linewidth': 1.6, 'lines.solid_capstyle': 'round',
    'legend.frameon': False, 'legend.fontsize': 8.5, 'text.color': INK,
})


def fig2uri(fig, dpi=100):
    buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight'); plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def show(ax, img, title=None, tsize=7, vmin=0, vmax=1, cmap='gray', tcolor=INK2):
    ax.imshow(img, cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    if title is not None: ax.set_title(title, fontsize=tsize, color=tcolor, pad=2)


def small_multiples(nrows=3, ncols=3, w=3.3, h=2.2, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * w, nrows * h), **kw)
    return fig, axes.ravel()


def class_title(ax, k, extra=''):
    ax.set_title(f'      class {CLASSES[k]}' + extra, loc='left', fontsize=9.5, color=INK)
    ax.add_patch(Rectangle((0.0, 1.045), 0.04, 0.075, transform=ax.transAxes, color=CC[k], clip_on=False))


def mirror(img):
    """Left-right mirror about the DC column (x[i, 32-j]) so DC stays at (16,16)."""
    return np.roll(img[..., ::-1], 1, axis=-1)


def rot180(img):
    return np.roll(np.roll(img[::-1, ::-1], 1, 0), 1, 1)


def gallery(idx, caption_fn, ncol=12, tile=0.95, tsize=7):
    idx = list(idx); n = len(idx); nr = max(1, (n + ncol - 1) // ncol)
    fig, axes = plt.subplots(nr, ncol, figsize=(ncol * tile, nr * (tile + 0.28)))
    axes = np.atleast_1d(axes).ravel()
    for a in axes: a.axis('off')
    for a, i in zip(axes, idx):
        a.axis('on'); show(a, X[i], caption_fn(i), tsize=tsize)
    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    return fig


FIG = {}
rng = np.random.default_rng(0)

# ============ 3. class gallery ============
fig, axes = plt.subplots(9, 14, figsize=(14 * 0.92, 9 * 1.12))
for k in range(9):
    pool = np.where(yi == k)[0]; pick = rng.choice(pool, 12, replace=False)
    for j, i in enumerate(pick):
        show(axes[k, j], X[i], f'#{i}' + (' line' if junk[i] else ''), tsize=6.5,
             tcolor=('#b83232' if junk[i] else INK2))
    show(axes[k, 12], X[pool].mean(0), 'mean', tsize=7.5, vmin=None, vmax=None, tcolor=INK)
    show(axes[k, 13], X[pool].std(0), 'std', tsize=7.5, vmin=None, vmax=None, tcolor=INK)
    axes[k, 0].text(-0.35, 0.5, CLASSES[k], transform=axes[k, 0].transAxes, fontsize=15, ha='center', va='center', color=INK)
    axes[k, 0].add_patch(Rectangle((-0.42, 0.12), 0.14, 0.14, transform=axes[k, 0].transAxes, color=CC[k], clip_on=False))
fig.subplots_adjust(wspace=0.06, hspace=0.32, left=0.04)
FIG['gallery'] = fig2uri(fig, dpi=95)

# ============ 4. class balance ============
fig, ax = plt.subplots(figsize=(8.5, 3.2))
xs = np.arange(9)
ax.bar(xs, counts, width=0.55, color=BLUE)
ax.axhline(N / 9, color=INK2, lw=1)
ax.text(8.45, N / 9 + 25, f'uniform {N/9:,.0f}', ha='right', va='bottom', fontsize=8.5, color=INK2)
for x_, c in zip(xs, counts):
    ax.text(x_, c + 30, f'{c:,}', ha='center', va='bottom', fontsize=8.5, color=INK)
ax.set_xticks(xs, CLASSES); ax.set_ylim(2800, 3650); ax.set_ylabel('images')
ax.set_title(f'Images per class (y axis starts at 2,800). Max/min = {J["imbalance"]:.2f} (g / e)', loc='left')
ax.grid(axis='x', visible=False)
FIG['balance'] = fig2uri(fig)

# ============ 5. intensity ============
bins = R['px_bins']; bc = 0.5 * (bins[1:] + bins[:-1])
fig, axes = small_multiples(sharex=True, sharey=True)
for k, ax in enumerate(axes):
    ax.fill_between(bc, R['px_hist_all'], color=REF, alpha=0.45, lw=0, label='all classes')
    ax.plot(bc, R['px_hist'][k], color=CC[k], label=f'class {CLASSES[k]}')
    class_title(ax, k, f'   mean px {R["class_mean_px"][k]:.3f}')
    if k == 0: ax.legend(loc='upper right')
    if k >= 6: ax.set_xlabel('pixel value')
fig.tight_layout()
FIG['px_hist'] = fig2uri(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, key, lab in [(axes[0], 'img_mean', 'per-image mean'), (axes[1], 'img_std', 'per-image std')]:
    data = [R[key][yi == k] for k in range(9)]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for p, c in zip(bp['boxes'], CC):
        p.set_facecolor(c); p.set_alpha(0.55); p.set_edgecolor(c)
    ax.set_yticks(range(1, 10), CLASSES); ax.invert_yaxis(); ax.set_xlabel(lab)
    ax.set_title(lab + ' by class (box = IQR, whiskers 1.5 IQR)', loc='left'); ax.grid(axis='y', visible=False)
fig.tight_layout()
FIG['img_stats'] = fig2uri(fig)

# ============ 6. Fourier evidence ============
Xf = X.reshape(N, -1)
I = X[:, 1:, 1:]
mirror_err = np.abs(I - I[:, :, ::-1]).reshape(N, -1).max(1)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
ax = axes[0]
se = R['sym_err']; floor = 1e-17
lb = np.logspace(-17, 0, 69)
ax.hist(np.clip(se, floor * 1.01, None), lb, color=BLUE, label='point symmetry  x[i,j] vs x[32-i, 32-j]')
ax.hist(mirror_err, lb, color=REF, label='control: mirror  x[i,j] vs x[i, 32-j]')
ax.set_xscale('log'); ax.set_xlabel('max |difference| per image (log scale)'); ax.set_ylabel('images')
ax.axvline(np.finfo(np.float32).eps, color=INK2, lw=1)
ax.text(np.finfo(np.float32).eps * 1.5, ax.get_ylim()[1] * 0.92, 'float32 eps', fontsize=8, color=INK2)
ax.annotate(f'{J["sym_err_n_exact"]:,} images exactly 0\nmax over all {J["sym_err_max"]:.1e}',
            xy=(2e-17, 14000), xytext=(3e-14, 17000), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED))
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=1)
ax.set_title('Symmetry error: point symmetry is exact, mirror symmetry is not', loc='left')
ax = axes[1]
H = R['argmax_hist'].astype(float)
ax.imshow(np.log10(H + 1), cmap=SEQ, interpolation='nearest'); ax.grid(False)
ax.set_title(f'argmax location: {J["argmax_at_centre_frac"]*100:.0f}% at (16,16)', loc='left')
ax.set_xticks([0, 8, 16, 24, 31]); ax.set_yticks([0, 8, 16, 24, 31])
ax = axes[2]
Hm = R['argmin_hist'].astype(float)
Hm[1:, 1:] = Hm[1:, 1:] + Hm[1:, 1:][::-1, ::-1]   # count either partner of a symmetric pair (ties are arbitrary)
im = ax.imshow(np.log10(Hm + 1), cmap=SEQ, interpolation='nearest'); ax.grid(False)
ax.set_xticks([0, 8, 16, 24, 31]); ax.set_yticks([0, 8, 16, 24, 31])
top = np.argsort(-Hm.ravel())[:3]
ax.set_title('argmin location, either partner (log10 count)', loc='left', fontsize=9.5)
cb = fig.colorbar(im, ax=ax, fraction=0.046); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)
fig.tight_layout()
FIG['fourier1'] = fig2uri(fig)
argmin_top = [(int(t // 32), int(t % 32), int(Hm.ravel()[t])) for t in top]

fig, axes = plt.subplots(1, 2, figsize=(12, 3.3), gridspec_kw=dict(width_ratios=[1.1, 1.4]))
ax = axes[0]
ny = J['nyq']
names = ['row 0', 'col 0', 'row 1', 'row 31', 'col 1', 'col 31', 'interior\n(1..31)']
vals = [ny['row0'], ny['col0'], ny['row1'], ny['row31'], ny['col1'], ny['col31'], ny['interior']]
cols = [BLUE, BLUE, REF, REF, REF, REF, REF]
ax.bar(range(7), vals, width=0.55, color=cols)
for i_, v in enumerate(vals): ax.text(i_, v + 0.004, f'{v:.3f}', ha='center', fontsize=8, color=INK)
ax.set_xticks(range(7), names, fontsize=8); ax.set_ylabel('mean pixel value'); ax.grid(axis='x', visible=False)
ax.set_title('Unpaired Nyquist row/col 0 vs their neighbours', loc='left')
ax = axes[1]
ax.plot(range(32), R['row_means'], color=CC[0], marker='o', ms=3.5, label='mean of each row')
ax.plot(range(32), R['col_means'], color=CC[1], marker='o', ms=3.5, label='mean of each column')
ax.set_xlabel('row / column index (DC at 16)'); ax.set_ylabel('mean pixel value'); ax.legend(loc='upper left')
ax.set_title('Row and column mean profiles (mirror-symmetric about 16, except index 0)', loc='left')
fig.tight_layout()
FIG['fourier2'] = fig2uri(fig)

ex = int(np.where((~junk) & (yi == CLASSES.index('f')))[0][3])
fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
show(axes[0], X[ex], f'#{ex} (class {y[ex]})', tsize=9)
show(axes[1], rot180(X[ex]), 'rotated 180° about DC', tsize=9)
d = X[ex] - rot180(X[ex])
d[0, :] = np.nan; d[:, 0] = np.nan
show(axes[2], np.nan_to_num(d), f'difference (max {np.nanmax(np.abs(d)):.1e})', tsize=9, vmin=-0.05, vmax=0.05, cmap=DIV)
show(axes[3], mirror(X[ex]) - X[ex], 'control: mirror − original', tsize=9, vmin=-0.5, vmax=0.5, cmap=DIV)
fig.tight_layout()
FIG['fourier_ex'] = fig2uri(fig)

# ---- scaling simulation ----
sim_h = R['sim_hist']; names = J['sim_names']
fig, axes = plt.subplots(1, 4, figsize=(13.5, 2.8), sharey=True)
for ax, h_, nm in zip(axes, sim_h, names):
    ax.fill_between(bc, R['px_hist_all'], color=REF, alpha=0.6, lw=0, label='dataset')
    ax.plot(bc, h_, color=BLUE, label='simulated')
    st = J['sim_stats'][nm]
    ax.set_title(f'{nm}: median {st["median"]:.3f}', loc='left'); ax.set_xlabel('pixel value')
    ax.set_ylim(0, 6)
axes[0].legend(loc='upper right'); axes[0].set_ylabel('density (clipped at 6)')
fig.tight_layout()
FIG['scaling'] = fig2uri(fig)
ex_s = R['sim_examples']
fig, axes = plt.subplots(4, 5, figsize=(7.2, 6.2))
coln = ['spatial image'] + names
for r_ in range(4):
    show(axes[r_, 0], ex_s[r_], coln[0] if r_ == 0 else None, tsize=8)
    for c_ in range(4):
        show(axes[r_, c_ + 1], ex_s[4 + c_ * 4 + r_], coln[c_ + 1] if r_ == 0 else None, tsize=8)
fig.subplots_adjust(wspace=0.05, hspace=0.05)
FIG['scaling_ex'] = fig2uri(fig)

# ============ 7. radial / angular / orientation / handedness ============
rr = R['rad_r']; rad = R['rad']; ok = ~junk
gm = rad[ok].mean(0)
fig, axes = small_multiples(sharex=True, sharey=True)
for k, ax in enumerate(axes):
    m = ok & (yi == k)
    lo, hi = np.percentile(rad[m], [10, 90], axis=0)
    ax.fill_between(rr, lo, hi, color=CC[k], alpha=0.12, lw=0)
    ax.plot(rr, gm, color=REF, lw=1.6, label='all classes')
    ax.plot(rr, rad[m].mean(0), color=CC[k], label=f'class {CLASSES[k]} mean (band 10-90%)')
    class_title(ax, k)
    if k == 0: ax.legend(loc='upper right', fontsize=7.5)
    if k >= 6: ax.set_xlabel('radius from DC (px)')
fig.tight_layout()
FIG['radial'] = fig2uri(fig)

fig, axes = small_multiples(sharex=True, sharey=True, h=1.9)
for k, ax in enumerate(axes):
    m = ok & (yi == k)
    ax.axhline(0, color=AXIS, lw=1)
    ax.plot(rr, rad[m].mean(0) - gm, color=CC[k], marker='o', ms=3)
    class_title(ax, k)
    if k >= 6: ax.set_xlabel('radius (px)')
    if k % 3 == 0: ax.set_ylabel('class − all')
fig.tight_layout()
FIG['radial_dev'] = fig2uri(fig)

ang = R['ang_aligned']; adeg = R['ang_deg']
ga = ang[ok].mean(0)
fig, axes = small_multiples(sharex=True, sharey=True)
for k, ax in enumerate(axes):
    m = ok & (yi == k)
    lo, hi = np.percentile(ang[m], [25, 75], axis=0)
    ax.fill_between(adeg, lo, hi, color=CC[k], alpha=0.12, lw=0)
    ax.plot(adeg, ga, color=REF, label='all classes')
    ax.plot(adeg, ang[m].mean(0), color=CC[k], label='class mean (band IQR)')
    class_title(ax, k)
    ax.set_xticks([-90, -45, 0, 45, 90])
    if k == 0: ax.legend(loc='upper right', fontsize=7.5)
    if k >= 6: ax.set_xlabel('angle relative to dominant orientation (°)')
    if k % 3 == 0: ax.set_ylabel('rel. brightness')
fig.tight_layout()
FIG['angular'] = fig2uri(fig)

thm = R['theta_m']
def axial_mean(t):
    return float(np.degrees(np.angle(np.exp(2j * np.deg2rad(t)).mean())) / 2 % 180)
fig, axes = small_multiples(sharex=True, sharey=True, h=1.9)
for k, ax in enumerate(axes):
    m = ok & (yi == k)
    ax.hist(thm[ok], 36, range=(0, 180), density=True, color=REF, alpha=0.6, label='all classes')
    ax.hist(thm[m], 36, range=(0, 180), density=True, histtype='step', color=CC[k], lw=1.8, label=f'class {CLASSES[k]}')
    class_title(ax, k, f'   axial mean {axial_mean(thm[m]):.0f}°')
    ax.set_xticks([0, 45, 90, 135, 180])
    if k == 0: ax.legend(loc='upper left', fontsize=7.5)
    if k >= 6: ax.set_xlabel('dominant orientation (°, CCW from +x)')
fig.tight_layout()
FIG['orient'] = fig2uri(fig)
orient_med = {CLASSES[k]: axial_mean(thm[ok & (yi == k)]) for k in range(9)}
# orientation spread: circular (axial) resultant length per class
def axial_R(t):
    z = np.exp(2j * np.deg2rad(t)); return float(np.abs(z.mean()))
orient_R = {CLASSES[k]: axial_R(thm[ok & (yi == k)]) for k in range(9)}

hand = R['hand']
fig, axes = small_multiples(sharex=True, sharey=True, h=1.9)
neg_frac = {}
for k, ax in enumerate(axes):
    m = ok & (yi == k)
    ax.hist(hand[ok], 60, range=(-0.6, 0.6), density=True, color=REF, alpha=0.6, label='all classes')
    ax.hist(hand[m], 60, range=(-0.6, 0.6), density=True, histtype='step', color=CC[k], lw=1.8)
    ax.axvline(0, color=INK2, lw=1)
    nf = float((hand[m] < 0).mean()); neg_frac[CLASSES[k]] = nf
    class_title(ax, k, f'   {nf*100:.0f}% < 0')
    if k == 7: ax.set_xlabel('handedness score   (negative = arms turn counter-clockwise going outward)')
fig.tight_layout()
FIG['hand'] = fig2uri(fig)

fi = np.where(ok & (yi == CLASSES.index('f')))[0]; fo = fi[np.argsort(hand[fi])]
ei = np.where(ok & (yi == CLASSES.index('e')))[0]; eo = ei[np.argsort(hand[ei])]
bi = np.where(ok & (yi == CLASSES.index('b')))[0]; bo = bi[np.argsort(hand[bi])]
fig, axes = plt.subplots(4, 9, figsize=(9 * 1.05, 4 * 1.35))
sp = R['spiral_ccw']
show(axes[0, 0], sp, f'synthetic\nCCW-out {J["hand_of_ccw_spiral"]:+.2f}', tsize=7)
show(axes[1, 0], mirror(sp), f'its mirror\n{-J["hand_of_ccw_spiral"]:+.2f}', tsize=7)
for r_, t_ in [(2, 'class e,\nmost negative →'), (3, 'the same,\nmirrored →')]:
    axes[r_, 0].axis('off'); axes[r_, 0].text(0.5, 0.5, t_, ha='center', va='center', fontsize=8, color=INK2, transform=axes[r_, 0].transAxes)
for j, i in enumerate(fo[:8]):
    show(axes[0, j + 1], X[i], f'f #{i}  {hand[i]:+.2f}', tsize=7)
    show(axes[1, j + 1], mirror(X[i]), f'mirrored  {-hand[i]:+.2f}', tsize=7)
for j, i in enumerate(eo[:8]):
    show(axes[2, j + 1], X[i], f'e #{i}  {hand[i]:+.2f}', tsize=7)
    show(axes[3, j + 1], mirror(X[i]), f'mirrored  {-hand[i]:+.2f}', tsize=7)
fig.subplots_adjust(wspace=0.06, hspace=0.45)
FIG['hand_gal'] = fig2uri(fig)

# ============ 8. junk ============
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
ax = axes[0]
ss = R['seed_score']
ax.hist(ss, 150, color=REF)
ax.hist(ss[junk], 150, range=(ss.min(), ss.max()), color=BLUE, label=f'flagged (p > {J["junk"]["threshold"]})')
for t, lab in [(0.55, 'negative seeds <'), (0.80, '> positive seeds')]:
    ax.axvline(t, color=INK2, lw=1); ax.text(t, ax.get_ylim()[1] * 0.92, ' ' + lab if t > 0.6 else lab + ' ', ha='left' if t > 0.6 else 'right', fontsize=8, color=INK2)
ax.set_xlabel('seed score = line contrast + 0.44 × rank-1 fraction'); ax.set_ylabel('images'); ax.legend(loc='center right')
ax.set_title('Stage 1: hand-made line score (shoulder = line images)', loc='left')
ax = axes[1]
ax.hist(pj, 50, range=(0, 1), color=BLUE)
ax.set_yscale('log'); ax.axvline(J['junk']['threshold'], color=INK, lw=1.2)
ax.text(J['junk']['threshold'] + 0.01, 3000, f'threshold {J["junk"]["threshold"]}\n{junk.sum():,} flagged', fontsize=8.5, color=INK)
ax.set_xlabel('junk probability (out-of-fold, stage 2)'); ax.set_ylabel('images (log scale)')
ax.set_title('Stage 2: self-trained detector score', loc='left')
fig.tight_layout()
FIG['junk_hist'] = fig2uri(fig)

lab_fn = lambda i: f'{y[i]}  {pj[i]:.2f}'
o = np.argsort(-pj)
FIG['junk_top'] = fig2uri(gallery(o[:24], lab_fn))
above = np.where((pj > 0.5) & (pj < 0.62))[0]; below = np.where((pj > 0.38) & (pj <= 0.5))[0]
FIG['junk_above'] = fig2uri(gallery(rng.choice(above, 24, replace=False), lab_fn))
FIG['junk_below'] = fig2uri(gallery(rng.choice(below, 24, replace=False), lab_fn))
low = np.where((pj > 0.1) & (pj <= 0.3))[0]
FIG['junk_low'] = fig2uri(gallery(rng.choice(low, 24, replace=False), lab_fn))
FIG['junk_clean'] = fig2uri(gallery(rng.choice(np.where(~junk)[0], 24, replace=False), lab_fn))

ch = J['junk']['chi_0.5']
obs = np.array(ch['per_class']); exp_ = counts / N * obs.sum()
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4))
ax = axes[0]
ax.bar(np.arange(9), obs, width=0.5, color=BLUE, label='flagged')
ax.scatter(np.arange(9), exp_, marker='_', s=500, color=INK, lw=2, label='expected if spread ∝ class size', zorder=3)
for i_, v in enumerate(obs): ax.text(i_, max(v, exp_[i_]) + 8, str(v), ha='center', fontsize=8.5)
ax.set_xticks(range(9), CLASSES); ax.set_ylim(0, obs.max() * 1.4); ax.legend(loc='upper left', ncol=2); ax.grid(axis='x', visible=False)
ax.set_title(f'Flagged per class vs expected: χ² p = {ch["p"]:.2f} (n = {ch["n"]:,})', loc='left')
ax = axes[1]
tg = R['thr_grid']; fr = R['flag_rate']
for k in range(9):
    if CLASSES[k] in 'dfg':
        ax.plot(tg, fr[k] * 100, color=CC[k], lw=2, label=f'class {CLASSES[k]}')
    else:
        ax.plot(tg, fr[k] * 100, color=REF, lw=1.2, label='a, b, c, e, h, k' if k == 0 else None)
ax.axvline(0.5, color=INK2, lw=1)
ax.set_xlabel('threshold on junk probability'); ax.set_ylabel('% of class flagged'); ax.legend(loc='upper right')
ax.set_title('Flag rate vs threshold: d, f, g pull away below ~0.3', loc='left')
fig.tight_layout()
FIG['junk_class'] = fig2uri(fig)

fig, ax = plt.subplots(figsize=(9, 3.0))
lt = R['line_theta']
sgn = lambda a: np.where(a >= 90, a - 180, a)
ax.hist(sgn(thm[~junk]), 36, range=(-90, 90), density=True, color=REF, alpha=0.7, label='not flagged: dominant orientation')
ax.hist(sgn(lt[junk]), 36, range=(-90, 90), density=True, histtype='step', color=BLUE, lw=2, label='flagged: line angle')
ax.set_xticks(range(-90, 91, 15)); ax.set_xlabel('angle from horizontal (°; negative = descending to the right, ±90 = vertical)')
ax.set_ylabel('density'); ax.legend(loc='upper left')
ax.set_title('Orientation of flagged lines: near-horizontal, mostly tilted down to the right', loc='left')
FIG['junk_orient'] = fig2uri(fig)
junk_ang = (np.where(lt[junk] > 90, lt[junk] - 180, lt[junk]))
jq = np.percentile(junk_ang, [5, 50, 95])

# ============ 9. embedding ============
evr = R['pca_evr']; cum = np.cumsum(evr)
fig, ax = plt.subplots(figsize=(7.5, 3.0))
ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=BLUE)
for k_ in [10, 50, 100, 200]:
    ax.plot(k_, cum[k_ - 1] * 100, 'o', color=BLUE, ms=6, mec=SURF, mew=2)
    ax.text(k_ + 3, cum[k_ - 1] * 100 - 5, f'{k_}: {cum[k_-1]*100:.0f}%', fontsize=8.5)
ax.set_xlabel('number of principal components (raw pixels)'); ax.set_ylabel('cumulative variance %'); ax.set_ylim(0, 100)
ax.set_title('PCA explained variance: no low-dimensional shortcut in pixel space', loc='left')
FIG['pca'] = fig2uri(fig)

ts = R['tsne']; tsi = R['tsne_idx']; tj = junk[tsi]; ty = yi[tsi]
fig, ax = plt.subplots(figsize=(8.5, 7.2))
order = rng.permutation(len(tsi))
nj_ = order[~tj[order]]
ax.scatter(ts[nj_, 0], ts[nj_, 1], c=[CC[c] for c in ty[nj_]], s=7, lw=0, alpha=0.85)
ax.scatter(ts[tj, 0], ts[tj, 1], marker='x', c=INK, s=12, lw=0.8, label='flagged junk line')
for k in range(9):
    m = (ty == k) & ~tj
    cx, cy = np.median(ts[m], 0)
    ax.text(cx, cy, CLASSES[k], fontsize=13, weight='bold', color=INK, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.2', fc=SURF, ec=CC[k], lw=2))
hand_ = [plt.Line2D([], [], marker='o', ls='', color=CC[k], label=CLASSES[k]) for k in range(9)]
hand_.append(plt.Line2D([], [], marker='x', ls='', color=INK, label='junk'))
ax.legend(handles=hand_, loc='upper left', bbox_to_anchor=(1.0, 1.0))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title(f't-SNE of {len(tsi):,} stratified images (PCA-50 of raw pixels); label boxes at class medians', loc='left')
FIG['tsne'] = fig2uri(fig)

fig, axes = small_multiples(w=2.9, h=2.7)
for k, ax in enumerate(axes):
    ax.scatter(ts[:, 0], ts[:, 1], c=REF, s=2, lw=0)
    m = (ty == k)
    ax.scatter(ts[m & ~tj, 0], ts[m & ~tj, 1], c=CC[k], s=4, lw=0)
    ax.scatter(ts[m & tj, 0], ts[m & tj, 1], marker='x', c=INK, s=8, lw=0.7)
    class_title(ax, k); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout()
FIG['tsne_sm'] = fig2uri(fig)

ag = R['knn_agree']
fig, ax = plt.subplots(figsize=(9, 3.0))
w = 0.36
a1 = [ag[(yi == k) & ~junk].mean() for k in range(9)]; a2 = [ag[(yi == k) & junk].mean() for k in range(9)]
ax.bar(np.arange(9) - w / 2 - 0.01, a1, w, color=BLUE, label='not flagged')
ax.bar(np.arange(9) + w / 2 + 0.01, a2, w, color=MUTED, label='flagged junk')
ax.axhline(1 / 9, color=INK2, lw=1); ax.text(8.6, 1 / 9 + 0.01, 'chance 1/9', fontsize=8, ha='right', color=INK2)
for i_, v in enumerate(a1): ax.text(i_ - w / 2, v + 0.01, f'{v:.2f}', ha='center', fontsize=8)
ax.set_xticks(range(9), CLASSES); ax.set_ylim(0, 1); ax.set_ylabel('share of 10 NN with same label')
ax.legend(loc='upper left', ncol=2); ax.grid(axis='x', visible=False)
ax.set_title('kNN label agreement (k = 10, PCA-50, all 30k images)', loc='left')
FIG['knn'] = fig2uri(fig)

M = R['nb_matrix']
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=M.max()); ax.grid(False)
for i_ in range(9):
    for j_ in range(9):
        v = M[i_, j_]
        if v >= 0.03:
            ax.text(j_, i_, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=8, color='white' if v > 0.35 else INK)
ax.set_xticks(range(9), CLASSES); ax.set_yticks(range(9), CLASSES)
ax.set_xlabel("neighbours' label"); ax.set_ylabel('own label')
ax.set_title('Neighbour-class matrix (non-junk only, rows sum to 1)', loc='left', fontsize=9.5)
cb = fig.colorbar(im, ax=ax, fraction=0.046); cb.outline.set_visible(False)
FIG['nbmat'] = fig2uri(fig)
offd = [(M[i_, j_] + M[j_, i_], CLASSES[i_], CLASSES[j_]) for i_ in range(9) for j_ in range(i_ + 1, 9)]
offd.sort(reverse=True)

sus = R['sus_idx']; smaj = R['sus_maj']; smn = R['sus_majn']
so = np.lexsort((pj[sus], -smn))
pick = list(so[:35])
lab_s = {int(sus[i]): f'{y[sus[i]]}→{CLASSES[smaj[i]]} {smn[i]}/10' for i in range(len(sus))}
idx_s = [19001] + [int(sus[i]) for i in pick]
nb19 = J['idx19001']['neighbours']
from collections import Counter
c19 = Counter(nb19).most_common(1)[0]
lab_s[19001] = f'a→{c19[0]} {c19[1]}/10 (#19001)'
FIG['suspects'] = fig2uri(gallery(idx_s, lambda i: lab_s.get(i, ''), tsize=6.8))
SP = R['sus_pairs']
sp_list = sorted([(SP[i_, j_], CLASSES[i_], CLASSES[j_]) for i_ in range(9) for j_ in range(9) if SP[i_, j_] > 0], reverse=True)[:8]

# ============ 10. near-duplicates ============
nd = R['nd']; nj = R['nj']; ndm = R['ndm']; njm = R['njm']
fig, ax = plt.subplots(figsize=(9, 3.1))
bns = np.linspace(0.04, 0.15, 90)
ax.hist(nd[~junk], bns, color=BLUE, label='not flagged')
ax.hist(nd[junk], bns, color=MUTED, label='flagged junk')
ax.hist(ndm, bns, histtype='step', color=INK, lw=1.2, label='NN among mirrored copies')
ax.set_xlabel('nearest-neighbour distance (RMS per pixel, raw)'); ax.set_ylabel('images'); ax.legend(loc='upper right')
ax.set_title(f'Nearest-neighbour distances: no near-duplicate spike (min {nd.min():.3f}, median {np.median(nd):.3f})', loc='left')
FIG['nd_hist'] = fig2uri(fig)
pairs = {}
for i in np.argsort(nd):
    a_, b_ = sorted((int(i), int(nj[i])))
    pairs.setdefault((a_, b_), nd[i])
pairs_sorted = sorted(pairs.items(), key=lambda t: t[1])
ND_T = 0.06
close = [(p, d_) for p, d_ in pairs_sorted if d_ < ND_T]
close_diff = sum(1 for (a_, b_), d_ in close if y[a_] != y[b_])
close_junk = sum(1 for (a_, b_), d_ in close if junk[a_] and junk[b_])
mp = {}
for i in np.argsort(ndm):
    a_, b_ = sorted((int(i), int(njm[i])))
    mp.setdefault((a_, b_), ndm[i])
mp_sorted = sorted(mp.items(), key=lambda t: t[1])
fig, axes = plt.subplots(2, 10, figsize=(10 * 1.1, 2 * 1.6))
for j, ((a_, b_), d_) in enumerate(pairs_sorted[:5]):
    show(axes[0, 2 * j], X[a_], f'#{a_} ({y[a_]})', tsize=7.5); show(axes[0, 2 * j + 1], X[b_], f'#{b_} ({y[b_]})\nRMS {d_:.3f}', tsize=7.5)
for j, ((a_, b_), d_) in enumerate(mp_sorted[:5]):
    show(axes[1, 2 * j], X[a_], f'#{a_} ({y[a_]})', tsize=7.5); show(axes[1, 2 * j + 1], mirror(X[b_]), f'#{b_} ({y[b_]}) mirrored\nRMS {d_:.3f}', tsize=7.5)
for j in range(5):
    for r_ in range(2):
        axes[r_, 2 * j + 1].set_position(axes[r_, 2 * j + 1].get_position())
fig.subplots_adjust(wspace=0.08, hspace=0.55)
FIG['nd_pairs'] = fig2uri(fig)

# ============ 11. baselines ============
B = J['baselines']
cm1 = R['cm_logreg_pca50']; cm2 = R['cm_hgb_hand']
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
for ax, cm, t in [(axes[0], cm1, f'Logistic regression, PCA-50 pixels: {B["logreg_pca50"]["acc"]*100:.1f}%'),
                  (axes[1], cm2, f'Gradient boosting, {J["n_hand_features"]} hand features: {B["hgb_hand"]["acc"]*100:.1f}%')]:
    im = ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
    for i_ in range(9):
        for j_ in range(9):
            v = cm[i_, j_]
            if v >= 0.05: ax.text(j_, i_, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=7.5, color='white' if v > 0.5 else INK)
    ax.set_xticks(range(9), CLASSES); ax.set_yticks(range(9), CLASSES); ax.set_xlabel('predicted'); ax.set_ylabel('true')
    ax.set_title(t, loc='left', fontsize=9.5)
fig.tight_layout()
FIG['cm'] = fig2uri(fig)
cmo = [(cm2[i_, j_] + cm2[j_, i_], CLASSES[i_], CLASSES[j_]) for i_ in range(9) for j_ in range(i_ + 1, 9)]
cmo.sort(reverse=True)

# ============ numbers for text ============
six = [CLASSES.index(c) for c in 'abcehk']
def rate_at(t):
    k_ = np.argmin(np.abs(R['thr_grid'] - t)); return float(np.mean([R['flag_rate'][c, k_] for c in six]))
r50, r20, r10 = rate_at(0.5), rate_at(0.2), rate_at(0.1)
jest_lo, jest_hi = int(round(r50 * N)), int(round(r10 * N))
pj_core = int((pj > 0.9).sum())
crude = J['crude']

# ============ HTML ============
def img(key, alt, maxw=None):
    st = f' style="max-width:{maxw}px"' if maxw else ''
    return f'<figure><img src="{FIG[key]}" alt="{html.escape(alt)}"{st}></figure>'

def cap(text):
    return f'<p class="cap">{text}</p>'

def section(sid, title, body):
    return f'<section id="{sid}"><h2>{title}</h2>{body}</section>'

def tile(label, value, sub=''):
    return f'<div class="tile"><div class="tl">{label}</div><div class="tv">{value}</div><div class="ts">{sub}</div></div>'

S = []
toc = [('s1', 'Key numbers'), ('s2', 'How the images were made'), ('s3', 'Class gallery'), ('s4', 'Class balance'),
       ('s5', 'Intensity'), ('s6', 'Fourier-structure evidence'), ('s7', 'Radial and angular structure'),
       ('s8', 'Junk single-line images'), ('s9', 'Embedding and neighbour labels'), ('s10', 'Near-duplicates'),
       ('s11', 'Quick baseline'), ('s12', 'Findings and decisions')]

tiles = ''.join([
    tile('Images', f'{N:,}', 'one file, already shuffled'),
    tile('Shape', '32 × 32', 'single channel'),
    tile('dtype', 'float32', ''),
    tile('Value range', '[0, 1]', 'every image: min 0, max 1'),
    tile('Classes', '9', 'a b c d e f g h k'),
    tile('Imbalance', f'{J["imbalance"]:.2f}×', f'{counts.max():,} g / {counts.min():,} e'),
    tile('Junk lines', f'~{r50*100:.0f}–{r10*100:.0f}%', f'{junk.sum():,} flagged; {jest_lo:,}–{jest_hi:,} est.'),
    tile('Best quick baseline', f'{B["hgb_hand"]["acc"]*100:.0f}%', f'{B["hgb_hand"]["acc_clean"]*100:.0f}% on non-junk test'),
])
S.append(section('s1', '1. Key numbers', f'<div class="tiles">{tiles}</div>' + cap(
    'Balanced, small, single-channel data. The two numbers that matter most for modelling: about a tenth of the labels are '
    f'noise (junk line images with random labels, so they cap test accuracy near {100-r10*800/9:.0f}–{100-r50*800/9:.0f}%), and hand-made Fourier features already reach '
    f'{B["hgb_hand"]["acc"]*100:.0f}%, which suggests that a small CNN should do well.')))

# ---- diagram ----
steps = [
    ('Real 32×32 image', 'non-negative?', '?', 'DC is always the maximum, which a non-negative image guarantees (|F(0)| = Σx ≥ |F(k)|)'),
    ('2-D FFT', 'complex spectrum', '✔', 'point symmetry exact to 2e-15, so the input was real (Hermitian spectrum)'),
    ('|F|  magnitude', 'phase discarded', '✔', 'only one real channel; no phase. The same 180° symmetry also holds on Nyquist row/col 0'),
    ('fftshift', 'DC → (16,16)', '✔', 'argmax at (16,16) in 100%; row/col 0 = unpaired Nyquist'),
    ('log scaling', 'log |F| (+ε?)', '?', f'median pixel {J["sim_stats"]["dataset"]["median"]:.2f}; simulated linear {J["sim_stats"]["linear |F|"]["median"]:.3f}, log {J["sim_stats"]["log |F|"]["median"]:.2f}'),
    ('min-max', 'per image → [0, 1]', '✔', 'min = 0 and max = 1 in every image; exactly one pixel equals 1'),
]
W_, H_ = 1080, 196
bx = 160; gap = (W_ - 20 - 6 * bx) / 5
svg = [f'<svg viewBox="0 0 {W_} {H_}" role="img" aria-label="Likely generation pipeline" class="diag">',
       '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>']
for i_, (t1, t2, mark, ev) in enumerate(steps):
    x0 = 10 + i_ * (bx + gap)
    ok_ = mark == '✔'
    stroke = BLUE if ok_ else '#eb6834'
    svg.append(f'<rect x="{x0}" y="20" width="{bx}" height="78" rx="8" fill="#ffffff" stroke="{stroke}" stroke-width="2"/>')
    svg.append(f'<text x="{x0+bx/2}" y="52" text-anchor="middle" font-size="15" font-weight="600" fill="{INK}">{html.escape(t1)}</text>')
    svg.append(f'<text x="{x0+bx/2}" y="76" text-anchor="middle" font-size="12.5" fill="{INK2}">{html.escape(t2)}</text>')
    svg.append(f'<circle cx="{x0+bx-4}" cy="24" r="13" fill="{stroke}"/>')
    svg.append(f'<text x="{x0+bx-4}" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">{"✔" if ok_ else "?"}</text>')
    # evidence text (wrapped)
    words = ev.split(); lines = []; cur = ''
    for w__ in words:
        if len(cur) + len(w__) + 1 > 25: lines.append(cur); cur = w__
        else: cur = (cur + ' ' + w__).strip()
    lines.append(cur)
    for li, ln in enumerate(lines[:7]):
        svg.append(f'<text x="{x0+4}" y="{122+li*16}" font-size="11.5" fill="{INK2}">{html.escape(ln)}</text>')
    if i_ < 5:
        svg.append(f'<line x1="{x0+bx+3}" y1="59" x2="{x0+bx+gap-3}" y2="59" stroke="{INK2}" stroke-width="1.6" marker-end="url(#ar)"/>')
svg.append('</svg>')
diag = '\n'.join(svg)
legend = (f'<p class="legend"><span class="chip" style="background:{BLUE}">✔</span> verified directly in the data &nbsp; '
          f'<span class="chip" style="background:#eb6834">?</span> hypothesis that the evidence supports but does not prove</p>')
sim = J['sim_stats']
simrows = ''.join(f'<tr><td>{k}</td><td>{v["median"]:.3f}</td><td>{v["frac_gt_half"]*100:.1f}%</td><td>{v["dc_neigh"]:.2f}</td></tr>'
                  for k, v in sim.items())
S.append(section('s2', '2. How the images were probably made', diag + legend + cap(
    'Every image looks like a centred Fourier <b>magnitude</b> spectrum of a real 32×32 picture, with the phase thrown away. '
    'So the classes are defined by <i>frequency content</i>: rings, spirals, crossings and fringes in frequency space, not by objects. '
    'The phase is gone, so spatial position is invisible, and the "image" cannot be shifted or cropped like a photo.') +
    '<h3>Is there a log step?</h3>' + img('scaling', 'pixel histograms vs simulated scalings') +
    f'<table class="t"><thead><tr><th>source</th><th>median pixel</th><th>pixels &gt; 0.5</th><th>mean of DC neighbours</th></tr></thead><tbody>{simrows}</tbody></table>' +
    img('scaling_ex', 'synthetic spatial images and their spectra', maxw=620) +
    cap('Test: 4,000 synthetic non-negative spatial images (blobs, gratings, rings, smoothed noise) were transformed with four candidate scalings, '
        f'then min-max scaled. Linear or sqrt magnitude puts almost every pixel near 0 (median {sim["linear |F|"]["median"]:.3f} / {sim["sqrt |F|"]["median"]:.3f}). '
        f'The dataset (median {sim["dataset"]["median"]:.2f}, DC neighbours {sim["dataset"]["dc_neigh"]:.2f}) sits between pure log|F| (median {sim["log |F|"]["median"]:.2f}) and log(1+|F|) ({sim["log(1+|F|)"]["median"]:.2f}), '
        'i.e. inside the log family. The exact offset depends on the unknown scale of the original images. '
        'Verdict: a log-type transform (log(ε+|F|) or dB) is <b>strongly supported</b> over linear or sqrt magnitude. The exact ε cannot be recovered after min-max. '
        'For modelling, this means pixel values are already compressed and roughly bell-shaped, so no further log or standardisation step is needed.')))

S.append(section('s3', '3. Class gallery', img('gallery', 'random samples per class with mean and std') + cap(
    'Twelve random images per class, then the class mean and per-pixel std (each with its own contrast). Titles in red are images the junk detector in section 8 flags. '
    'Rough look: a/k concentric rings or ellipses; e and f spirals (see the handedness section), b weaker swirls; c, h diffuse blobs; d dotted fringes along one axis; g crossed lines. '
    'Because every class has a strong common DC peak, the class means are almost identical. The information is in fine texture, which favours convolutional features over global statistics.')))

S.append(section('s4', '4. Class balance', img('balance', 'class counts') + cap(
    f'Classes are near-uniform ({counts.min():,}–{counts.max():,}, ratio {J["imbalance"]:.2f}). No re-weighting is needed; a stratified split is still cheap insurance. '
    f'There are no exact duplicates, and the file order is already shuffled (longest same-label run {J["longest_label_run"]}; '
    f'adjacent-same-label rate {J["same_label_adjacent_frac"]:.3f} vs {J["same_label_adjacent_expected"]:.3f} expected at random).')))

S.append(section('s5', '5. Intensity', img('px_hist', 'per-class pixel histograms') + img('img_stats', 'per-image mean and std') + cap(
    f'Pixel distributions overlap almost completely (class mean pixel {R["class_mean_px"].min():.3f}–{R["class_mean_px"].max():.3f}). '
    'Per-image brightness or contrast alone will not separate classes, and the per-image min-max scaling means that brightness carries no absolute meaning. '
    'Brightness or contrast jitter as augmentation is low-value but harmless if it ends with re-scaling to [0, 1].')))

S.append(section('s6', '6. Fourier-structure evidence', img('fourier1', 'symmetry error, argmax and argmin heatmaps') + cap(
    f'Point symmetry about (16,16) holds to floating-point noise in all {N:,} images (largest error {J["sym_err_max"]:.1e}, {J["sym_err_n_exact"]:,} exactly 0), '
    'while the mirror control shows differences of 0.1–1. The maximum is always the centre pixel (DC). '
    f'The minimum sits most often at {argmin_top[0][:2]} and {argmin_top[1][:2]}, the self-paired Nyquist and DC-axis positions, where the Fourier coefficient is real and can cross zero.') +
    img('fourier2', 'Nyquist row/col means') + cap(
    f'Row 0 and column 0 have no symmetric partner: they hold the Nyquist frequency ±16, which in an fftshifted even-size spectrum is its own partner '
    f'(x[0,j] = x[0,32−j] holds to {J["nyq_row_selfsym_err"]:.0e}). Their mean ({ny["row0"]:.3f}/{ny["col0"]:.3f}) is close to rows 1 and 31 ({ny["row1"]:.3f}), '
    f'so they are a normal continuation of the high-frequency fall-off, not a defect. The interior mean is {ny["interior"]:.3f}, because the bright centre lifts it.') +
    img('fourier_ex', 'example rotated 180 degrees', maxw=900) + cap(
    '<b>For augmentation:</b> rotating 180° about the DC pixel returns the same image, so it adds nothing. A horizontal flip equals a vertical flip, because each one is the other followed by a 180° rotation. '
    'Translations, crops, random-resized-crops and padding shifts move DC off-centre and break the point symmetry, giving images that cannot occur. Avoid them. '
    'Note that numpy flips (x[:, ::-1]) shift DC to column 15; a correct mirror is x[i, 32−j], i.e. a flip plus a roll by 1.')))

S.append(section('s7', '7. Radial and angular structure',
    '<h3>Radial energy profile</h3>' + img('radial', 'radial profiles') + img('radial_dev', 'radial profile deviation') + cap(
    'Mean brightness against distance from DC (flagged junk excluded). All classes share the same steep fall-off. '
    'The class differences are at most ±0.06 and sit mostly at radii 1–4: a dips at r=1 and bumps at r=3 (the first ring), h dips at r=3, g bumps at r=2–3, '
    'and d and k bump at r=1. Radius is a weak but real cue, so a model needs angular and texture patterns on top of it.') +
    '<h3>Angular profile, aligned to each image\'s dominant orientation</h3>' + img('angular', 'aligned angular profiles') + cap(
    'Each image\'s angular profile (radii 3–14, folded to 180° by the symmetry) is rotated so that its dominant orientation sits at 0°. '
    'A tall narrow peak means strong anisotropy. d has the sharpest single peak (fringes along one axis). '
    'g has two peaks at about ±20° because the moment axis bisects the X, so its two arms are typically only ~40–50° apart, not 90°. h is the flattest (most isotropic). '
    'The few-degree offset of the peaks is a small bias between the second-moment axis and the brightest direction.') +
    '<h3>Dominant orientation per class</h3>' + img('orient', 'orientation histograms') + cap(
    'Dominant orientation = principal axis of the bright structure <i>in the spectrum</i> (the spatial pattern is elongated perpendicular to it). '
    'Orientation is <b>not</b> uniform within classes, and it differs between them. Axial (circular) means: ' +
    ', '.join(f'{k} {v:.0f}°' for k, v in orient_med.items()) + '. '
    'The images have a strong preferred tilt (mostly 90–180°, i.e. vertical to descending-diagonal), and the tilt is partly class-specific. '
    'So <b>rot90 and transpose are not safe by default</b>: they would create orientations that this source rarely produces, and they could move one class into another\'s orientation range. '
    'Since the hidden test set is "from the same source", orientation is probably a real cue. Test rot90 only as an ablation.') +
    '<h3>Spiral handedness</h3>' + img('hand', 'handedness histograms') + img('hand_gal', 'handedness gallery') + cap(
    'Heuristic: unwrap each image to polar (r, φ) coordinates. A spiral arm becomes a tilted ridge, and the normalised gradient cross-moment '
    'Σ ∂P/∂φ·∂P/∂r / (Σ(∂P/∂φ)² + Σ(∂P/∂r)²) gives the sign of the tilt (≈0 for rings and straight lines). It is calibrated on a synthetic spiral '
    f'(counter-clockwise going outward → {J["hand_of_ccw_spiral"]:+.2f}). Mirroring negates it exactly (checked: error {J["hand_flip_check"]:.0e}). '
    f'Result: f is {neg_frac["f"]*100:.0f}% negative and e {neg_frac["e"]*100:.0f}% negative, so both are almost always counter-clockwise-outward spirals. '
    f'b is not ({neg_frac["b"]*100:.0f}% negative), so b is not a mirror-image f. '
    '<b>Verdict:</b> handedness is consistent within classes, so left-right or up-down flips would create opposite-handed spirals that never occur in the data. '
    'Treat flips as <b>unsafe</b> unless an ablation shows otherwise.')))

S.append(section('s8', '8. Junk "single-line" images',
    '<div class="callout"><b>Detector.</b> Stage 1, hand-made line features: for 180 angles, the mean brightness along a line through DC (|t| = 3–14 px) minus the mean of parallel bands 4–8 px away '
    '(a band-limited Radon contrast). From the best angle: the contrast, the best contrast at an angle ≥25° away (catches crosses), roughness along the line (catches dotted fringes), '
    'and the rank-1 energy fraction of the image resampled in the line\'s own frame (a line plus parallel streaks is almost rank-1). '
    f'Stage 2, a self-trained detector: images with seed score &gt; 0.80 ({J["junk"]["n_seed_pos"]}) and &lt; 0.55 ({J["junk"]["n_seed_neg"]:,}) train a logistic regression on '
    'PCA-40 of the orientation-normalised image plus the four line features. Its 5-fold out-of-fold probability scores every image. Threshold 0.5.</div>' +
    img('junk_hist', 'junk score histograms') + cap(
    f'The stage-1 score already shows a shoulder of line images. Stage 2 makes it strongly bimodal: {pj_core:,} images above 0.9, {junk.sum():,} above 0.5. '
    f'The crude elongation measure from the earlier look matches √(eigenvalue ratio): {crude["sqrt_gt6"]} above 6 and {crude["sqrt_gt4"]} above 4. It undercounts by about 4×.') +
    '<h3>Highest scores</h3>' + img('junk_top', 'top flagged') +
    '<h3>Just above the threshold (0.50–0.62)</h3>' + img('junk_above', 'just above threshold') +
    '<h3>Just below the threshold (0.38–0.50)</h3>' + img('junk_below', 'just below threshold') +
    '<h3>Lower band (0.10–0.30): where real d and g images start to appear</h3>' + img('junk_low', 'low band') +
    '<h3>Random unflagged</h3>' + img('junk_clean', 'random unflagged') + cap(
    'Judge the threshold by eye. Above it, almost everything is a single bright line with parallel streaks. Just below, most images are <i>still</i> single lines (shorter or thicker), '
    'so 0.5 is a conservative cut that undercounts junk. Real dotted d and crossed g images only start to appear at lower scores.') +
    img('junk_class', 'per-class flagged vs expected and flag-rate curves') + cap(
    f'At 0.5 the flags follow class size (χ² p = {ch["p"]:.2f}), as label-independent junk with random labels would. '
    f'Lowering the threshold makes d, f and g pull away (χ² p = {J["junk"]["chi_0.2"]["p"]:.0e} at 0.2), because legitimate line-like images get caught. '
    f'The six classes without line-like structure (a b c e h k) give a cleaner junk rate: {r50*100:.1f}% at 0.5, {r20*100:.1f}% at 0.2, {r10*100:.1f}% at 0.1.') +
    img('junk_orient', 'flagged line orientations', maxw=900) + cap(
    f'Flagged lines lie between {jq[0]:.0f}° and {jq[2]:.0f}° of horizontal (5–95%, median {jq[1]:.0f}°; negative = descending to the right), the same tilt bias as the real images. '
    'They are not isotropic, which hints that the junk comes from the same generator with a degenerate (1-D) spatial input.') +
    f'<div class="callout"><b>Estimate:</b> about <b>{r50*100:.0f}–{r10*100:.0f}% of the data ({jest_lo:,}–{jest_hi:,} images)</b> are junk lines with random labels. '
    f'There are {junk.sum():,} at the conservative threshold and {pj_core:,} high-confidence cases. Confidence: <b>medium-high</b> that the share is 9–11%; low for any single image near the threshold. '
    'Independent check: the baseline in section 11 gets chance-level accuracy on flagged test images (≈12–15%), so their labels carry no signal.</div>'))

S.append(section('s9', '9. Embedding and neighbour labels', img('pca', 'PCA explained variance', maxw=800) + cap(
    f'Pixel-space PCA is spread out: 50 components explain {J["pca_cum"]["50"]*100:.0f}% and 200 explain {J["pca_cum"]["200"]*100:.0f}%. Much of the variance is high-frequency texture, '
    'and the same shape at a different angle is a different direction in pixel space. Raw-pixel linear models will struggle; local, weight-shared filters (a CNN) suit this data.') +
    img('tsne', 't-SNE coloured by class', maxw=900) + img('tsne_sm', 't-SNE small multiples', maxw=900) + cap(
    'Without junk, classes form overlapping regions rather than islands in raw-pixel t-SNE. Junk lines (×) gather in their own areas with mixed labels, because they are similar to each other and to nothing else. '
    'The small multiples show the spread of each class.') +
    img('knn', 'kNN agreement', maxw=900) + img('nbmat', 'neighbour class matrix', maxw=560) + cap(
    f'Non-junk images agree with {R["clean_agree"].mean()*100:.0f}% of their 10 nearest neighbours on average; junk images are near chance ({ag[junk].mean()*100:.0f}%). '
    'The pairs that mix most in pixel space (both directions summed) are ' + ', '.join(f'{a}↔{b} ({v:.2f})' for v, a, b in offd[:4]) + '. '
    'This is raw-pixel kNN, which is orientation-sensitive, so low agreement means "looks different in pixels", not necessarily "mislabelled".') +
    '<h3>Strongest non-junk suspects</h3>' + img('suspects', 'suspect gallery') + cap(
    f'Non-junk images whose 10 neighbours (non-junk only) mostly (≥7) carry another label: {J["n_suspects"]} in total. Commonest moves: ' +
    ', '.join(f'{a}→{b} {n}' for n, a, b in sp_list[:6]) + '. '
    f'#19001 (labelled a, looks like g crossed lines) is shown first: its pixel neighbours are {", ".join(nb19)}, so pixel kNN does <i>not</i> catch it. '
    'Treat this list as candidates for review, not for automatic removal. A better suspect list would come from a trained CNN\'s out-of-fold losses.')))

S.append(section('s10', '10. Near-duplicates', img('nd_hist', 'NN distance histogram', maxw=900) + img('nd_pairs', 'closest pairs') + cap(
    f'There is no near-duplicate spike. The closest pair is {nd.min():.3f} RMS apart, against a typical NN distance of {np.median(nd):.3f}. '
    f'Only {len(close)} pairs are closer than {ND_T}; {close_junk} of them are junk–junk pairs (straight lines look alike), and {close_diff} have different labels. '
    'The left shoulder of the histogram is junk. Top row: closest pairs. Bottom row: closest pairs after mirroring one image (plausible mirrored copies), also all lines. '
    'Train/validation leakage through duplicates is <b>not</b> a concern; a plain stratified split is fine.')))

brows = ''.join(f'<tr><td>{nm}</td><td>{B[k]["acc"]*100:.1f}%</td><td>{B[k]["acc_clean"]*100:.1f}%</td><td>{B[k]["acc_junk"]*100:.1f}%</td></tr>'
                for k, nm in [('logreg_pca50', 'Logistic regression, standardised PCA-50 of pixels'),
                              ('logreg_hand', f'Logistic regression, {J["n_hand_features"]} hand features'),
                              ('hgb_hand', f'Hist. gradient boosting, {J["n_hand_features"]} hand features')])
S.append(section('s11', '11. Quick baseline',
    f'<table class="t"><thead><tr><th>model (80/20 stratified, seed 0, {B["hgb_hand"]["n_te"]:,} test)</th><th>test acc</th><th>non-junk test ({B["hgb_hand"]["n_te"]-B["hgb_hand"]["n_te_junk"]:,})</th><th>junk test ({B["hgb_hand"]["n_te_junk"]})</th></tr></thead><tbody>{brows}</tbody></table>' +
    img('cm', 'confusion matrices') + cap(
    'Hand features: radial profile (17), aligned angular profile (36), orientation (sin/cos 2θ), anisotropy, handedness, 4 line features, mean, std. '
    f'They beat raw-pixel PCA by a wide margin. This confirms that the useful signal is in rotation-aware radial and angular structure. '
    'Most confused (hand-feature model, both directions summed): ' + ', '.join(f'{a}↔{b} ({v:.2f})' for v, a, b in cmo[:4]) + '. '
    f'Junk test images score at chance, so the attainable test accuracy is capped near {100-r10*800/9:.0f}–{100-r50*800/9:.0f}% if the hidden set has the same junk share.')))

dec = [
    ('~9–11% junk line images with random labels in every class (χ² p≈0.36 at the cut)', 'cleaning', 'Drop flagged images (p > 0.5) from training; report results with and without dropping. Keep an eye on images near the threshold.', 'medium-high'),
    (f'Junk caps achievable accuracy near {100-r10*800/9:.0f}–{100-r50*800/9:.0f}%; junk test images score at chance', 'split / evaluation', 'Report validation accuracy on all and on non-junk; do not chase the last few % on noisy labels.', 'high'),
    ('Images are log-magnitude, fftshifted, per-image min-max spectra; exact point symmetry', 'preprocessing', 'Use the [0,1] input as is (no log, no per-image standardisation needed). Optionally crop to the half-plane or average x and its 180° rotation (no-op). Rescaling must live inside the model.', 'high'),
    ('Shifts, crops and padding break the DC-centred structure', 'augmentation', 'No translation, crop or zoom augmentation.', 'high'),
    ('180° rotation is the identity; H-flip = V-flip', 'augmentation', 'Never use rot180; at most one flip type, and see the next row.', 'high'),
    ('Spirals are one-handed (f 92%, e 93% CCW-outward); flips reverse handedness', 'augmentation', 'No flips by default; test as an ablation.', 'medium'),
    ('Orientation is anisotropic and partly class-specific', 'augmentation / architecture', 'No rot90/transpose by default; small-angle (±10–15°) rotation about DC is the only plausible geometric augmentation, so ablate it.', 'medium'),
    ('Signal is in fine radial/angular texture; hand features give 70%', 'architecture', 'A small CNN (3–4 conv blocks, global pooling) should beat this easily. Optionally add a polar-resampled branch or coord channels (radius).', 'medium'),
    ('Data are small (32×32×1) and accuracy and efficiency are both ranked', 'efficiency', 'Start with ~50–200k parameters; trade width for depth. Exploit the symmetry: half the spectrum carries all information.', 'medium'),
    ('No near-duplicates; classes balanced; file pre-shuffled', 'split', 'Single stratified 80/20 (or 5-fold CV for model selection) with a fixed seed; no grouping needed.', 'high'),
    ('Confusable groups: ' + ', '.join(f'{a}/{b}' for v, a, b in cmo[:3]), 'architecture / evaluation', 'Inspect per-class recall for these; consider label smoothing; review suspect gallery for mislabels.', 'medium'),
]
drows = ''.join(f'<tr><td>{html.escape(a)}</td><td><span class="tag">{b}</span></td><td>{html.escape(c)}</td><td>{d}</td></tr>' for a, b, c, d in dec)
openq = [
    'Is the hidden test set also ~10% junk? If yes, dropping junk from training costs nothing; if the test set is clean, it helps.',
    'Should junk be dropped, kept, or relabelled as a soft/uniform target? Try all three in a quick ablation.',
    'Do flips or rot90 really hurt? The orientation and handedness bias says yes, but only an ablation on a CNN can confirm it.',
    'Where exactly does junk stop? Images with junk probability 0.1–0.5 are mixed; a CNN trained on clean data plus its out-of-fold loss could refine the list.',
    f'Are c, e and b separable at all beyond ~{B["hgb_hand"]["acc_clean"]*100:.0f}%, or is there label overlap? Look at CNN confusion after cleaning.',
    'Was the log transform log|F| or log(1+|F|) on 0–255 data? It does not matter for modelling, but it is worth one sentence in the report.',
]
S.append(section('s12', '12. Findings → decisions',
    f'<div class="tw"><table class="t dec"><thead><tr><th>finding</th><th>decision area</th><th>suggested option</th><th>confidence</th></tr></thead><tbody>{drows}</tbody></table></div>'
    '<h3>Open questions</h3><ul>' + ''.join(f'<li>{html.escape(q)}</li>' for q in openq) + '</ul>'))

CSS = f"""
:root {{ color-scheme: light; --surface:{SURF}; --page:#f9f9f7; --ink:{INK}; --ink2:{INK2}; --muted:{MUTED}; --grid:{GRID}; --accent:{BLUE}; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--page); color:var(--ink); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 24px 16px 80px; }}
header h1 {{ font-size: 28px; margin: 8px 0 4px; }}
header p {{ color: var(--ink2); margin: 0 0 16px; max-width: 900px; }}
nav.toc {{ background: var(--surface); border: 1px solid var(--grid); border-radius: 10px; padding: 12px 16px; margin: 12px 0 24px; }}
nav.toc ol {{ columns: 3 220px; margin: 0; padding-left: 20px; }}
nav.toc a {{ color: var(--accent); text-decoration: none; }} nav.toc a:hover {{ text-decoration: underline; }}
section {{ background: var(--surface); border: 1px solid var(--grid); border-radius: 12px; padding: 18px 20px; margin: 0 0 22px; }}
h2 {{ font-size: 21px; margin: 0 0 12px; }} h3 {{ font-size: 16px; margin: 20px 0 6px; color: var(--ink); }}
figure {{ margin: 8px 0; }} figure img {{ width: 100%; height: auto; display: block; image-rendering: auto; }}
.cap {{ color: var(--ink2); margin: 6px 0 14px; max-width: 980px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 12px; }}
.tile {{ border: 1px solid var(--grid); border-radius: 10px; padding: 10px 12px; background: #fff; }}
.tl {{ font-size: 12.5px; color: var(--ink2); }} .tv {{ font-size: 26px; font-weight: 600; margin: 2px 0; }} .ts {{ font-size: 12px; color: var(--muted); }}
table.t {{ border-collapse: collapse; margin: 10px 0; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
table.t th, table.t td {{ border-bottom: 1px solid var(--grid); padding: 6px 10px; text-align: left; vertical-align: top; }}
table.t th {{ color: var(--ink2); font-weight: 600; }}
.tw {{ overflow-x: auto; }} table.dec td:first-child {{ min-width: 220px; }}
.tag {{ display:inline-block; background:#eef4fd; color:#184f95; border-radius: 6px; padding: 1px 7px; font-size: 12px; white-space: nowrap; }}
.callout {{ background: #f4f8fe; border-left: 4px solid var(--accent); padding: 10px 14px; border-radius: 6px; margin: 10px 0; color: var(--ink); }}
.legend {{ color: var(--ink2); font-size: 13.5px; }} .chip {{ display:inline-block; width:20px; height:20px; border-radius:10px; color:#fff; text-align:center; font-weight:700; line-height:20px; font-size:12px; }}
svg.diag {{ width: 100%; height: auto; display: block; }}
@media (max-width: 640px) {{ main {{ padding: 12px 16px 60px; }} section {{ padding: 14px 12px; }} .tv {{ font-size: 22px; }} }}
"""
html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spectrum Dataset EDA</title>
<style>{CSS}</style></head>
<body><main>
<header><h1>Visual EDA: 9-class 32×32 dataset</h1>
<p>A visual overview to help decide what the real EDA should cover. student_dataset.npz has {N:,} images. All numbers come from <code>src/compute.py</code>; figures come from <code>src/build_html.py</code>.
Colour key: one fixed colour per class across all charts. Light grey means "all classes" for reference.</p></header>
<nav class="toc"><b>Contents</b><ol>{''.join(f'<li><a href="#{a}">{b}</a></li>' for a, b in toc)}</ol></nav>
{''.join(S)}
</main></body></html>"""
with open(OUT, 'w') as f:
    f.write(html_doc)
print('wrote', OUT, f'{os.path.getsize(OUT)/1e6:.2f} MB')
print(json.dumps(dict(r50=r50, r20=r20, r10=r10, jest=(jest_lo, jest_hi), core=pj_core, orient_med=orient_med, orient_R=orient_R,
                      neg_frac=neg_frac, offd=offd[:5], cmo=cmo[:5], sp_list=[(int(a), b, c) for a, b, c in sp_list[:6]],
                      close=len(close), close_diff=close_diff, close_junk=close_junk, argmin_top=argmin_top, jq=jq.tolist(),
                      mirror_close=[(k, float(v)) for k, v in mp_sorted[:3]]), indent=0, default=str))
