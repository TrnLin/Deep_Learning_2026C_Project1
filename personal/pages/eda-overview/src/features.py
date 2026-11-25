"""Shared feature extraction for the EDA overview (numpy + scipy.sparse only)."""
import numpy as np
from scipy import sparse

DATA = '/localhome/local-lintran/Coding/Deep_Learning_2026C_Project1/student_dataset.npz'
CLASSES = list('abcdefghk')
C0 = 16.0  # DC position (row, col)


def load():
    d = np.load(DATA, allow_pickle=False)
    return d['images'], d['labels']


def bilinear_matrix(rows, cols):
    """Sparse (n_points x 1024) matrix that bilinearly samples a 32x32 image at (rows, cols)."""
    rows = np.clip(np.asarray(rows, float).ravel(), 0, 31 - 1e-9)
    cols = np.clip(np.asarray(cols, float).ravel(), 0, 31 - 1e-9)
    r0 = np.floor(rows).astype(int); c0 = np.floor(cols).astype(int)
    fr = rows - r0; fc = cols - c0
    n = len(rows); I = np.repeat(np.arange(n), 4)
    J = np.stack([r0 * 32 + c0, r0 * 32 + c0 + 1, (r0 + 1) * 32 + c0, (r0 + 1) * 32 + c0 + 1], 1).ravel()
    W = np.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], 1).ravel()
    return sparse.csr_matrix((W, (I, J)), shape=(n, 1024))


def angle_to_rc(theta_deg, t, off=0.0):
    """Point at distance t along direction theta (deg, CCW from +x, y up) and perpendicular offset off."""
    th = np.deg2rad(theta_deg)
    ux, uy = np.cos(th), np.sin(th)          # along
    px, py = -np.sin(th), np.cos(th)         # perpendicular
    x = t * ux + off * px; yv = t * uy + off * py
    return C0 - yv, C0 + x                   # row, col


# ---------------- line (Radon-style) profile ----------------
ANG = np.arange(0, 180, 1.0)
T_LINE = np.concatenate([np.arange(-14, -2.9, 0.5), np.arange(3, 14.01, 0.5)])   # skip DC blob |t|<3
OFFS = np.array([-8, -7, -6, -5, -4, 4, 5, 6, 7, 8], float)


def line_operators():
    """Return two dense (1024 x n_ang) operators: mean along the central line, mean over parallel side bands."""
    L = np.zeros((len(ANG), 1024)); B = np.zeros((len(ANG), 1024))
    for i, a in enumerate(ANG):
        r, c = angle_to_rc(a, T_LINE)
        L[i] = np.asarray(bilinear_matrix(r, c).mean(0)).ravel()
        tt = np.tile(T_LINE, len(OFFS)); oo = np.repeat(OFFS, len(T_LINE))
        r, c = angle_to_rc(a, tt, oo)
        inside = (r >= 0) & (r <= 31) & (c >= 0) & (c <= 31)
        B[i] = np.asarray(bilinear_matrix(r[inside], c[inside]).mean(0)).ravel()
    return L.T, B.T


def line_scores(X):
    Xf = X.reshape(len(X), -1).astype(np.float64)
    L, B = line_operators()
    lm = Xf @ L; bm = Xf @ B                      # (N, 180)
    contrast = lm - bm
    k = contrast.argmax(1)
    best = contrast[np.arange(len(X)), k]
    # best contrast at an angle >= 25 deg away (circular over 180)
    d = np.abs(ANG[None, :] - ANG[k][:, None]); d = np.minimum(d, 180 - d)
    second = np.where(d >= 25, contrast, -np.inf).max(1)
    return dict(line_mean=lm, band_mean=bm, contrast=contrast, theta=ANG[k], best=best, second=second,
                line_val=lm[np.arange(len(X)), k], band_val=bm[np.arange(len(X)), k])


def along_line_profile(X, theta):
    """Samples along the chosen line (t=-14..14) for each image -> (N, len(T))."""
    t = np.arange(-14, 14.01, 0.5)
    out = np.zeros((len(X), len(t)))
    for a in np.unique(theta):
        idx = np.where(theta == a)[0]
        r, c = angle_to_rc(a, t)
        M = bilinear_matrix(r, c)
        out[idx] = (M @ X[idx].reshape(len(idx), -1).T).T
    return t, out


# ---------------- moments / orientation ----------------
def moment_orientation(X):
    """Dominant orientation (deg, 0-180, CCW from +x, y up) of the bright structure via weighted 2nd moments.
    Weights = (x - per-image median)_+ ; DC 3x3 excluded."""
    yy, xx = np.mgrid[0:32, 0:32]
    xs = (xx - C0).ravel(); ys = -(yy - C0).ravel()
    mask = ~((np.abs(xx - C0) <= 1) & (np.abs(yy - C0) <= 1)).ravel()
    mask &= ((xx > 0) & (yy > 0)).ravel()      # drop unpaired Nyquist row/col
    Xf = X.reshape(len(X), -1)
    W = np.clip(Xf - np.median(Xf, 1, keepdims=True), 0, None) * mask
    s = W.sum(1)
    mxx = W @ (xs * xs) / s; myy = W @ (ys * ys) / s; mxy = W @ (xs * ys) / s
    theta = 0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy)) % 180
    tr = mxx + myy; det = np.sqrt((mxx - myy) ** 2 + 4 * mxy ** 2)
    anis = det / tr                               # 0 = isotropic, 1 = a line
    return theta, anis


# ---------------- polar sampling ----------------
R_POL = np.arange(2, 15.01, 0.5)
PHI = np.arange(0, 360, 5.0)


def polar_operator():
    rr, pp = np.meshgrid(R_POL, PHI, indexing='ij')   # (nr, nphi)
    r, c = angle_to_rc(pp.ravel(), rr.ravel())
    return bilinear_matrix(r, c)                       # (nr*nphi, 1024)


def polar(X):
    M = polar_operator()
    P = (M @ X.reshape(len(X), -1).T).T
    return P.reshape(len(X), len(R_POL), len(PHI))


def radial_profile(X):
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.hypot(yy - C0, xx - C0)
    rb = np.round(r).astype(int)
    keep = ((yy > 0) & (xx > 0)).ravel()
    rb = rb.ravel()
    maxr = 16
    out = np.zeros((len(X), maxr + 1))
    Xf = X.reshape(len(X), -1)
    for k in range(maxr + 1):
        m = (rb == k) & keep
        out[:, k] = Xf[:, m].mean(1)
    return np.arange(maxr + 1), out


def handedness(P):
    """Spiral handedness heuristic on polar images P (N, nr, nphi).
    In (phi, r) coordinates a spiral arm is a tilted ridge; the sign of the gradient cross-moment
    sum(dP/dphi * dP/dr) tells which way it tilts. Normalised to [-1, 1]. ~0 for rings / radial spokes."""
    # use arc-length-ish scaling so both axes are in pixels
    dphi = np.roll(P, -1, 2) - np.roll(P, 1, 2)
    dphi = dphi / (2 * np.deg2rad(PHI[1] - PHI[0]) * R_POL[None, :, None])
    dr = np.gradient(P, R_POL, axis=1)
    sl = slice(2, -2)
    a = dphi[:, sl]; b = dr[:, sl]
    num = 2 * (a * b).sum((1, 2)); den = (a * a).sum((1, 2)) + (b * b).sum((1, 2))
    return num / den


# ---------------- rotated frame / 1-D-ness ----------------
U_GRID = np.arange(-11, 11.01, 1.0)


def rotated_frame(X, theta):
    """Resample each image on a grid aligned to its own angle theta: axis 1 = along (u), axis 2 = perpendicular (v).
    Returns (N, nv, nu)."""
    vv, uu = np.meshgrid(U_GRID, U_GRID, indexing='ij')
    out = np.zeros((len(X), len(U_GRID), len(U_GRID)))
    for a in np.unique(theta):
        idx = np.where(theta == a)[0]
        r, c = angle_to_rc(a, uu.ravel(), vv.ravel())
        M = bilinear_matrix(r, c)
        out[idx] = (M @ X[idx].reshape(len(idx), -1).T).T.reshape(len(idx), len(U_GRID), len(U_GRID))
    return out


def one_d_ness(Rf):
    """Fraction of pixel variance explained by the perpendicular coordinate alone (row means of the rotated frame).
    1 = the image is a set of stripes parallel to the line; 0 = no such structure."""
    tot = Rf.var((1, 2))
    rowm = Rf.mean(2, keepdims=True)
    res = ((Rf - rowm) ** 2).mean((1, 2))
    return 1 - res / tot
