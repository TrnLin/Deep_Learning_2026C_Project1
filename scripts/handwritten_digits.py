"""Turn a picture of hand-written digits into source images drawn the way the dataset's hidden digits are drawn.

Used by scripts/evaluate_handwritten.py. A test-only check: nothing here touches training, validation or the model.

The dataset's sources (p1.phase) look like MNIST-style digits: light ink on black, the longer side about 20 px,
strokes 2-3 px wide, anti-aliased, peak value about 1.0, centred on its centre of mass. A picture drawn with a thin
pen at screen resolution is turned into the same thing:
1. ink = pixels brighter than INK_LEVEL (a dark fill, like the shaded 8, is ignored);
2. digits = groups of ink columns separated by at least MIN_GAP blank columns, read left to right;
3. each digit's strokes are widened to `stroke` px at the 20 px scale (distance to the pen line <= stroke / 2);
4. it is shrunk with box averaging so that its longer side is BOX px, placed in 32 x 32 and centred.
"""
import numpy as np

SIZE, BOX = 32, 20
INK_LEVEL, MIN_GAP = 100, 15


def load_picture(path):
    from PIL import Image

    grey = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if np.median(grey) > 128:  # dark ink on light paper: flip so that ink is bright
        grey = 255 - grey
    return grey > INK_LEVEL


def split_digits(ink, min_gap=MIN_GAP):
    """Crops (boolean arrays) of the digits, left to right."""
    cols = np.flatnonzero(ink.any(axis=0))
    groups, start = [], cols[0]
    for a, b in zip(cols[:-1], cols[1:]):
        if b - a > min_gap:
            groups.append((start, a + 1))
            start = b
    groups.append((start, cols[-1] + 1))
    crops = []
    for c0, c1 in groups:
        part = ink[:, c0:c1]
        rows = np.flatnonzero(part.any(axis=1))
        crops.append(part[rows[0]:rows[-1] + 1])
    return crops


def centre_of_mass(img):
    """Shift (whole pixels) so that the centre of mass sits at pixel (16, 16), as p1.phase.centre does."""
    total = img.sum()
    r = (img.sum(axis=1) * np.arange(SIZE)).sum() / total
    c = (img.sum(axis=0) * np.arange(SIZE)).sum() / total
    return np.roll(img, (SIZE // 2 - int(round(r)), SIZE // 2 - int(round(c))), axis=(0, 1))


def render(crop, stroke=2.5, box=BOX):
    """One digit crop (boolean, any size) -> 32 x 32 float32 source, longer side `box` px, peak about 1."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    scale = box / max(crop.shape)  # output px per picture px
    radius = stroke / 2 / scale  # half the target stroke, in picture px
    pad = int(np.ceil(radius)) + 2
    padded = np.pad(crop, pad)
    thick = (distance_transform_edt(~padded) <= radius).astype(np.float32)
    # Supersample: draw at 8x the target size with a box filter, then average down (anti-aliasing).
    h, w = (np.array(thick.shape) * scale).round().astype(int).clip(1)
    small = np.asarray(Image.fromarray(thick).resize((w, h), Image.BOX), dtype=np.float32)
    out = np.zeros((SIZE, SIZE), np.float32)
    r0, c0 = (SIZE - h) // 2, (SIZE - w) // 2
    out[max(r0, 0):r0 + h, max(c0, 0):c0 + w] = small[max(-r0, 0):SIZE - r0, max(-c0, 0):SIZE - c0]
    return centre_of_mass(np.clip(out, 0, 1))
