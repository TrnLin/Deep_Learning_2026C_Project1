"""Plain convolutional networks built from built-in Keras layers only."""

import keras
import numpy as np
from keras import layers

from . import register


@register("cnn_base")
def cnn_base(width=16, convs_per_stage=(2, 2, 1), head="flatten", dropout=0.3):
    """Reference CNN (experiment plan C1): three conv stages of width, 2*width, 4*width filters.

    Each block is Conv2D 3x3 (no bias) -> BatchNormalization -> ReLU; each stage ends with MaxPooling2D(2),
    so the maps go 32 -> 16 -> 8 -> 4.

    Design rationale:
    * No pooling before the first two convolutions: the fine rings near DC (pixel (16, 16)) are only a few
      pixels apart (EDA §3.4, §5.1), and pooling first would blur them together.
    * With the defaults each unit after the last pooling sees 28x28 of the 32x32 pixels (24x24 at the last
      convolution), so every cell of the 4x4 grid spans most of the spectrum including DC, and the dense
      layer combines all cells, so the classifier sees the whole image.
    * The "flatten" head keeps the 4x4 position grid: here pixel position means spatial frequency and
      orientation, so where a feature sits is information. The "gap" head (C3) averages position away.
    * Parameters at the defaults: 44,249 trainable (convolutions 34,704, BatchNorm gamma/beta 320,
      dense 9,225) plus 320 non-trainable BatchNorm statistics; with the "gap" head 35,609 trainable.
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    return _finish(inputs, x, width, convs_per_stage, head, dropout, f"cnn_base_w{width}_{head}")


def ring_weights():
    """Average each one-pixel annulus about the DC bin, including the outer corners."""
    row, col = np.indices((32, 32))
    radius = np.hypot(row - 16, col - 16).astype(int).ravel()
    mask = np.eye(radius.max() + 1, dtype=np.float32)[radius]
    return mask / mask.sum(axis=0)


@register("cnn_rings")
def cnn_rings(width=32):
    """Width-matched base CNN with a radial intensity profile appended before classification."""
    base = cnn_base(width=width)
    weights = ring_weights()
    profile = layers.Dense(weights.shape[1], use_bias=False, trainable=False,
                           kernel_initializer=keras.initializers.Constant(weights),
                           name="ring_means")(layers.Flatten()(base.input))
    profile = layers.BatchNormalization(name="ring_normalization")(profile)
    features = layers.Concatenate()([base.layers[-2].output, profile])
    return keras.Model(base.input, layers.Dense(9, activation="softmax")(features),
                       name=f"cnn_rings_w{width}")


@register("cnn_half")
def cnn_half(width=16, convs_per_stage=(2, 2, 1), head="flatten", dropout=0.3):
    """cnn_base on the top half of the spectrum only (experiment plan C4).

    The images are point-symmetric about DC at (16, 16): pixel (r, c) equals pixel (-r mod 32, -c mod 32)
    (EDA §2.2). Rows 0-16 therefore already hold every independent value, so Cropping2D keeps those 17 rows
    and drops rows 17-31. The convolutions then see 17x32 maps (17 -> 8 -> 4 -> 2 after pooling), which
    roughly halves the multiply-accumulates; with the Flatten head the dense layer also halves (2x4 cells).
    Row 16 (through DC) sits at the cropped edge, where "same" padding pads with zeros instead of its true
    neighbours (row 15 mirrored); the model sees row 15 itself, so no information is lost.
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    x = layers.Cropping2D(((0, 15), (0, 0)))(x)  # keep rows 0-16
    return _finish(inputs, x, width, convs_per_stage, head, dropout, f"cnn_half_w{width}_{head}")


@register("cnn_sep")
def cnn_sep(width=16, convs_per_stage=(2, 2, 1), head="flatten", dropout=0.3):
    """cnn_base with depthwise-separable convolutions (experiment plan C5; Chollet & Watson ch. 9).

    Same stages, pooling, BatchNorm, head and dropout as cnn_base; only the convolution type changes.
    A SeparableConv2D first filters each input channel with its own 3x3 kernel (depthwise), then mixes the
    channels with a 1x1 convolution (pointwise): 9*c_in + c_in*c_out weights instead of 9*c_in*c_out, about
    8x fewer once c_out is 16 or more. It assumes that spatial patterns and cross-channel mixing can be
    learned separately.

    The first convolution stays a regular Conv2D. Its input has a single channel, so a separable layer
    there would have one 3x3 depthwise kernel, and its outputs would all be scaled copies of that one
    filtered map. Xception keeps regular convolutions at its entry for the same reason.

    Parameters at the defaults: 14,393 trainable (convolutions 4,848, BatchNorm gamma/beta 320, dense 9,225)
    plus 320 non-trainable BatchNorm statistics, against 44,249 for cnn_base; with the "gap" head 5,753.
    The Flatten head is then 64% of the model, so the head choice matters more here than in cnn_base.
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    return _finish(inputs, x, width, convs_per_stage, head, dropout, f"cnn_sep_w{width}_{head}", separable=True)


@register("cnn_dilated")
def cnn_dilated(width=16, head="flatten", dropout=0.3, dilations=((1, 1), (1, 2), (4,))):
    """C1 with dilated convolutions instead of the late pooling (experiment plan C8).

    Stage 1 is C1's (two 3x3 convolutions at 32x32, then MaxPooling2D(2) -> 16x16). Stages 2 and 3 keep the
    16x16 resolution: instead of pooling, their convolutions spread their 3x3 taps `rate` pixels apart
    (dilation). The receptive field still grows, but no position is merged away, and here position means
    spatial frequency and orientation (EDA §2.6).

    * Rates 1, 2 (stage 2) and 4 (stage 3): offsets of 0/±1, 0/±2 and 0/±4 add up to every offset from -7 to
      +7, so each output sees a gap-free block. All-even rates (2, 2, 4) would leave each output seeing only
      the pooled pixels of its own parity ("gridding").
    * Receptive field of the last convolution: 34 px of the 32x32 input, against 24 px in C1, so every
      position sees essentially the whole spectrum, DC included.
    * Same filters as C1 (width, 2*width, 4*width; Conv2D 3x3 no bias -> BatchNorm -> ReLU), so the
      convolution weights are identical in number: 34,704 at width 16. The "gap" head averages the 16x16
      grid: 35,609 trainable parameters, as cnn_base with head="gap". The "flatten" head first max-pools the
      16x16 maps to 4x4 (each cell summarising the same 8x8 input region as a C1 cell) and keeps the grid:
      44,249, as C1.
    * Cost: stage 3 runs at 16x16 instead of 8x8, so the MACs rise from 7.23 M to 10.8 M per image.
    """
    if head not in ("flatten", "gap"):
        raise ValueError(f"head must be 'flatten' or 'gap', got {head!r}")
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    for stage, rates in enumerate(dilations):
        for rate in rates:
            x = _conv_block(x, width * 2**stage, dilation_rate=rate)
        if stage == 0:
            x = layers.MaxPooling2D(2)(x)  # the only pooling inside the network: 32 -> 16
    if head == "flatten":
        x = layers.MaxPooling2D(4)(x)  # 16 -> 4, the same 4x4 grid as C1's head
    return _head(inputs, x, head, dropout, f"cnn_dilated_w{width}_{head}")


def _conv_block(x, filters, conv=layers.Conv2D, dilation_rate=1, strides=1, relu=True):
    """Conv 3x3 'same', no bias -> BatchNormalization -> ReLU (the ReLU left out with relu=False)."""
    kwargs = {"dilation_rate": dilation_rate} if dilation_rate != 1 else {}
    if strides != 1:
        kwargs["strides"] = strides
    x = conv(filters, 3, padding="same", use_bias=False, **kwargs)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x) if relu else x


def _head(inputs, x, head, dropout, name):
    """Flatten (keeps the position grid) or global average pooling, then dropout and the softmax layer."""
    x = layers.Flatten()(x) if head == "flatten" else layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def _finish(inputs, x, width, convs_per_stage, head, dropout, name, separable=False):
    """Conv stages (Conv2D 3x3 no bias -> BatchNorm -> ReLU, then MaxPooling2D(2) per stage) and the head.

    separable=True makes every convolution after the first a SeparableConv2D (see cnn_sep).
    """
    if head not in ("flatten", "gap"):
        raise ValueError(f"head must be 'flatten' or 'gap', got {head!r}")
    x = _stages(x, width, convs_per_stage, separable)
    return _head(inputs, x, head, dropout, name)


def _stages(x, width, convs_per_stage, separable=False):
    first = True
    for stage, n_convs in enumerate(convs_per_stage):
        for _ in range(n_convs):
            x = _conv_block(x, width * 2**stage, conv=layers.SeparableConv2D if separable and not first else layers.Conv2D)
            first = False
        x = layers.MaxPooling2D(2)(x)
    return x


@register("cnn_center")
def cnn_center(width=32, dropout=0.3):
    """Fuse the baseline grid with a 4x4 feature grid learned from pixels [8:24, 8:24]."""
    inputs = keras.Input((32, 32))
    image = layers.Reshape((32, 32, 1))(inputs)
    full = _stages(image, width, (2, 2, 1))
    patch = layers.Cropping2D(8)(image)
    patch = _stages(patch, 8, (1, 1))
    features = layers.Concatenate()([layers.Flatten()(full), layers.Flatten()(patch)])
    features = layers.Dropout(dropout)(features)
    outputs = layers.Dense(9, activation="softmax")(features)
    return keras.Model(inputs, outputs, name=f"cnn_center_w{width}")


# Median log range M = log1p(sum of source) of the training spectra, from phase retrieval (p1.phase; 1st-99th
# percentile 3.7-5.25). One fixed value for every image, so the model stays a plain function of the input.
AUTOCORR_LOG_RANGE = 4.6


def centred_dft_matrices(size=32):
    """cos and sin of 2*pi*(k - c)(n - c)/size with c = size // 2: the DFT between centred (fftshift) grids."""
    k = np.arange(size) - size // 2
    angle = 2 * np.pi * np.outer(k, k) / size
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def autocorrelation_view(inputs, log_range=AUTOCORR_LOG_RANGE, name="autocorr"):
    """(N, 32, 32) spectra -> (N, 32, 32) approximate circular autocorrelation of the source, centred.

    The dataset stores x = minmax(log1p|F|) of a source s (p1.phase), so |F| is about expm1(M x), with the
    log range M fixed to the training median. The autocorrelation of s is the inverse DFT of |F|^2
    (Wiener-Khinchin); |F|^2 is point-symmetric, so it is real: A = C P C - S P S, with C and S the centred
    cosine and sine matrices. Each product with a 32x32 matrix is a frozen bias-free Dense layer on the last
    axis, with Permute transposing in between: Dense_C(Permute(Dense_C(P))) = C P^T C = (C P C)^T, so a final
    Permute turns the difference into A. Unlike the spectrum, A lives in the source's own space: a peak at
    lag d means stroke pixels d apart, so local convolutions see stroke geometry. Built-in layers only.
    The result is standardised per image (zero mean, unit variance over the 32x32 grid).
    """
    cos, sin = centred_dft_matrices()
    power = layers.Rescaling(log_range, name=f"{name}_log_range")(inputs)
    power = layers.Activation("exponential", name=f"{name}_exp")(power)
    power = layers.Rescaling(1.0, offset=-1.0, name=f"{name}_expm1")(power)  # |F|
    power = layers.Multiply(name=f"{name}_power")([power, power])  # |F|^2

    def frozen(matrix, label):
        return layers.Dense(32, use_bias=False, trainable=False, name=f"{name}_{label}",
                            kernel_initializer=keras.initializers.Constant(matrix))

    halves = []
    for matrix, label in ((cos, "cos"), (sin, "sin")):
        half = frozen(matrix, f"{label}_1")(power)
        half = layers.Permute((2, 1), name=f"{name}_{label}_transpose")(half)
        halves.append(frozen(matrix, f"{label}_2")(half))
    lags = layers.Subtract(name=f"{name}_real")(halves)
    lags = layers.Permute((2, 1), name=f"{name}_lags")(lags)
    return layers.LayerNormalization(axis=(1, 2), center=False, scale=False, epsilon=1e-6,
                                     name=f"{name}_standardise")(lags)


@register("cnn_dual_ac")
def cnn_dual_ac(width=32, ac_width=16, dropout=0.3, log_range=AUTOCORR_LOG_RANGE):
    """Two views of the same spectrum, each through its own cnn_base stages, fused before the classifier.

    View 1 is cnn_base(width) on the spectrum itself (the incumbent). View 2 runs the same conv stages
    (ac_width, 2*ac_width, 4*ac_width filters) on the approximate autocorrelation of the source digit
    (autocorrelation_view), which a fixed linear map computes from the spectrum. Both keep the 4x4 position
    grid (Flatten, no global pooling): in the spectrum a position is a frequency and orientation, in the
    autocorrelation it is a displacement between stroke pixels, so where a feature sits carries information
    in both. The two flattened grids are concatenated, then dropout and one softmax layer.

    Parameters at the defaults: 201,849 trainable (cnn_base w32 has 157,609) and 5,056 non-trainable: the four
    frozen 32x32 DFT matrices (4,096) and the BatchNorm statistics (960).
    """
    inputs = keras.Input((32, 32))
    spectrum = layers.Reshape((32, 32, 1))(inputs)
    lags = layers.Reshape((32, 32, 1))(autocorrelation_view(inputs, log_range))
    features = [layers.Flatten()(_stages(spectrum, width, (2, 2, 1))),
                layers.Flatten()(_stages(lags, ac_width, (2, 2, 1)))]
    x = layers.Dropout(dropout)(layers.Concatenate()(features))
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"cnn_dual_ac_w{width}_a{ac_width}")
