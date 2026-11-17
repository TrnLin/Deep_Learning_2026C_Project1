"""Plain convolutional networks built from built-in Keras layers only."""

import keras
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


def _finish(inputs, x, width, convs_per_stage, head, dropout, name, separable=False):
    """Conv stages (Conv2D 3x3 no bias -> BatchNorm -> ReLU, then MaxPooling2D(2) per stage) and the head.

    separable=True makes every convolution after the first a SeparableConv2D (see cnn_sep).
    """
    if head not in ("flatten", "gap"):
        raise ValueError(f"head must be 'flatten' or 'gap', got {head!r}")
    first = True
    for stage, n_convs in enumerate(convs_per_stage):
        for _ in range(n_convs):
            conv = layers.SeparableConv2D if separable and not first else layers.Conv2D
            x = conv(width * 2**stage, 3, padding="same", use_bias=False)(x)
            first = False
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)

    x = layers.Flatten()(x) if head == "flatten" else layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)
