"""Xception-style network (residual + depthwise-separable) built from built-in Keras layers only."""

import keras
from keras import layers

from . import register
from .cnn import _conv_block, _head


@register("mini_xception")
def mini_xception(width=32, n_blocks=3, head="gap", dropout=0.3):
    """The mini-Xception of Chollet & Watson ch. 9, scaled down to 32x32 one-channel spectra (plan C7).

    The book's model, for 180x180 colour photos: augmentation, rescaling, a 5x5 'valid' Conv2D with 32 filters,
    then five blocks of 32 ... 512 filters, GAP, dropout 0.5. Each block is

        BN -> ReLU -> SeparableConv 3x3 -> BN -> ReLU -> SeparableConv 3x3 -> MaxPooling2D(3, strides=2, 'same')
        + shortcut: Conv2D 1x1, strides 2 (projects the block input to the new width and resolution)

    i.e. pre-activation residual blocks (He et al. 2016b) with separable convolutions, as in Xception.

    Kept from the book: the block exactly (pre-activation order, two separable convolutions, overlapping 3x3
    max pooling, strided 1x1 projection on every shortcut), widths doubling per block, the GAP head.
    Changed for this data:
    * no augmentation or rescaling layers: the protocol uses no augmentation and the inputs are already in [0, 1];
    * stem: a regular 3x3 'same' Conv2D (no bias; the first block's BN follows it), as the entry of every
      other own CNN here. A separable stem on one channel would be one 3x3 filter; a 5x5 'valid' stem
      would drop the outer two pixels (the highest frequencies) and move DC off the centre of the map;
    * 3 blocks of width, 2*width, 4*width filters instead of 5 (32 -> 16 -> 8 -> 4 px); the first two
      separable convolutions run at full 32x32 resolution, so the rings near DC are resolved before pooling;
    * dropout 0.3, the value of every other model, instead of 0.5.

    Trainable parameters at width 32: 49,353 (stem 288, separable 35,936, 1x1 shortcuts 11,264, BatchNorm
    gamma/beta 704, dense 1,161) plus 704 non-trainable BatchNorm statistics, 6.98 M MACs per image (C1: 44,249
    and 7.23 M). The per-block widths 32 / 64 / 128 are those of cnn_sep at width 32 (36,457). At width 16:
    13,673 and 2.05 M MACs.
    """
    if head not in ("flatten", "gap"):
        raise ValueError(f"head must be 'flatten' or 'gap', got {head!r}")
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    x = layers.Conv2D(width, 3, padding="same", use_bias=False)(x)  # stem
    for block in range(n_blocks):
        x = _xception_block(x, width * 2**block)
    return _head(inputs, x, head, dropout, f"mini_xception_w{width}_b{n_blocks}_{head}")


def _xception_block(x, filters):
    """BN -> ReLU -> [SepConv-BN-ReLU] -> SepConv -> MaxPool(3, 2), plus a strided 1x1 projection of the input."""
    residual = x
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = _conv_block(x, filters, conv=layers.SeparableConv2D)
    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
    residual = layers.Conv2D(filters, 1, strides=2, padding="same", use_bias=False)(residual)
    return layers.Add()([x, residual])
