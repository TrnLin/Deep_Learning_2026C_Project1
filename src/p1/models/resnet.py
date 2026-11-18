"""Residual networks built from built-in Keras layers only."""

import keras
from keras import layers

from . import register
from .cnn import _conv_block, _head


@register("resnet_small")
def resnet_small(width=16, blocks_per_stage=(2, 2, 2), head="gap", dropout=0.3):
    """Small ResNet for 32x32 inputs (experiment plan C6; He et al. 2016, CIFAR variant; Chollet & Watson ch. 9).

    * Stem: one Conv 3x3 -> BatchNorm -> ReLU with `width` filters at 32x32. No pooling before the first
      stage, so the fine rings near DC are resolved at full resolution (as in cnn_base).
    * Three stages of width, 2*width, 4*width filters with `blocks_per_stage` residual blocks each.
      Stages 2 and 3 start with a stride-2 block, so the maps go 32 -> 16 -> 8.
    * Residual block (ResNet v1 "basic" block): Conv 3x3 -> BN -> ReLU -> Conv 3x3 -> BN, plus the shortcut,
      then ReLU. The shortcut is the identity, or a strided 1x1 Conv -> BN projection where the block
      changes the shape. The identity path lets the gradient reach early layers directly, which is what
      makes depth trainable.
    * Head: global average pooling (tier 1 found no loss against Flatten), dropout, softmax.

    Trainable parameters at width 16: 174,905 with blocks (2, 2, 2) ("ResNet-14": 13 3x3 convolutions plus the
    dense layer, and two 1x1 projections), 26.4 M MACs per image; 272,121 with (3, 3, 3) ("ResNet-20"),
    40.5 M MACs. Width 32 of cnn_base, for comparison: 157,609 and 28.6 M.
    """
    if head not in ("flatten", "gap"):
        raise ValueError(f"head must be 'flatten' or 'gap', got {head!r}")
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    x = _conv_block(x, width)  # stem
    for stage, n_blocks in enumerate(blocks_per_stage):
        for block in range(n_blocks):
            x = _residual_block(x, width * 2**stage, strides=2 if stage > 0 and block == 0 else 1)
    depth = 2 + 2 * sum(blocks_per_stage)
    return _head(inputs, x, head, dropout, f"resnet{depth}_w{width}_{head}")


def _residual_block(x, filters, strides=1):
    """Basic residual block: two 3x3 conv-BN layers plus the (projected if needed) input, then ReLU."""
    shortcut = x
    y = _conv_block(x, filters, strides=strides)
    y = _conv_block(y, filters, relu=False)
    if strides != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=strides, use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.ReLU()(layers.Add()([y, shortcut]))
