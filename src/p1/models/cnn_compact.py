"""Compact cnn_base: the incumbent's first two stages unchanged, a residual bottleneck in place of its last conv."""

import keras
from keras import layers

from . import register
from .cnn import _conv_block


@register("cnn_bottleneck")
def cnn_bottleneck(width=32, reduce=32, dropout=0.3):
    """cnn_base(width=32) with its most expensive convolution replaced by a residual bottleneck (<= 100k params).

    Stages 1 and 2 are exactly the incumbent's: Conv 3x3 width -> width at 32x32 (the fine rings near DC stay
    resolved at full width), pool, Conv 3x3 2*width -> 2*width at 16x16 (the mid-level features), pool to 8x8.

    Stage 3 is where the parameters go. The incumbent spends 73,728 weights on one 3x3 conv 64 -> 128 at 8x8 and
    18,441 on a dense layer over its 4x4x128 grid: 58% of the model. Here it becomes a ResNet bottleneck
    (He et al. 2016): 1x1 conv 64 -> `reduce` (+BN, ReLU), 3x3 conv `reduce` -> 64 (+BN), added to the stage-2
    features through a parameter-free identity shortcut, then ReLU. The 3x3 keeps the incumbent's 24 px
    receptive field; the shortcut passes the mid-level features through untouched, so the bottleneck only has to
    learn a refinement and cannot lose what stage 2 found. Then MaxPooling2D(2) to the same 4x4 position grid,
    Flatten (position = spatial frequency and orientation, so it is kept), dropout and the softmax layer.

    Parameters at the defaults: 95,081 trainable and 576 non-trainable (BatchNorm statistics), 95,657 in total,
    against 157,609 / 158,249 for cnn_base(width=32).
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    for stage in range(2):  # identical to cnn_base's stages 1 and 2
        for _ in range(2):
            x = _conv_block(x, width * 2**stage)
        x = layers.MaxPooling2D(2)(x)
    channels = 2 * width
    branch = layers.Conv2D(reduce, 1, use_bias=False, name="bottleneck_reduce")(x)
    branch = layers.ReLU()(layers.BatchNormalization()(branch))
    branch = layers.Conv2D(channels, 3, padding="same", use_bias=False, name="bottleneck_conv")(branch)
    branch = layers.BatchNormalization()(branch)
    x = layers.ReLU()(layers.Add(name="bottleneck_add")([x, branch]))
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(dropout)(layers.Flatten()(x))
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"cnn_bottleneck_w{width}_r{reduce}")
