"""Fully connected reference (experiment plan M1): does convolution help at all?"""

import keras
from keras import layers

from . import register


@register("mlp")
def mlp(units=64, dropout=0.3):
    """Flatten (1,024 pixels) -> Dense(units) -> BatchNorm -> ReLU -> Dropout -> Dense(9, softmax).

    It sees every pixel at a fixed position, like the Flatten head of cnn_base, but has no shared local
    filters. With units=64: 65,536 weights in, 128 BatchNorm gamma/beta, 585 out = 66,249 trainable.
    The first layer has no bias, since BatchNorm's beta replaces it.
    """
    inputs = keras.Input((32, 32))
    x = layers.Flatten()(inputs)
    x = layers.Dense(units, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"mlp_{units}")
