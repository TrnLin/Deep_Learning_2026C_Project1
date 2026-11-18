"""ImageNet-pretrained backbones (experiment plan P1-P3), built from built-in Keras layers only."""

import keras
from keras import layers

from . import register


@register("mobilenetv3s")
def mobilenetv3s(size=96, dropout=0.3, weights="imagenet"):
    """MobileNetV3-Small pretrained on ImageNet, with a new 9-class head (experiment plan P1; Howard et al. 2019).

    Input adaptation, inside the model so that Cell 2 needs nothing extra:
    * Resizing to size x size (bilinear): ImageNet features are tuned to objects tens of pixels wide; at 32x32
      the backbone's five stride-2 steps would leave a 1x1 map. 96 leaves 3x3.
    * the grey spectrum repeated into 3 identical channels (the backbone expects RGB);
    * Rescaling [0, 1] -> [-1, 1], the range MobileNetV3's own preprocessing produces from [0, 255]
      (include_preprocessing=False, so the stored model carries one rescaling only).

    The backbone is returned frozen: training only fits the head (feature extraction), 5,193 trainable
    parameters. ExperimentConfig.fine_tune unfreezes it after a given number of epochs (p1.train.unfreeze):
    every layer except BatchNormalization, which keeps its ImageNet statistics and scales (the Keras
    transfer-learning recipe; Chollet & Watson ch. 8).

    Parameters: backbone 939,120, head 576 * 9 + 9 = 5,193; 944,313 in all. MACs: 10.5 M per image at 96x96
    (C1: 7.2 M).
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    x = layers.Resizing(size, size, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, x, x])
    x = layers.Rescaling(2.0, offset=-1.0)(x)
    backbone = keras.applications.MobileNetV3Small(input_shape=(size, size, 3), include_top=False, weights=weights,
                                                   include_preprocessing=False, pooling="avg")
    backbone.trainable = False
    x = backbone(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"mobilenetv3s_{size}")
