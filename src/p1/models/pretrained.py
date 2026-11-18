"""ImageNet-pretrained backbones (experiment plan P1-P3), built from built-in Keras layers only.

Every builder returns the backbone frozen, behind the same input adaptation, inside the model so that Cell 2
needs nothing extra:
* Resizing to size x size (bilinear): the backbones halve the resolution five times, so a 32x32 input would end
  at 1x1; 96 leaves 3x3;
* the grey spectrum repeated into 3 identical channels (the backbones expect RGB);
* rescaling from [0, 1] to the range each backbone was trained on (per builder);
then global average pooling, dropout and a 9-class softmax head. Training fits the head only (feature
extraction) unless ExperimentConfig.fine_tune unfreezes the backbone after a given number of epochs: every layer
except BatchNormalization, which keeps its ImageNet statistics and scales (p1.train.unfreeze;
ADR-pretrained-fine-tuning; Chollet & Watson ch. 8).
"""

import keras
from keras import layers

from . import register

# ImageNet channel means in BGR order, as keras.applications.resnet50.preprocess_input subtracts them ("caffe" mode).
_CAFFE_MEAN_BGR = (103.939, 116.779, 123.68)


def _pretrained(backbone_fn, name, size, dropout, weights, scale, **backbone_kwargs):
    """Input adaptation + frozen backbone (GAP) + head. `scale` maps the 3-channel [0, 1] input to the backbone's range."""
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    x = layers.Resizing(size, size, interpolation="bilinear")(x)
    x = layers.Concatenate()([x, x, x])
    for layer in scale:
        x = layer(x)
    backbone = backbone_fn(input_shape=(size, size, 3), include_top=False, weights=weights, pooling="avg", **backbone_kwargs)
    backbone.trainable = False
    x = backbone(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(9, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=f"{name}_{size}")


@register("mobilenetv3s")
def mobilenetv3s(size=96, dropout=0.3, weights="imagenet"):
    """MobileNetV3-Small (experiment plan P1; Howard et al. 2019): the efficiency-oriented backbone.

    Rescaling [0, 1] -> [-1, 1], the range MobileNetV3's own preprocessing produces from [0, 255]
    (include_preprocessing=False, so the stored model carries one rescaling only).

    Parameters: backbone 939,120, head 576 * 9 + 9 = 5,193; 944,313 in all (5,193 trainable frozen, 920,089 while
    fine-tuning). MACs: 10.5 M per image at 96x96 (C1: 7.2 M).
    """
    return _pretrained(keras.applications.MobileNetV3Small, "mobilenetv3s", size, dropout, weights,
                       [layers.Rescaling(2.0, offset=-1.0)], include_preprocessing=False)


@register("efficientnetb0")
def efficientnetb0(size=96, dropout=0.3, weights="imagenet"):
    """EfficientNet-B0 (experiment plan P2; Tan & Le 2019): the accuracy-oriented backbone.

    The Keras model carries its own preprocessing (Rescaling 1/255, then Normalization with the ImageNet
    statistics) and expects [0, 255], so the adaptation only multiplies by 255.

    Parameters: backbone 4,049,571, head 1,280 * 9 + 9 = 11,529. MACs: 71 M per image at 96x96 (C1: 7.2 M).
    """
    return _pretrained(keras.applications.EfficientNetB0, "efficientnetb0", size, dropout, weights,
                       [layers.Rescaling(255.0)])


@register("resnet50")
def resnet50(size=96, dropout=0.3, weights="imagenet"):
    """ResNet50 (experiment plan P3; He et al. 2016): the "big model" reference.

    Its weights expect "caffe" preprocessing: [0, 255], channels in BGR order, ImageNet channel means subtracted.
    The three channels are the same grey image, so the BGR order only decides which mean each channel loses;
    Rescaling(255) then a fixed Normalization (means, unit variance) does exactly what preprocess_input does.

    Parameters: backbone 23,587,712, head 2,048 * 9 + 9 = 18,441. MACs: 708 M per image at 96x96 (C1: 7.2 M).
    """
    return _pretrained(keras.applications.ResNet50, "resnet50", size, dropout, weights,
                       [layers.Rescaling(255.0), layers.Normalization(mean=_CAFFE_MEAN_BGR, variance=(1.0, 1.0, 1.0))])
