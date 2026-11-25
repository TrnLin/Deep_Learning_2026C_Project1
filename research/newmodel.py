"""Fixed-budget ablation (2026-11-25, second round): the current CNN with one change at a time.

"flex2" with no option is exactly cnn_base (Conv 3x3 no bias -> BatchNorm -> ReLU blocks, MaxPooling2D(2) per
stage, Flatten head). Options:

  coord=True   CoordConv (Liu et al., 2018): three constant input channels, row, column and radius about the
               DC bin, so the first convolution knows which spatial frequency it is looking at.
  acorr=M      a second input channel: the autocorrelation of the hidden digit, IFFT(|F|^2), computed inside
               the model from the spectrum. |F| is taken as expm1(M * x): the log range M of each image was
               removed by the min-max step, so one fixed M is used (the median found by phase retrieval).
  act          "relu" | "silu" | "gelu".
  se=r         squeeze-and-excitation (Hu et al., 2018) after the last convolution of each stage, reduction r.
"""
import keras
import numpy as np
import tensorflow as tf
from keras import layers
from p1.models import register
from p1.models.cnn import _conv_block, _head


@keras.saving.register_keras_serializable(package="research")
class CoordChannels(layers.Layer):
    """Appends row, column (both from -1, 0 at the DC bin) and radius (0 at the DC bin) as constant channels."""

    def build(self, shape):
        r, c = np.indices((shape[1], shape[2])).astype(np.float32)
        r, c = (r - shape[1] // 2) / (shape[1] // 2), (c - shape[2] // 2) / (shape[2] // 2)
        self.grid = tf.constant(np.stack([r, c, np.hypot(r, c) / np.sqrt(2)], -1)[None].astype(np.float32))

    def call(self, x):
        return tf.concat([x, tf.tile(self.grid, [tf.shape(x)[0], 1, 1, 1])], -1)

    def compute_output_shape(self, shape):
        return (*shape[:3], shape[3] + 3)


@keras.saving.register_keras_serializable(package="research")
class Autocorrelation(layers.Layer):
    """(B, 32, 32, 1) spectrum -> (B, 32, 32, 2): the spectrum and the autocorrelation of its source image."""

    def __init__(self, log_range=4.6, **kwargs):
        super().__init__(**kwargs)
        self.log_range = log_range

    def call(self, x):
        power = tf.math.expm1(self.log_range * x[..., 0]) ** 2
        ac = tf.math.real(tf.signal.ifft2d(tf.cast(tf.signal.ifftshift(power, axes=(1, 2)), tf.complex64)))
        ac = tf.signal.fftshift(ac, axes=(1, 2))  # zero lag at (16, 16), like the DC bin
        ac = ac / tf.maximum(tf.reduce_max(ac, axis=(1, 2), keepdims=True), 1e-12)
        return tf.stack([x[..., 0], ac], -1)

    def compute_output_shape(self, shape):
        return (*shape[:3], 2)

    def get_config(self):
        return {**super().get_config(), "log_range": self.log_range}


def _block(x, filters, act):
    if act == "relu":
        return _conv_block(x, filters)
    x = _conv_block(x, filters, relu=False)
    return layers.Activation(act)(x)


def _se(x, reduction):
    c = x.shape[-1]
    w = layers.GlobalAveragePooling2D(keepdims=True)(x)
    w = layers.Dense(max(c // reduction, 4), activation="relu")(w)
    w = layers.Dense(c, activation="sigmoid")(w)
    return layers.Multiply()([x, w])


@register("flex2")
def flex2(stages="32,32|64,64|128", head="flatten", dropout=0.3, coord=False, acorr=0.0, act="relu", se=0, **_):
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    if acorr:
        x = Autocorrelation(acorr)(x)
    if coord:
        x = CoordChannels()(x)
    for stage in stages.split("|"):
        for filters in stage.split(","):
            x = _block(x, int(filters), act)
        if se:
            x = _se(x, se)
        x = layers.MaxPooling2D(2)(x)
    return _head(inputs, x, head, dropout, "flex2")
