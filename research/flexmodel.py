"""A CNN with explicit filter counts per convolution: stages "32,32|64|128" = two convs of 32, pool, one of 64,
pool, one of 128, pool. Same blocks as cnn_base (Conv 3x3 no bias -> BatchNorm -> ReLU), built-in layers only."""
import keras
from keras import layers
from p1.models import register
from p1.models.cnn import _conv_block, _head


@register("flex")
def flex(stages="32,32|64|128", head="flatten", dropout=0.3, **_):
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1))(inputs)
    for stage in stages.split("|"):
        for filters in stage.split(","):
            x = _conv_block(x, int(filters))
        x = layers.MaxPooling2D(2)(x)
    return _head(inputs, x, head, dropout, "flex_" + stages.replace(",", "-").replace("|", "_") + "_" + head)
