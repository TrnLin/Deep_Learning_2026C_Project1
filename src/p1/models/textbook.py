"""Two classifiers copied from Chapter 8 of Deep Learning with Python (3rd ed., Chollet & Watson), on the raw spectrum.

Source: chapter08_image-classification in the official companion notebooks
(github.com/fchollet/deep-learning-with-python-notebooks) and deeplearningwithpython.io/chapters/chapter08_image-classification.
Both are plain stacks of Conv2D(3x3, ReLU) and MaxPooling2D(2) ending in GlobalAveragePooling2D and a softmax layer:
no batch normalisation, no dropout, no phase retrieval or reconstruction. The only changes are the ones our data
forces: input (32, 32) with a Reshape to one channel, 9 outputs, and no Rescaling layer (the spectra are already in
[0, 1]; the book's Rescaling(1/255) is for 8-bit pixels).
"""

import keras
from keras import layers

from . import register


@register("textbook_mnist")
def textbook_mnist():
    """The book's first convnet (MNIST, section 8.1): three 3x3 'valid' convs of 64, 128, 256 filters with ReLU,
    a 2x2 max pool after each of the first two, global average pooling, dense softmax.

    On 32x32 inputs the maps go 32 -> 30 -> 15 -> 13 -> 6 -> 4 -> average.
    Parameters: 640 + 73,856 + 295,168 + 2,313 = 371,977, all trainable.
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1), name="to_channels")(inputs)
    x = layers.Conv2D(64, 3, activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Conv2D(128, 3, activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Conv2D(256, 3, activation="relu", name="conv3")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    outputs = layers.Dense(9, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name="textbook_mnist")


DOGS_CATS_FILTERS = (10, 20, 40, 80, 160)


@register("textbook_dogs_cats")
def textbook_dogs_cats(filters=DOGS_CATS_FILTERS):
    """The book's from-scratch dogs-vs-cats convnet (listing 8.7): five 3x3 convs with ReLU, a 2x2 max pool after
    each of the first four, global average pooling, dense output.

    The book uses 32, 64, 128, 256, 512 filters, 'valid' padding and 180x180 inputs. On 32x32 inputs 'valid'
    padding plus four pools would shrink the map to nothing, so the convs use 'same' padding
    (32 -> 16 -> 8 -> 4 -> 2 -> average). The filters keep the book's doubling but start at 10, so the model is
    about the size of the submitted CNN: 100 + 1,820 + 7,240 + 28,880 + 115,360 + 1,449 = 154,849 parameters,
    all trainable (the submitted cnn_base w32 has 157,609 trainable).
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1), name="to_channels")(inputs)
    for i, f in enumerate(filters, 1):
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"conv{i}")(x)
        if i < len(filters):
            x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    outputs = layers.Dense(9, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name="textbook_dogs_cats_" + "_".join(map(str, filters)))
