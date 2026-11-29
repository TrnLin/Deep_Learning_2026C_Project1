"""cnn_base with asymmetric convolution blocks (structural reparameterisation) in its last two convolutions."""

import keras
import numpy as np
from keras import layers

from . import register

# Last two of cnn_base's five convolution blocks: block 4 (2*width -> 2*width at 16x16) and block 5
# (2*width -> 4*width at 8x8). Blocks are numbered 1-5 in order; stages are (2, 2, 1) blocks.
ACB_BLOCKS = (4, 5)


@register("cnn_acb")
def cnn_acb(width=32, acb_blocks=ACB_BLOCKS, dropout=0.3):
    """cnn_base(width) whose blocks in `acb_blocks` train three parallel branches (Ding et al. 2019, ACNet).

    An asymmetric block replaces Conv 3x3 -> BN -> ReLU with three branches on the same input: Conv 3x3 -> BN,
    Conv 1x3 -> BN and Conv 3x1 -> BN (all "same" padding, no bias), summed, then one ReLU. Training sees extra
    parameters and a different optimisation path; the function the block computes at inference is still one
    3x3 convolution with a bias: each BN folds into its branch (scale s = gamma / sqrt(var + eps), bias
    beta - s * mean), the 1x3 kernel is the middle row and the 3x1 kernel the middle column of a 3x3 kernel
    (with "same" padding and stride 1 the taps line up exactly), and the three kernels and biases add.
    fold_cnn_acb() builds that inference model, with the same graph as the BN-folded cnn_base.

    Everything else is cnn_base(width): stages of (2, 2, 1) blocks with width, 2*width, 4*width filters, each
    stage ending in MaxPooling2D(2), Flatten, dropout and the softmax layer.

    Parameters at width 32 with blocks 4 and 5: 232,105 trainable and 1,408 non-trainable (233,513 total) while
    training, against 157,609 / 640 for cnn_base(32); after folding 157,289, as the folded cnn_base(32).
    """
    inputs = keras.Input((32, 32))
    x = layers.Reshape((32, 32, 1), name="to_channels")(inputs)
    block = 0
    for stage, n_convs in enumerate((2, 2, 1)):
        filters = width * 2**stage
        for _ in range(n_convs):
            block += 1
            name = f"block{block}"
            branches = [("conv", 3)] + ([("hor", (1, 3)), ("ver", (3, 1))] if block in acb_blocks else [])
            outs = []
            for label, kernel in branches:
                y = layers.Conv2D(filters, kernel, padding="same", use_bias=False, name=f"{name}_{label}")(x)
                outs.append(layers.BatchNormalization(name=f"{name}_{label}_bn")(y))
            x = outs[0] if len(outs) == 1 else layers.Add(name=f"{name}_sum")(outs)
            x = layers.ReLU(name=f"{name}_relu")(x)
        x = layers.MaxPooling2D(2, name=f"pool{stage + 1}")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(9, activation="softmax", name="classifier")(x)
    blocks = "".join(str(b) for b in acb_blocks)
    return keras.Model(inputs, outputs, name=f"cnn_acb_w{width}_b{blocks}")


def _fold_branch(conv, bn):
    """Conv (no bias) -> BN at inference as a float64 3x3 kernel and bias."""
    assert not conv.use_bias and conv.activation is keras.activations.linear and conv.strides == (1, 1)
    assert conv.padding == "same" and conv.dilation_rate == (1, 1)
    assert bn.center and bn.scale and bn.axis in (-1, 3, [-1], [3])
    gamma, beta, mean, var = (np.asarray(w.numpy(), np.float64)
                              for w in (bn.gamma, bn.beta, bn.moving_mean, bn.moving_variance))
    scale = gamma / np.sqrt(var + bn.epsilon)
    kernel = np.asarray(conv.kernel.numpy(), np.float64) * scale
    kh, kw = conv.kernel_size
    full = np.zeros((3, 3) + kernel.shape[2:])
    full[(3 - kh) // 2:(3 - kh) // 2 + kh, (3 - kw) // 2:(3 - kw) // 2 + kw] = kernel  # centre the 1x3 / 3x1
    return full, beta - scale * mean


def folded_blocks(model):
    """[(kernel 3x3xCinxCout, bias Cout) per block, in order], every branch of a block folded and summed."""
    out, block = [], 1
    names = {l.name for l in model.layers}
    while f"block{block}_conv" in names:
        kernel, bias = 0.0, 0.0
        for label in ("conv", "hor", "ver"):
            if f"block{block}_{label}" in names:
                k, b = _fold_branch(model.get_layer(f"block{block}_{label}"), model.get_layer(f"block{block}_{label}_bn"))
                kernel, bias = kernel + k, bias + b
        out.append((kernel.astype(np.float32), bias.astype(np.float32)))
        block += 1
    return out


def fold_cnn_acb(model, template):
    """Inference copy of a trained cnn_acb on the graph of `template` (the BN-folded cnn_base, e.g. the exported
    s4043097_project1_model_fused.keras): Reshape, Conv2D(3x3, bias, ReLU) blocks, MaxPooling2D, Flatten, Dense.

    The template's config is reused unchanged apart from the model name, so the layer types, order, shapes and
    settings are identical; only the weights come from `model`.
    """
    config = template.get_config()
    config["name"] = model.name + "_folded"
    folded = keras.Model.from_config(config)
    convs = [l for l in folded.layers if isinstance(l, layers.Conv2D)]
    blocks = folded_blocks(model)
    assert len(convs) == len(blocks), (len(convs), len(blocks))
    for conv, (kernel, bias) in zip(convs, blocks):
        assert conv.kernel_size == (3, 3) and conv.use_bias and conv.activation is keras.activations.relu
        conv.set_weights([kernel, bias])
    dense = [l for l in folded.layers if isinstance(l, layers.Dense)]
    assert len(dense) == 1
    dense[0].set_weights(model.get_layer("classifier").get_weights())
    return folded
