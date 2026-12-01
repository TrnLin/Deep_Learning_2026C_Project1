"""Reader alternatives for the matched B2 fine-tuning experiment."""
import keras


def branch_reader(reader):
    """Factor the existing linear logits, then learn a residual reliability weight."""
    layers = keras.layers
    spatial, spectral, errors = reader.layers[-3].input
    weights, bias = reader.get_layer("probs").get_weights()
    pieces = []
    offset = 0
    for label, features in (("spatial", spatial), ("spectral", spectral), ("error", errors)):
        width = features.shape[-1]
        projection = layers.Dense(9, use_bias=label == "error", trainable=False, name=label + "_logits")
        pieces.append(projection(features))
        projection.set_weights([weights[offset:offset + width]] + ([bias] if label == "error" else []))
        offset += width
    a, b, c = pieces
    cues = layers.Concatenate(name="reliability_inputs")([layers.Softmax(name="spatial_votes")(a),
                                                           layers.Softmax(name="spectral_votes")(b), errors])
    hidden = layers.Dense(8, activation="tanh", name="reliability_features")(cues)
    gate = layers.Dense(1, activation="tanh", kernel_initializer="zeros", name="reliability")(hidden)
    logits = layers.Add(name="fusion_logits")([a, b, c, layers.Multiply(name="correction")([
        gate, layers.Subtract(name="branch_difference")([a, b])])])
    return keras.Model(reader.inputs, layers.Softmax(name="fused_probs")(logits), name="branch_reader")
