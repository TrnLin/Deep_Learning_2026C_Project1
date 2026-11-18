"""Single-view supervised contrastive learning on unchanged spectra."""
import math
import time

import keras
import numpy as np
import tensorflow as tf

from .locks import EpochGate
from .train import _EpochTimer, train_model


def contrastive_loss(labels, projections):
    """Mean negative log-probability of each other same-class example (paper Eq. 2)."""
    z = tf.math.l2_normalize(projections, axis=1)
    logits = tf.matmul(z, z, transpose_b=True) / 0.1
    labels = tf.reshape(labels, [-1])
    other = ~tf.eye(tf.size(labels), dtype=tf.bool)
    positives = other & (labels[:, None] == labels[None, :])
    denominator = tf.reduce_logsumexp(tf.where(other, logits, -1e9), axis=1)
    counts = tf.reduce_sum(tf.cast(positives, logits.dtype), axis=1)
    sums = tf.reduce_sum(tf.where(positives, denominator[:, None] - logits, 0.), axis=1)
    valid = tf.reduce_sum(tf.cast(counts > 0, logits.dtype))
    return tf.math.divide_no_nan(tf.reduce_sum(tf.math.divide_no_nan(sums, counts)), valid)


def train_supcon(model, X_train, y_train, *, supcon_epochs, epochs, batch_size, learning_rate,
                 weight_decay, verbose, **options):
    # cnn_base has a Flatten/GAP representation followed by dropout and the linear classifier.
    timer = _EpochTimer()
    start = time.perf_counter()
    features = model.layers[-3].output
    projected = keras.layers.Dense(128, activation="relu")(features)
    projected = keras.layers.Dense(128)(projected)
    pretrain = keras.Model(model.input, projected)
    steps = supcon_epochs * math.ceil(len(X_train) / batch_size)
    optimizer = keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(learning_rate, steps),
                                       weight_decay=weight_decay)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    pretrain.compile(optimizer=optimizer, loss=contrastive_loss)
    pre = pretrain.fit(X_train, y_train, epochs=supcon_epochs, batch_size=batch_size, shuffle=True,
                       callbacks=[EpochGate(), timer], verbose=verbose)
    for layer in model.layers[:-1]:
        layer.trainable = False
    fit = train_model(model, X_train, y_train, epochs=epochs - supcon_epochs, batch_size=batch_size,
                      learning_rate=learning_rate, weight_decay=weight_decay, verbose=verbose, **options)
    fit["history"]["supcon_loss"] = pre.history["loss"]
    fit["epochs_run"] += supcon_epochs
    fit["best_epoch"] += supcon_epochs
    fit["train_seconds"] = time.perf_counter() - start
    fit["first_epoch_seconds"] = timer.seconds[0]
    fit["supcon_epoch_seconds_median"] = float(np.median(timer.seconds))
    return fit
