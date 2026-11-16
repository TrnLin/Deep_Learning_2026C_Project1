"""Seeding, compiling and fitting a Keras model (ADR-final-model-train-split-early-stopping)."""

import time

import keras
import numpy as np
import tensorflow as tf


def set_seeds(seed, deterministic=True):
    """Seed Python, NumPy and TensorFlow (weight initialisation, shuffling, dropout).

    `deterministic` also enables TensorFlow op determinism, so the same seed on the same machine gives
    the same weights. It is a process-wide switch and cannot be turned off again.
    """
    keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def compile_model(model, learning_rate=1e-3, weight_decay=1e-4):
    """AdamW with decoupled weight decay (not applied to biases or normalisation scales/offsets)."""
    optimizer = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class _EpochTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(time.perf_counter() - self._t0)


def train_model(model, X_train, y_train, validation=None, epochs=100, batch_size=128, learning_rate=1e-3,
                weight_decay=1e-4, patience=10, verbose=0):
    """Compile and fit. With `validation` = (X_val, y_val): early stopping on validation loss (best weights
    restored) and learning-rate halving on plateaus. Without it: exactly `epochs` epochs.

    y values are integer class indices in CLASSES order. Returns a summary dict including the history.
    """
    compile_model(model, learning_rate, weight_decay)
    timer = _EpochTimer()
    callbacks = [timer]
    if validation is not None:
        callbacks += [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, patience // 3),
                                              min_lr=1e-5),
        ]
    t0 = time.perf_counter()
    fit = model.fit(X_train, y_train, validation_data=validation, epochs=epochs, batch_size=batch_size,
                    shuffle=True, callbacks=callbacks, verbose=verbose)
    train_seconds = time.perf_counter() - t0

    history = {k: [float(v) for v in vals] for k, vals in fit.history.items()}
    best_epoch = int(np.argmin(history["val_loss"])) + 1 if validation is not None else len(history["loss"])
    return {
        "history": history,
        "epochs_run": len(history["loss"]),
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        # The first epoch includes XLA compilation, so it is reported separately (docs/ENVIRONMENT.md).
        "first_epoch_seconds": timer.seconds[0],
        "epoch_seconds_median": float(np.median(timer.seconds[1:])) if len(timer.seconds) > 1 else None,
    }
