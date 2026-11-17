"""Seeding, compiling and fitting a Keras model (ADR-final-model-train-split-early-stopping)."""

import math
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


SCHEDULES = ("plateau_es", "cosine")


def compile_model(model, learning_rate=1e-3, weight_decay=1e-4):
    """AdamW with decoupled weight decay (not applied to biases or normalisation scales/offsets).

    `learning_rate` is a number or a keras.optimizers.schedules.LearningRateSchedule.
    """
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


class _LogLearningRate(keras.callbacks.Callback):
    """Records the learning rate in the history, also when it comes from a schedule."""

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and "learning_rate" not in logs:
            logs["learning_rate"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))


def train_model(model, X_train, y_train, validation=None, epochs=100, batch_size=128, learning_rate=1e-3,
                weight_decay=1e-4, patience=10, schedule="plateau_es", verbose=0):
    """Compile and fit. y values are integer class indices in CLASSES order.

    schedule="cosine" (ADR-fixed-budget-cosine-training): exactly `epochs` epochs, the learning rate decaying
    from `learning_rate` to 0 along a cosine, final weights kept. `validation` only feeds the curves; it
    decides nothing, so every model gets the same budget and the validation score is not selected on.
    schedule="plateau_es" (the first protocol): with `validation`, early stopping on validation loss (best
    weights restored) and learning-rate halving on plateaus; without it, exactly `epochs` epochs.

    Returns a summary dict including the history.
    """
    from .locks import EpochGate

    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if schedule == "cosine":
        steps = epochs * math.ceil(len(X_train) / batch_size)
        learning_rate = keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=steps, alpha=0.0)
    compile_model(model, learning_rate, weight_decay)
    timer = _EpochTimer()
    callbacks = [EpochGate(), timer, _LogLearningRate()]
    if validation is not None and schedule == "plateau_es":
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
    if validation is not None and schedule == "plateau_es":
        best_epoch = int(np.argmin(history["val_loss"])) + 1  # the restored weights
    else:
        best_epoch = len(history["loss"])  # the final weights are kept
    return {
        "history": history,
        "epochs_run": len(history["loss"]),
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        # The first epoch includes XLA compilation, so it is reported separately (docs/ENVIRONMENT.md).
        "first_epoch_seconds": timer.seconds[0],
        "epoch_seconds_median": float(np.median(timer.seconds[1:])) if len(timer.seconds) > 1 else None,
    }
