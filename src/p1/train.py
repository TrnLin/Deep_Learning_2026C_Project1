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


def compile_model(model, learning_rate=1e-3, weight_decay=1e-4, label_smoothing=0.0, soft_labels=False):
    """AdamW with decoupled weight decay (not applied to biases or normalisation scales/offsets).

    `learning_rate` is a number or a keras.optimizers.schedules.LearningRateSchedule. Label smoothing or
    `soft_labels` (mixup) need one-hot targets and so the categorical loss.
    """
    optimizer = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    loss = (keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
            if label_smoothing or soft_labels else "sparse_categorical_crossentropy")
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


class _EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds = []  # kept across fit() calls, so a two-phase run times every epoch

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(time.perf_counter() - self._t0)


class _LogLearningRate(keras.callbacks.Callback):
    """Records the learning rate in the history, also when it comes from a schedule."""

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and "learning_rate" not in logs:
            logs["learning_rate"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))


def unfreeze(model):
    """Make every layer trainable except BatchNormalization, which stays frozen and so in inference mode.

    Fine-tuning recipe (Chollet & Watson ch. 8; Keras transfer-learning guide): updating BatchNorm statistics
    with small batches of a new domain would shift every activation the pretrained weights rely on. Calling
    the backbone with training=False is not enough in Keras 3 once it is trainable again (measured: the moving
    statistics changed), while a BatchNormalization layer with trainable=False always runs in inference mode.
    Setting model.trainable does not reach a nested frozen model either, hence the walk over every layer.
    """
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            layer.trainable = True
            unfreeze(layer)
        else:
            layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)


def train_model(model, X_train, y_train, validation=None, epochs=100, batch_size=128, learning_rate=1e-3,
                weight_decay=1e-4, patience=10, schedule="plateau_es", fine_tune=None, verbose=0,
                label_smoothing=0.0, augment=None, seed=None, sources=None, teacher=None):
    """Compile and fit. y values are integer class indices in CLASSES order.

    schedule="cosine" (ADR-fixed-budget-100-epochs): exactly `epochs` epochs, the learning rate decaying
    from `learning_rate` to 0 along a cosine, final weights kept. `validation` only feeds the curves; it
    decides nothing, so every model gets the same budget and the validation score is not selected on.
    schedule="plateau_es" (the first protocol): with `validation`, early stopping on validation loss (best
    weights restored) and learning-rate halving on plateaus; without it, exactly `epochs` epochs.

    fine_tune={"after": k, "learning_rate": lr} (cosine only; pretrained backbones built frozen): the first k
    epochs fit what the model leaves trainable (the head), with a cosine from `learning_rate` to 0 over k
    epochs; then every layer except BatchNormalization is made trainable (unfreeze()), the model is recompiled (a fresh optimizer) and the other
    epochs - k epochs run with a cosine from lr to 0. The total budget stays `epochs`.

    augment={"rotate": deg, "gamma": a, "noise": s, "mixup": alpha} (any subset; p1.augment): the training
    images are transformed afresh every epoch in a tf.data pipeline seeded with `seed`; validation images never.
    Each epoch has the same number of steps as without augmentation, so the schedules are unchanged.
    The "src_*" settings also need `sources`, the reconstructed digits aligned with X_train (p1.phase).
    `teacher` (with the "src_*" settings): train on the teacher's probabilities instead of the labels.

    Returns a summary dict including the history.
    """
    from .augment import check_augment, training_dataset, uses_soft_labels
    from .locks import EpochGate

    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
    if fine_tune is not None and schedule != "cosine":
        raise ValueError("fine_tune needs schedule='cosine'")
    check_augment(augment)
    if augment and seed is None:
        raise ValueError("augmentation needs a seed")
    soft_labels = uses_soft_labels(augment) or teacher is not None
    # (epochs, peak learning rate) per phase; one phase unless fine-tuning
    phases = [(epochs, learning_rate)] if fine_tune is None else \
        [(fine_tune["after"], learning_rate), (epochs - fine_tune["after"], fine_tune["learning_rate"])]
    timer = _EpochTimer()
    callbacks = [EpochGate(), timer, _LogLearningRate()]
    if validation is not None and schedule == "plateau_es":
        callbacks += [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, patience // 3),
                                              min_lr=1e-5),
        ]
    n_classes = model.output_shape[-1]
    if label_smoothing or soft_labels:
        y_train = keras.utils.to_categorical(y_train, n_classes)
        if validation is not None:
            validation = (validation[0], keras.utils.to_categorical(validation[1], n_classes))
    history, done = {}, 0
    t0 = time.perf_counter()
    for phase, (n_epochs, lr) in enumerate(phases):
        if phase == 1:
            unfreeze(model)
        if schedule == "cosine":
            steps = n_epochs * math.ceil(len(X_train) / batch_size)
            lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps, alpha=0.0)
        compile_model(model, lr, weight_decay, label_smoothing, soft_labels)
        if augment:
            # A new stream per phase, so a fine-tuning phase does not replay the first phase's variants.
            train = training_dataset(X_train, y_train, augment, batch_size, seed + 1000 * phase, n_classes,
                                     sources, teacher)
            fit = model.fit(train, steps_per_epoch=math.ceil(len(X_train) / batch_size),
                            validation_data=validation, initial_epoch=done, epochs=done + n_epochs,
                            callbacks=callbacks, verbose=verbose)
        else:
            fit = model.fit(X_train, y_train, validation_data=validation, initial_epoch=done,
                            epochs=done + n_epochs, batch_size=batch_size, shuffle=True, callbacks=callbacks,
                            verbose=verbose)
        for k, vals in fit.history.items():
            history.setdefault(k, []).extend(float(v) for v in vals)
        done += n_epochs
    train_seconds = time.perf_counter() - t0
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
