"""The single prediction path shared by every model, every experiment and both reduced-notebook cells."""

import numpy as np

from .config import CLASSES, IMAGE_SHAPE

# Images per forward pass. Fixed so that inference times are comparable across models.
PREDICT_BATCH_SIZE = 1024


def predict_proba(model, X, batch_size=PREDICT_BATCH_SIZE):
    """Class probabilities (N, 9) in CLASSES order. Inference only: no weight or statistic is updated.

    A predict_on_batch loop gives the same outputs as model.predict but skips its per-call set-up, which
    dominated for small models (measured for a 44k-parameter CNN on 4,500 images: GPU 16 ms vs 101 ms,
    one image 0.7 ms vs 66 ms; CPU 281 ms vs 346 ms). Repeat runs of the same model vary between about
    16 and 24 ms on GPU, so small GPU differences between models are noise.
    """
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.zeros((0, len(CLASSES)), dtype=np.float32)
    return np.concatenate([np.asarray(model.predict_on_batch(X[i:i + batch_size]))
                           for i in range(0, len(X), batch_size)])


def make_predict_fn(model, batch_size=PREDICT_BATCH_SIZE):
    """Return predict_fn(X32x32) -> NumPy string array of letters, as the assignment specifies.

    The reduced notebook defines the same function body against its global `model`.
    """

    def predict_fn(X32x32: np.ndarray) -> np.ndarray:
        X = np.asarray(X32x32, dtype=np.float32)
        if X.ndim != 3 or X.shape[1:] != IMAGE_SHAPE:
            raise ValueError(f"expected images of shape (N, 32, 32), got {X.shape}")
        return np.asarray(CLASSES)[predict_proba(model, X, batch_size).argmax(axis=1)]

    return predict_fn
