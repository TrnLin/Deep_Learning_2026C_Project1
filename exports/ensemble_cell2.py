"""Standalone reduced-notebook Cell 2. Run beside cnn_w32_rotation_ensemble.keras."""
import keras
import numpy as np

model = keras.models.load_model("cnn_w32_rotation_ensemble.keras", compile=False)


def predict_fn(X32x32: np.ndarray) -> np.ndarray:
    images = np.asarray(X32x32, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (32, 32):
        raise ValueError(f"expected (N, 32, 32) images, got {images.shape}")
    classes = np.array(list("abcdefghk"))
    if len(images) == 0:
        return classes[:0]
    batches = [model.predict_on_batch(images[i:i + 128]).argmax(axis=1)
               for i in range(0, len(images), 128)]
    return classes[np.concatenate(batches)]
