"""Multi-view inference: several independent phase reconstructions of each spectrum through the same model(s).

Phase retrieval (p1.phase) starts each image from random images, so two retrievals of one spectrum can give
slightly different digits. Here each "view" is one full retrieval with fixed random starts from one seed
(p1.phase.retrieve(..., shared_starts=True)), so an image's view depends only on the image and the seed, never
on batch size, chunking or order. The class probabilities of the views are averaged with equal weights.
No weights are added and nothing is trained: the parameter count is that of the model(s) passed in.

    from p1.multiview_predict import make_multiview_predict_fn
    predict_fn = make_multiview_predict_fn(source_model)          # seeds 0, 1, 2; raw spectra -> letters

For one folded source CNN, make_early_exit_predict_fn(source_model) can skip
third-view reconstructions when the first two views already determine the label.

The inputs of the source models are centred sources (p1.phase.centre), as for p1.source_predict.
"""

import numpy as np

from .config import CLASSES, IMAGE_SHAPE

VIEW_SEEDS = (0, 1, 2)
# Images per retrieval call. Each image runs `restarts` (8) copies, so 512 images is 4,096 HIO problems:
# a few hundred MB of GPU memory, small enough to share the card with training jobs.
VIEW_CHUNK = 512


def _check(X):
    X = np.asarray(X, np.float32)
    if X.ndim != 3 or X.shape[1:] != IMAGE_SHAPE:
        raise ValueError(f"expected images of shape (N, 32, 32), got {X.shape}")
    return X


def source_views(X, seeds=VIEW_SEEDS, chunk=VIEW_CHUNK, *, parallel_scales=False, hio_iterations=None):
    """Centred sources of X (N, 32, 32) for each seed, in ascending seed order.

    Returns {"seeds": (V,), "sources": (V, N, 32, 32), "error": (V, N), "log_range": (V, N)}.
    hio_iterations optionally overrides the frozen HIO iteration count for every view.
    """
    from .phase import centre, retrieval_settings, retrieve_sources

    X = _check(X)
    seeds = sorted(int(s) for s in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"need distinct seeds, got {seeds}")
    if chunk < 1:
        raise ValueError("chunk must be positive")
    n = len(X)
    out = {"seeds": np.asarray(seeds), "sources": np.zeros((len(seeds), n, *IMAGE_SHAPE), np.float32),
           "error": np.zeros((len(seeds), n), np.float32), "log_range": np.zeros((len(seeds), n), np.float32)}
    settings = retrieval_settings(hio_iterations)
    if n == 0:
        return out
    for v, seed in enumerate(seeds):
        sources, log_range, error = retrieve_sources(X, chunk=chunk, seed=seed, shared_starts=True,
                                                     parallel_scales=parallel_scales, **settings)
        out["sources"][v], out["error"][v], out["log_range"][v] = centre(sources), error, log_range
    return out


def views_proba(models, sources, batch_size=1024):
    """Equal-weight mean over models and views of the class probabilities.

    models: one Keras model or a list (each takes centred sources); sources: (V, N, 32, 32).
    Returns (N, 9) in CLASSES order.
    """
    from .predict import predict_proba

    models = models if isinstance(models, (list, tuple)) else [models]
    sources = np.asarray(sources, np.float32)
    if sources.ndim != 4:
        raise ValueError(f"expected views of shape (V, N, 32, 32), got {sources.shape}")
    total = np.zeros((sources.shape[1], len(CLASSES)), np.float64)
    for model in models:
        for view in sources:
            total += predict_proba(model, view, batch_size)
    return (total / (len(models) * len(sources))).astype(np.float32)


def predict_proba_multiview(models, X, seeds=VIEW_SEEDS, chunk=VIEW_CHUNK, batch_size=1024, *,
                            parallel_scales=False, hio_iterations=None):
    """Raw spectra X (N, 32, 32) -> (N, 9) probabilities averaged over the views of `seeds` and over `models`."""
    X = _check(X)
    if len(X) == 0:
        return np.zeros((0, len(CLASSES)), np.float32)
    views = source_views(X, seeds, chunk, parallel_scales=parallel_scales, hio_iterations=hio_iterations)
    return views_proba(models, views["sources"], batch_size)


def make_multiview_predict_fn(models, seeds=VIEW_SEEDS, chunk=VIEW_CHUNK, batch_size=1024, *,
                            parallel_scales=False, hio_iterations=None):
    """predict_fn(X32x32) -> NumPy array of letters (dtype <U1); empty input gives an empty array."""

    def predict_fn(X32x32):
        X = _check(X32x32)
        if len(X) == 0:
            return np.empty(0, dtype="<U1")
        p = predict_proba_multiview(models, X, seeds, chunk, batch_size,
                                    parallel_scales=parallel_scales, hio_iterations=hio_iterations)
        return np.asarray(CLASSES)[p.argmax(axis=1)]

    return predict_fn


def _third_view_for_pending(X, pending, chunk, *, compact=False, parallel_scales=False, hio_iterations=None):
    """Scatter third-view digits back to their original rows for the CNN."""
    third = np.zeros_like(X)
    if compact:
        third[pending] = source_views(X[pending], seeds=VIEW_SEEDS[2:], chunk=chunk,
                                      parallel_scales=parallel_scales, hio_iterations=hio_iterations)["sources"][0]
        return third
    # Keep the full chunks and the shorter final chunk separate. Pad the packed
    # inputs so each FFT uses its original batch shape, even for a single pending row.
    full = len(X) - len(X) % chunk
    for rows, size in ((pending[pending < full], chunk), (pending[pending >= full], len(X) - full)):
        if not len(rows):
            continue
        padded = np.pad(rows, (0, -len(rows) % size), mode="edge")
        sources = source_views(X[padded], seeds=VIEW_SEEDS[2:], chunk=size,
                               parallel_scales=parallel_scales, hio_iterations=hio_iterations)["sources"][0]
        third[rows] = sources[:len(rows)]
    return third


def make_early_exit_predict_fn(model, chunk=VIEW_CHUNK, batch_size=1024, *, compact_third=False,
                               parallel_scales=False, hio_iterations=None):
    """Predict letters for one softmax source CNN, skipping redundant third-view reconstructions.

    Each class can gain at most one more probability point from the third view.
    A lead greater than one in the first two views' summed probabilities fixes
    the winner. This bound applies to labels only. Use predict_proba_multiview
    when the caller needs the probabilities averaged over all three views.

    compact_third packs the remaining spectra without repeating inputs to pad
    FFT batches. The per-image starting guesses and iteration count are the same.
    Different FFT batch shapes can introduce device-specific numerical differences.
    For requests of up to 16 spectra per chunk, parallel_scales also batches
    independent scale trials within each reconstruction stage. Changing hio_iterations
    can change the labels. The early-exit bound holds within the selected budget.
    """
    from .predict import predict_proba

    if chunk < 1 or batch_size < 1:
        raise ValueError("chunk and batch_size must be positive")

    def predict_fn(X32x32):
        X = _check(X32x32)
        if len(X) == 0:
            return np.empty(0, dtype="<U1")
        first, second = source_views(X, seeds=VIEW_SEEDS[:2], chunk=chunk,
                                     parallel_scales=parallel_scales, hio_iterations=hio_iterations)["sources"]
        scores = predict_proba(model, first, batch_size).astype(np.float64)
        scores += predict_proba(model, second, batch_size)
        del first, second
        best_two = np.partition(scores, -2, axis=1)[:, -2:]
        # The reference rounds its final average to float32 before argmax.
        # Keep borderline rows on the full path, including any possible tie.
        guard = 4 * np.finfo(np.float32).eps
        pending = np.flatnonzero(best_two[:, 1] - best_two[:, 0] <= 1.0 + guard)
        if len(pending):
            third = _third_view_for_pending(X, pending, chunk, compact=compact_third,
                                            parallel_scales=parallel_scales, hio_iterations=hio_iterations)
            # Match the original CNN batch shapes. Decided rows contain zeros
            # and their extra predictions do not enter the scores.
            scores[pending] += predict_proba(model, third, batch_size)[pending]
        return np.asarray(CLASSES)[(scores / 3).astype(np.float32).argmax(axis=1)]

    return predict_fn
