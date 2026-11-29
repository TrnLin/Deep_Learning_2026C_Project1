"""Inference on reconstructed digit images from raw spectra."""

import numpy as np

from .config import CLASSES


def spectra_to_sources(X, *, hio_iterations=None):
    """Reconstruct and centre digits, optionally overriding the HIO iteration count."""
    from .phase import centre, retrieval_settings, retrieve_sources

    sources, _, error = retrieve_sources(np.asarray(X, np.float32), **retrieval_settings(hio_iterations))
    return centre(sources), error


def make_spectrum_predict_fn(source_model, spectrum_model=None, batch_size=1024):
    """predict_fn(X32x32) -> letters. With spectrum_model: the equal-weight mean of both models' probabilities."""
    from p1.predict import predict_proba

    def predict_fn(X32x32):
        X = np.asarray(X32x32, np.float32)
        if X.ndim != 3 or X.shape[1:] != (32, 32):
            raise ValueError(f"expected images of shape (N, 32, 32), got {X.shape}")
        if len(X) == 0:
            return np.empty(0, dtype="<U1")
        p = predict_proba(source_model, spectra_to_sources(X)[0], batch_size)
        if spectrum_model is not None:
            p = 0.5 * (p + predict_proba(spectrum_model, X, batch_size))
        return np.asarray(CLASSES)[p.argmax(axis=1)]

    return predict_fn


def predict_cascade(X, spectrum_model, source_model, margin=0.25, batch_size=1024, *,
                    reconstruction_seed=None, max_routed=None, hio_iterations=None):
    """Return probabilities and the routing mask. Limit reconstructions per call with max_routed.

    When the limit binds, reconstruct the lowest-margin inputs first. Equal margins retain input order.
    A fixed reconstruction seed gives every routed image the same starting guesses.
    hio_iterations overrides the solver budget and can change the resulting labels.
    """
    from .predict import predict_proba

    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or X.shape[1:] != (32, 32):
        raise ValueError(f"expected images of shape (N, 32, 32), got {X.shape}")
    if not 0 <= margin <= 1:
        raise ValueError("margin must be between zero and one")
    if max_routed is not None and (not isinstance(max_routed, (int, np.integer)) or max_routed < 0):
        raise ValueError("max_routed must be a nonnegative integer or None")
    p = predict_proba(spectrum_model, X, batch_size)
    top = np.sort(p, axis=1)[:, -2:]
    gaps = top[:, 1] - top[:, 0]
    routed = gaps <= margin
    if max_routed is not None and np.count_nonzero(routed) > max_routed:
        selected = np.flatnonzero(routed)
        keep = selected[np.argsort(gaps[selected], kind="stable")[:max_routed]]
        routed[:] = False
        routed[keep] = True
    if np.any(routed):
        if reconstruction_seed is None:
            sources, _ = spectra_to_sources(X[routed], hio_iterations=hio_iterations)
        else:
            from p1.multiview_predict import source_views

            sources = source_views(X[routed], seeds=(reconstruction_seed,), parallel_scales=True,
                                   hio_iterations=hio_iterations)["sources"][0]
        p[routed] = (p[routed] + predict_proba(source_model, sources, batch_size)) * 0.5
    return p, routed
