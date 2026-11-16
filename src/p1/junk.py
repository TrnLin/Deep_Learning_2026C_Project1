"""Junk single-line image detector (EDA notebooks/01_eda.ipynb §6, ADR-junk-training-cleaning).

Principle: junk images carry no class information, so the clusters they form have evenly spread labels.
1. PCA-50 of the raw pixels, then k-means with 30 clusters (labels not used).
2. Clusters whose label evenness (normalised entropy) is >= 0.97 are junk clusters.
3. A logistic regression on the PCA features learns junk-cluster membership; its probability is the
   junk score. Training images get out-of-fold scores, new images get scores from the model fitted on
   all training images.

Fit on the training split only; validation and test images are only scored, never used for fitting.
"""

import json
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, cache_dir

JUNK_PARAMS = {"n_components": 50, "n_clusters": 30, "min_evenness": 0.97, "n_folds": 5}


def label_evenness(labels, n_classes=len(CLASSES)):
    """Normalised entropy of a label set: 1 = spread evenly over all classes, 0 = a single class."""
    _, counts = np.unique(labels, return_counts=True)
    share = counts / counts.sum()
    return float(-(share * np.log(share)).sum() / np.log(n_classes))


@dataclass
class JunkDetector:
    pca: PCA
    classifier: Pipeline
    cluster_evenness: np.ndarray  # evenness of each k-means cluster
    junk_clusters: np.ndarray  # ids of the clusters marked as junk

    def score(self, X):
        """Junk probability for each image in X (N, 32, 32)."""
        return self.classifier.predict_proba(self.pca.transform(X.reshape(len(X), -1)))[:, 1]


def fit_junk_detector(X_train, y_train, seed, n_components=50, n_clusters=30, min_evenness=0.97, n_folds=5):
    """Fit the detector on training images. Returns (out-of-fold scores for X_train, JunkDetector)."""
    y_train = np.asarray(y_train)
    pca = PCA(n_components=n_components, random_state=seed).fit(X_train.reshape(len(X_train), -1))
    Z = pca.transform(X_train.reshape(len(X_train), -1))

    clusters = KMeans(n_clusters=n_clusters, n_init=4, random_state=seed).fit_predict(Z)
    evenness = np.array([label_evenness(y_train[clusters == k]) for k in range(n_clusters)])
    junk_clusters = np.flatnonzero(evenness >= min_evenness)
    in_junk = np.isin(clusters, junk_clusters).astype(int)
    if in_junk.min() == in_junk.max():
        raise RuntimeError(f"no junk/non-junk contrast: {len(junk_clusters)} of {n_clusters} clusters marked as junk")

    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = cross_val_predict(classifier, Z, in_junk, cv=cv, method="predict_proba")[:, 1]
    classifier.fit(Z, in_junk)
    return oof, JunkDetector(pca, classifier, evenness, junk_clusters)


def junk_scores_for_split(X, y, split, seed=None, use_cache=True):
    """Junk scores for every part of a split: out-of-fold on train, detector scores on val and test.

    Experiment helper, not needed in Cell 1. Results are cached in cache/ keyed by the split fingerprint,
    the seed and the detector settings, so repeated runs reuse one fit (about 7 s on the 64-core
    workstation) and are guaranteed to see identical flags.
    Returns {"train": ..., "val": ..., "test": ...}, each aligned with the split's index array.
    """
    seed = split.seed if seed is None else seed
    key = f"junk_{split.fingerprint()}_s{seed}_" + "_".join(f"{v}" for v in JUNK_PARAMS.values())
    path = cache_dir() / f"{key}.npz"
    if use_cache and path.exists():
        with np.load(path) as cached:
            return {part: cached[part] for part in ("train", "val", "test")}

    oof, detector = fit_junk_detector(X[split.train], np.asarray(y)[split.train], seed, **JUNK_PARAMS)
    scores = {"train": oof, "val": detector.score(X[split.val]), "test": detector.score(X[split.test])}
    if use_cache:
        np.savez_compressed(path, **scores)
        path.with_suffix(".json").write_text(json.dumps({
            "split": split.fingerprint(), "seed": seed, **JUNK_PARAMS,
            "junk_clusters": detector.junk_clusters.tolist(),
            "cluster_evenness": np.round(detector.cluster_evenness, 4).tolist(),
        }, indent=1))
    return scores
