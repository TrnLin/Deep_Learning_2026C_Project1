"""Classical baselines (experiment plan R1–R3), with the exact settings of EDA notebooks/01_eda.ipynb §9.2.

They are references to beat, not candidates: they run through the same split, junk cleaning and
measurement as the CNNs, so the comparison is like for like. Inputs are flattened images (N, 1024).
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from ..config import SEED
from . import register


def half_plane_mask():
    """The 514 pixels that determine the whole image: point symmetry about (16, 16) repeats the rest (EDA §2.2)."""
    neg = (-np.arange(32)) % 32  # index of frequency -k for every index k
    pix = np.arange(1024).reshape(32, 32)
    return (pix <= pix[neg][:, neg]).ravel()


_HALF = half_plane_mask()


def select_half_plane(flat):
    return flat[:, _HALF]


@register("majority", kind="sklearn")
def majority():
    """R1: always predicts the most frequent training class (the common-sense floor)."""
    return DummyClassifier(strategy="most_frequent")


@register("logreg_halfplane", kind="sklearn")
def logreg_halfplane(C=0.01):
    """R2: logistic regression on the 514 half-plane pixels (EDA: 71.9% with 5,663 stored values)."""
    return make_pipeline(FunctionTransformer(select_half_plane), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


@register("svm_pca100", kind="sklearn")
def svm_pca100(n_components=100, C=10.0):
    """R3: PCA-100 + RBF-SVM, the strongest EDA baseline (79.2% on all / 86.7% on non-junk, EDA split)."""
    return make_pipeline(PCA(n_components=n_components, random_state=SEED), StandardScaler(), SVC(C=C))
