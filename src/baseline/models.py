"""Model builders: name -> builder(seed, **params) returning an sklearn Pipeline.

Add a model: write a builder, add it to BUILDERS and add a block under `models:` in
config.yaml (enabled, params, grid). Remove: set enabled: false.
The classifier step is always called "clf"; grid keys are estimator params (no prefix).
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .fnn import FNNClassifier

# Models whose classifier step takes subject groups in fit (passed as clf__groups).
GROUP_AWARE = {"svm", "fnn"}


def _pre(scale: bool = True) -> list[tuple[str, Any]]:
    """Median impute, drop constant columns, then optionally standardise."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")), ("var", VarianceThreshold(0.0))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


class KMeansClassifier(ClassifierMixin, BaseEstimator):
    """KMeans on the features; P(case) = Laplace-smoothed case rate of the assigned train cluster."""

    def __init__(self, n_clusters=2, random_state=0, alpha=1.0):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.alpha = alpha

    def fit(self, X, y):
        if not self.alpha > 0:
            raise ValueError("alpha must be > 0 so that empty clusters keep a defined probability")
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        k = min(int(self.n_clusters), len(X))
        self.km_ = KMeans(n_clusters=k, random_state=self.random_state, n_init=10).fit(X)
        lab = self.km_.labels_
        self.rate_ = np.array([
            ((y[lab == c] == 1).sum() + self.alpha) / ((lab == c).sum() + 2 * self.alpha)
            for c in range(k)
        ])
        return self

    def predict_proba(self, X):
        p = self.rate_[self.km_.predict(X)]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class GroupCalibratedSVM(ClassifierMixin, BaseEstimator):
    """Preprocessing + SVC, with sigmoid (Platt) calibration over subject-grouped folds.

    fit(X, y, groups) builds explicit StratifiedGroupKFold splits by subject and fits
    CalibratedClassifierCV(Pipeline(imputer, var, scaler, SVC), method="sigmoid", cv=splits), so
    preprocessing and SVC are refitted inside every calibration fold and the sigmoid is fitted on
    subject-disjoint held-out decision values. Deliberately has no decision_function, so that
    scorers use the calibrated predict_proba. Without groups every row is its own group.
    """

    def __init__(self, kernel="rbf", C=1.0, gamma="scale", class_weight=None, random_state=0,
                 calib_folds=4):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.random_state = random_state
        self.calib_folds = calib_folds

    def _base(self) -> Pipeline:
        svc = SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, class_weight=self.class_weight,
                  random_state=self.random_state)
        return Pipeline(_pre() + [("svc", svc)])

    def fit(self, X, y, groups=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        if groups is None:
            warnings.warn(
                "GroupCalibratedSVM.fit called without groups; every row is treated as its own "
                "subject, so calibration folds are not subject-disjoint and sessions of the same "
                "subject may leak into different calibration parts.", UserWarning, stacklevel=2)
        g = np.arange(len(y)) if groups is None else np.asarray(groups)
        n = min(int(self.calib_folds), len(np.unique(g[y == 0])), len(np.unique(g[y == 1])))
        if n < 2:
            raise ValueError("Not enough subjects per class for grouped calibration")
        splits = list(StratifiedGroupKFold(n, shuffle=True, random_state=self.random_state)
                      .split(X, y, g))
        self.calibrated_ = CalibratedClassifierCV(self._base(), method="sigmoid", cv=splits,
                                                  ensemble=True)
        self.calibrated_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.calibrated_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_lr(seed, **params):
    return Pipeline(_pre() + [("clf", LogisticRegression(random_state=seed, **params))])


def build_svm(seed, **params):
    # Calibration is explicit and subject-grouped; the wrapper has no `probability` knob, so
    # passing one is a configuration error rather than silently ignored.
    return Pipeline([("clf", GroupCalibratedSVM(random_state=seed, **params))])


def build_rf(seed, **params):
    return Pipeline(_pre(scale=False) + [("clf", RandomForestClassifier(random_state=seed, **params))])


def build_knn(seed, **params):
    return Pipeline(_pre() + [("clf", KNeighborsClassifier(**params))])


def build_kmeans(seed, **params):
    return Pipeline(_pre() + [("clf", KMeansClassifier(random_state=seed, **params))])


def build_fnn(seed, **params):
    return Pipeline([("clf", FNNClassifier(random_state=seed, **params))])  # owns its preprocessing


BUILDERS = {"lr": build_lr, "svm": build_svm, "rf": build_rf, "knn": build_knn,
            "kmeans": build_kmeans, "fnn": build_fnn}


def build(name: str, seed: int, params: dict | None = None) -> Pipeline:
    """Build a fresh pipeline for ``name`` with a seed and optional fixed params."""
    return BUILDERS[name](seed, **(params or {}))


def shrink_grid(grid):
    """Smoke mode: keep only the first value of every parameter (first dict if a list)."""
    if not grid:
        return {}
    if isinstance(grid, list):
        grid = grid[0]
    return {k: [v[0]] for k, v in grid.items()}


def prefix_grid(grid):
    """Prefix estimator parameter names with the pipeline step name ``clf__``."""
    if not grid:
        return {}
    if isinstance(grid, list):
        return [prefix_grid(g) for g in grid]
    return {f"clf__{k}": v for k, v in grid.items()}
