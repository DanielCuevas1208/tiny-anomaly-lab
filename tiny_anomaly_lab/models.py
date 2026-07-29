"""Detector registry with a small, explainable set of anomaly scorers.

Each detector exposes a uniform interface:
    fit(X)           - learn parameters from a calibration frame
    score_samples(X) - return larger-is-more-anomalous scores (float array)
    explain_samples(X) - return per-feature contributions to the score

A `StandardScaler` is fit on the calibration frame only. Detectors that rely
on scaled features never see the evaluation window during fitting.

Local feature contribution
--------------------------
`explain_samples` returns an array shaped `(n_rows, n_features)` that
attributes the row score to the input feature columns. Two semantics ship
with the lab:

- `zscore_rule`: the absolute standardised residual per feature. The largest
  contribution marks the feature that drove the score.
- `mahalanobis`: a signed exact decomposition whose row sum equals the squared
  Mahalanobis distance. Negative values show features that offset the distance
  through correlation.

`isolation_forest` has no native additive decomposition in this lab. Its
`explain_samples` returns zeros, so reports skip its contribution panel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class Detector(Protocol):
    name: str

    def fit(self, X: np.ndarray) -> Detector: ...

    def score_samples(self, X: np.ndarray) -> np.ndarray: ...

    def explain_samples(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class IsolationForestDetector:
    """Isolation Forest wrapped to expose a larger-is-more-anomalous score."""

    random_state: int = 0
    n_estimators: int = 120
    contamination: float = 0.05
    name: str = "isolation_forest"

    def __post_init__(self) -> None:
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1,
        )

    def fit(self, X: np.ndarray) -> IsolationForestDetector:
        self._scaler.fit(X)
        self._model.fit(self._scaler.transform(X))
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        # sklearn's decision_function grows with normality; invert it.
        return -self._model.decision_function(self._scaler.transform(X))

    def explain_samples(self, X: np.ndarray) -> np.ndarray:
        # The forest has no native additive per-feature attribution here.
        return np.zeros((X.shape[0], X.shape[1]), dtype=float)


@dataclass
class ZscoreDetector:
    """Maximum absolute standardised residual across features.

    This baseline uses a scaler fit on the calibration window. It is fully
    explainable: a high score means feature values moved far from the norm the
    detector learned while it was calibrated.
    """

    random_state: int = 0
    name: str = "zscore_rule"

    def __post_init__(self) -> None:
        self._scaler = StandardScaler()

    def fit(self, X: np.ndarray) -> ZscoreDetector:
        self._scaler.fit(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        scaled = self._scaler.transform(X)
        return np.max(np.abs(scaled), axis=1)

    def explain_samples(self, X: np.ndarray) -> np.ndarray:
        # Per-feature anomaly evidence. The score is the max of these values.
        scaled = self._scaler.transform(X)
        return np.abs(scaled)


@dataclass
class MahalanobisDetector:
    """Correlation-aware multivariate distance from the calibration norm.

    The score is the Mahalanobis distance under a shrinkage estimate of the
    covariance matrix. The shrinkage keeps the estimate stable on the small
    calibration windows the lab targets. The detector is explainable: the
    squared distance decomposes exactly into signed per-feature contributions
    that capture how each feature pulls the row toward, or away from, the norm.
    """

    random_state: int = 0
    name: str = "mahalanobis"

    def __post_init__(self) -> None:
        self._cov = LedoitWolf(assume_centered=False)

    def fit(self, X: np.ndarray) -> MahalanobisDetector:
        self._cov.fit(X)
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        squared = self._cov.mahalanobis(X)
        return np.sqrt(np.maximum(squared, 0.0))

    def explain_samples(self, X: np.ndarray) -> np.ndarray:
        precision = self._cov.get_precision()
        deviation = X - self._cov.location_
        # d^T S^-1 d = sum_i d_i * (S^-1 d)_i, so the row sum equals the squared score.
        projected = deviation @ precision
        return deviation * projected


REGISTRY: dict[str, type] = {
    "isolation_forest": IsolationForestDetector,
    "zscore_rule": ZscoreDetector,
    "mahalanobis": MahalanobisDetector,
}


def make_detector(name: str, random_state: int = 0) -> Detector:
    """Construct a detector by registry name."""
    if name not in REGISTRY:
        raise KeyError(f"unknown detector '{name}'; choices: {sorted(REGISTRY)}")
    return REGISTRY[name](random_state=random_state)  # type: ignore[call-arg]
