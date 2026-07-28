"""Detector registry with a small, explainable set of anomaly scorers.

Each detector exposes a uniform interface:
    fit(X)           - learn parameters from a calibration frame
    score_samples(X) - return larger-is-more-anomalous scores (float array)

A `StandardScaler` is fit on the calibration frame only, so detectors that rely
on scaled features never see the evaluation window during fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class Detector(Protocol):
    name: str

    def fit(self, X: np.ndarray) -> Detector: ...

    def score_samples(self, X: np.ndarray) -> np.ndarray: ...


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


REGISTRY: dict[str, type] = {
    "isolation_forest": IsolationForestDetector,
    "zscore_rule": ZscoreDetector,
}


def make_detector(name: str, random_state: int = 0) -> Detector:
    """Construct a detector by registry name."""
    if name not in REGISTRY:
        raise KeyError(f"unknown detector '{name}'; choices: {sorted(REGISTRY)}")
    return REGISTRY[name](random_state=random_state)  # type: ignore[call-arg]
