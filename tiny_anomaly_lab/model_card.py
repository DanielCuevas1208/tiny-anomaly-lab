"""Render a model card as Markdown from experiment metadata.

The card follows a compact, human-readable layout. It records the model, the
calibration and evaluation periods, the leakage controls in place, the metrics,
the intended use and the known limitations.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class CardInput:
    detector_name: str
    feature_columns: list[str]
    calibration_start: str
    calibration_end: str
    evaluation_start: str
    evaluation_end: str
    n_calibration: int
    n_evaluation: int
    n_evaluation_anomalies: int
    metrics: dict[str, float | int]
    random_state: int
    window: int
    lags: tuple[int, ...]
    contamination: float
    threshold_source: str
    calibration_anomalies_dropped: bool


LEAKAGE_CONTROLS = [
    "The detector is fit on the calibration window only.",
    "The scaler is fit on the calibration window only.",
    "The threshold comes from calibration scores, not evaluation labels.",
    "All features use past and current rows only; future rows are never read.",
]

INTENDED_USE = (
    "Use this card to reproduce a leakage-safe anomaly experiment on small "
    "time-series datasets. Treat the output as a teaching and review artifact, "
    "not as a production control."
)

LIMITATIONS = [
    "The bundled dataset is synthetic and small; results are illustrative.",
    "Isolation Forest scores shift when the random state or scikit-learn version changes.",
    "Causal rolling features lag true change points by the window length.",
    "The detector assumes the calibration window is close to normal operation.",
    "Mahalanobis contributions are signed; correlated features can offset each other.",
]

EXPLANATION_METHODS: dict[str, str] = {
    "isolation_forest": (
        "No native additive decomposition ships with the lab. The contribution "
        "panel is omitted for this detector."
    ),
    "zscore_rule": (
        "Per-feature contribution is the absolute standardised residual. The "
        "largest value marks the feature that drove the row score."
    ),
    "mahalanobis": (
        "Per-feature contribution equals deviation times precision-weighted "
        "deviation. Row contributions sum to the squared Mahalanobis distance. "
        "Negative values show features that offset the distance through correlation."
    ),
}


def _table(rows: Iterable[tuple[str, str]]) -> str:
    lines = ["| Field | Value |", "| --- | --- |"]
    for key, val in rows:
        lines.append(f"| {key} | {val} |")
    return "\n".join(lines)


def render_card(card: CardInput) -> str:
    """Render a Markdown model card from structured experiment metadata."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d UTC")
    header = [
        f"# Model card: {card.detector_name}",
        "",
        f"Generated: {generated}.",
        "",
        "## Overview",
        "",
        INTENDED_USE,
        "",
    ]
    identity = _table(
        [
            ("Detector", card.detector_name),
            ("Random state", str(card.random_state)),
            ("Rolling window (hours)", str(card.window)),
            ("Lags (hours)", ", ".join(str(lag) for lag in card.lags)),
            ("Contamination", str(card.contamination)),
            ("Threshold source", card.threshold_source),
            ("Calibration anomalies dropped", str(card.calibration_anomalies_dropped)),
        ]
    )
    windows = _table(
        [
            ("Calibration rows", str(card.n_calibration)),
            ("Calibration start", card.calibration_start),
            ("Calibration end", card.calibration_end),
            ("Evaluation rows", str(card.n_evaluation)),
            ("Evaluation start", card.evaluation_start),
            ("Evaluation end", card.evaluation_end),
            ("Evaluation anomalies", str(card.n_evaluation_anomalies)),
        ]
    )
    metrics_rows = [(k, str(v)) for k, v in card.metrics.items()]
    features_block = ", ".join(card.feature_columns)
    sections = [
        *header,
        "## Identity",
        "",
        identity,
        "",
        "## Data windows",
        "",
        windows,
        "",
        "## Features",
        "",
        f"Derived features ({len(card.feature_columns)}): {features_block}.",
        "",
        "## Leakage controls",
        "",
        *_bullet(LEAKAGE_CONTROLS),
        "",
        "## Metrics (evaluation window)",
        "",
        _table(metrics_rows),
        "",
        "## Local feature contribution",
        "",
        EXPLANATION_METHODS.get(
            card.detector_name,
            "This detector ships no per-feature contribution method.",
        ),
        "",
        "## Intended use",
        "",
        INTENDED_USE,
        "",
        "## Limitations",
        "",
        *_bullet(LIMITATIONS),
        "",
    ]
    return "\n".join(sections)


def _bullet(items: Iterable[str]) -> list[str]:
    return [f"- {item}" for item in items]
