"""Evaluation utilities that never touch the evaluation window during fitting.

Two flavours of metric are reported:
  - ranking metrics (ROC AUC, average precision, precision/recall at `k`);
  - threshold metrics, where the threshold comes from the calibration window.

A threshold derived from the calibration scores uses only normal-period data, so
flagged rows in the evaluation window were never used to choose the cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class Metrics:
    roc_auc: float
    average_precision: float
    precision_at_k: float
    recall_at_k: float
    threshold: float
    flagged: int
    true_positives: int
    false_positives: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "roc_auc": round(self.roc_auc, 4),
            "average_precision": round(self.average_precision, 4),
            "precision_at_k": round(self.precision_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "threshold": round(self.threshold, 6),
            "flagged": int(self.flagged),
            "true_positives": int(self.true_positives),
            "false_positives": int(self.false_positives),
        }


def calibration_threshold(scores: np.ndarray, contamination: float) -> float:
    """Return the calibration score above which a row is flagged anomalous."""
    if not 0.0 < contamination < 1.0:
        raise ValueError("contamination must be in (0, 1)")
    return float(np.quantile(scores, 1.0 - contamination))


def _precision_recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> tuple[float, float]:
    if k <= 0:
        return 0.0, 0.0
    k = min(k, len(scores))
    top = np.argsort(-scores)[:k]
    flagged = np.zeros_like(y_true)
    flagged[top] = 1
    tp = int((flagged * y_true).sum())
    total_pos = int(y_true.sum())
    precision = tp / k if k else 0.0
    recall = tp / total_pos if total_pos else 0.0
    return float(precision), float(recall)


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Metrics:
    """Compute ranking and threshold metrics for a single window."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if scores.shape[0] != y_true.shape[0]:
        raise ValueError("scores and labels must have the same length")
    if y_true.sum() == 0:
        raise ValueError("evaluation window has no labelled anomalies")
    if len(np.unique(scores)) < 2:
        roc_auc = 0.5
        ap = 0.0
    else:
        roc_auc = float(roc_auc_score(y_true, scores))
        ap = float(average_precision_score(y_true, scores))
    k = int(y_true.sum())
    p_at_k, r_at_k = _precision_recall_at_k(y_true, scores, k)
    flagged = scores > threshold
    tp = int((flagged.astype(int) * y_true).sum())
    flagged_count = int(flagged.sum())
    fp = flagged_count - tp
    return Metrics(
        roc_auc=roc_auc,
        average_precision=ap,
        precision_at_k=p_at_k,
        recall_at_k=r_at_k,
        threshold=threshold,
        flagged=flagged_count,
        true_positives=tp,
        false_positives=fp,
    )
