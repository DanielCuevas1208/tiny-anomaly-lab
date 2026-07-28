import numpy as np
import pytest

from tiny_anomaly_lab.evaluate import calibration_threshold, evaluate


def test_calibration_threshold_matches_quantile():
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    # contamination 0.2 -> keep below 80th percentile of normal scores.
    assert calibration_threshold(scores, 0.2) == pytest.approx(3.2)


def test_calibration_threshold_rejects_extremes():
    with pytest.raises(ValueError):
        calibration_threshold(np.array([1.0, 2.0]), 0.0)
    with pytest.raises(ValueError):
        calibration_threshold(np.array([1.0, 2.0]), 1.0)


def test_evaluate_metrics_known_arrays():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
    threshold = 0.5
    m = evaluate(y, scores, threshold)
    assert m.roc_auc == 1.0
    assert m.average_precision == 1.0
    assert m.flagged == 2
    assert m.true_positives == 2
    assert m.false_positives == 0
    # precision@k with k=2 positives, top-2 are both positives.
    assert m.precision_at_k == 1.0
    assert m.recall_at_k == 1.0


def test_evaluate_threshold_misclassification():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.9, 1.0])
    m = evaluate(y, scores, threshold=0.5)
    # One negative outranks one positive, so ranking is not perfect.
    assert m.true_positives == 1
    assert m.false_positives == 1
    assert m.roc_auc == 0.75
    assert m.precision_at_k == 0.5
    assert m.recall_at_k == 0.5


def test_evaluate_requires_anomalies():
    with pytest.raises(ValueError):
        evaluate(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]), 0.2)


def test_evaluate_length_mismatch():
    with pytest.raises(ValueError):
        evaluate(np.array([0, 1]), np.array([0.1]), 0.2)


def test_evaluate_constant_scores_fall_back_to_chance():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    m = evaluate(y, scores, 0.6)
    assert m.roc_auc == 0.5
    assert m.average_precision == 0.0
