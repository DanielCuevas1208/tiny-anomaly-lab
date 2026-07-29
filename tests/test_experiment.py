import numpy as np
import pytest

from tiny_anomaly_lab.experiment import ExperimentConfig, run_experiment


def test_run_experiment_default_data_is_deterministic():
    cfg = ExperimentConfig()
    r1 = run_experiment(cfg)
    r2 = run_experiment(cfg)
    assert r1.scores == r2.scores
    assert r1.metrics.as_dict() == r2.metrics.as_dict()


def test_run_experiment_metrics_in_range():
    r = run_experiment(ExperimentConfig())
    assert 0.0 <= r.metrics.roc_auc <= 1.0
    assert 0.0 <= r.metrics.average_precision <= 1.0
    assert 0 <= r.metrics.true_positives <= r.metrics.flagged


def test_run_experiment_flags_align_with_scores():
    cfg = ExperimentConfig()
    r = run_experiment(cfg)
    feats = r.feature_frame
    assert len(r.scores) == feats.height
    assert len(r.flags) == feats.height
    cut = r.calibration_size
    threshold = r.threshold
    # Calibration rows are never flagged by design.
    for i in range(cut):
        assert r.flags[i] is False
    # Evaluation rows are flagged exactly when the score exceeds the threshold.
    for i in range(cut, feats.height):
        assert r.flags[i] == (r.scores[i] > threshold)


def test_run_experiment_writes_artifacts(tmp_path):
    out = tmp_path / "artifacts"
    r = run_experiment(ExperimentConfig(), output_dir=out)
    assert r.report_path is not None and r.report_path.exists()
    assert r.card_path is not None and r.card_path.exists()
    assert r.scores_csv_path is not None and r.scores_csv_path.exists()
    assert r.flagged_csv_path is not None and r.flagged_csv_path.exists()
    html = r.report_path.read_text(encoding="utf-8")
    assert "Tiny Anomaly Lab report" in html
    card = r.card_path.read_text(encoding="utf-8")
    assert "Model card" in card
    assert "Leakage controls" in card
    assert "Local feature contribution" in card


def test_run_experiment_contributions_align_to_features():
    cfg = ExperimentConfig()
    r = run_experiment(cfg)
    assert r.contributions is not None
    assert len(r.contributions) == r.feature_frame.height
    assert all(len(row) == len(r.feature_columns) for row in r.contributions)


def test_run_experiment_mahalanobis_is_deterministic():
    cfg = ExperimentConfig(detector="mahalanobis")
    a = run_experiment(cfg)
    b = run_experiment(cfg)
    assert a.scores == b.scores
    assert a.metrics.as_dict() == b.metrics.as_dict()


def test_run_experiment_rejects_bad_fraction():
    with pytest.raises(ValueError):
        ExperimentConfig(calibration_fraction=0.95)


def test_run_experiment_rejects_unknown_detector():
    with pytest.raises(KeyError):
        run_experiment(ExperimentConfig(detector="bogus"))


def test_run_experiment_e2e_features_align_to_labels():
    r = run_experiment(ExperimentConfig())
    feats = r.feature_frame
    n = feats.height
    assert n > 0
    assert set(feats.columns) >= {"timestamp", "is_anomaly"}
    arr = np.array(r.scores)
    assert np.isfinite(arr).all()
    assert arr.shape[0] == n
