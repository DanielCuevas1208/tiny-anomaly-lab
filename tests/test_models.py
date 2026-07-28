import numpy as np

from tiny_anomaly_lab.models import REGISTRY, make_detector


def _calibration():
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 1.0, size=(200, 3))


def test_registry_exposes_expected_detectors():
    assert set(REGISTRY) == {"isolation_forest", "zscore_rule"}


def test_isolation_forest_is_deterministic_with_seed():
    X = _calibration()
    a = make_detector("isolation_forest", random_state=42)
    b = make_detector("isolation_forest", random_state=42)
    a.fit(X)
    b.fit(X)
    sa = a.score_samples(X)
    sb = b.score_samples(X)
    assert np.allclose(sa, sb)


def test_isolation_forest_scores_outliers_higher():
    X = _calibration()
    det = make_detector("isolation_forest", random_state=0)
    det.fit(X)
    outlier = np.array([[20.0, 20.0, 20.0]])
    normal = np.array([[0.0, 0.0, 0.0]])
    assert det.score_samples(outlier)[0] > det.score_samples(normal)[0]


def test_zscore_rule_flags_large_components():
    X = _calibration()
    det = make_detector("zscore_rule", random_state=0)
    det.fit(X)
    normal = np.array([[0.0, 0.0, 0.0]])
    extreme = np.array([[0.0, 0.0, 30.0]])
    assert det.score_samples(extreme)[0] > det.score_samples(normal)[0]


def test_unknown_detector_raises():
    import pytest

    with pytest.raises(KeyError):
        make_detector("nope")
