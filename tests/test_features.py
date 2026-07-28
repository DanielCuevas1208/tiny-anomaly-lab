from datetime import datetime, timedelta

import polars as pl
import pytest

from tiny_anomaly_lab.features import FeatureSpec, build_features, feature_columns


def _frame():
    # 30 rows: a constant baseline, then one large spike at row 25.
    base = [10.0] * 30
    base[25] = 50.0
    ts = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(30)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "temperature": base,
            "pressure": [1.0] * 30,
            "is_anomaly": [1 if i == 25 else 0 for i in range(30)],
        }
    )


def test_feature_spec_validates():
    with pytest.raises(ValueError):
        FeatureSpec(window=1)
    with pytest.raises(ValueError):
        FeatureSpec(lags=(0,))


def test_build_features_drops_rows_without_history():
    df = _frame()
    spec = FeatureSpec(window=6, lags=(1, 24))
    feats = build_features(df, ["temperature", "pressure"], spec)
    # lag 24 forces 24 history rows to be dropped.
    assert feats.height == 30 - 24
    assert feats.height == 6


def test_features_are_causal_around_the_spike():
    df = _frame()
    spec = FeatureSpec(window=6, lags=(1,))
    feats = build_features(df, ["temperature"], spec)
    # The spike sits at original row 25, i.e. features row 25 - 5 = 20.
    spike_features_row = 25 - (30 - feats.height)
    # The residual uses only past values, so the spike lands in the residual,
    # while the rolling *past* mean comes from the constant baseline.
    resid = feats["temperature_resid"].to_list()
    assert resid[spike_features_row] > 30.0
    # Rows after the spike should not be flagged as extreme by the residual,
    # because the past mean includes the spike only after it has occurred.
    assert resid[spike_features_row + 1] < 0.5


def test_feature_columns_excludes_raw_inputs():
    df = _frame()
    spec = FeatureSpec(window=4, lags=(1,))
    feats = build_features(df, ["temperature"], spec)
    cols = feature_columns(feats, ["temperature"])
    assert "temperature" not in cols
    assert "temperature_resid" in cols
    assert "temperature_lag_1" in cols


def test_build_features_rejects_empty_inputs():
    empty = pl.DataFrame(
        {
            "timestamp": [],
            "temperature": [],
            "is_anomaly": [],
        }
    )
    with pytest.raises(ValueError):
        build_features(empty, ["temperature"], FeatureSpec())


def test_build_features_rejects_empty_value_columns():
    with pytest.raises(ValueError):
        build_features(_frame(), [], FeatureSpec())
