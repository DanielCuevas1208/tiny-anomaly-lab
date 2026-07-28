from datetime import datetime, timedelta

import polars as pl
import pytest

from tiny_anomaly_lab.split import temporal_split


def _frame(n: int) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "value": [float(i) for i in range(n)],
            "is_anomaly": [0] * n,
        }
    )


def test_split_sizes_sum_to_total():
    df = _frame(100)
    split = temporal_split(df, 0.5)
    assert split.sizes() == (50, 50)
    assert split.calibration["value"][-1] < split.evaluation["value"][0]


def test_split_uses_chronological_order():
    df = _frame(100)
    split = temporal_split(df, 0.3)
    assert split.calibration.height == 30
    assert split.evaluation.height == 70


def test_split_rejects_bad_fractions():
    df = _frame(100)
    for bad in (0.0, 0.09, 0.91, 1.0):
        with pytest.raises(ValueError):
            temporal_split(df, bad)


def test_split_rejects_empty_partitions():
    df = _frame(1)
    with pytest.raises(ValueError):
        temporal_split(df, 0.5)
