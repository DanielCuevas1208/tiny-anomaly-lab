from datetime import datetime, timedelta

import polars as pl

from tiny_anomaly_lab.export import export_flagged_csv, export_scores_csv


def _frame(n: int = 6) -> pl.DataFrame:
    ts = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "temperature": [10.0, 10.1, 50.0, 10.0, 10.1, 10.0],
            "pressure": [1.0] * n,
            "is_anomaly": [0, 0, 1, 0, 0, 0],
            "temperature_resid": [0.0, 0.1, 40.0, 0.0, 0.1, 0.0],
            "pressure_resid": [0.0] * n,
        }
    )


def test_export_scores_csv_writes_all_rows_with_contributions(tmp_path):
    frame = _frame()
    feat_cols = ["temperature_resid", "pressure_resid"]
    scores = [0.1, 0.1, 0.9, 0.1, 0.1, 0.1]
    flags = [s > 0.5 for s in scores]
    contributions = [
        [0.1, 0.0],
        [0.1, 0.0],
        [40.0, 0.0],
        [0.1, 0.0],
        [0.1, 0.0],
        [0.1, 0.0],
    ]
    out = tmp_path / "scores.csv"
    path = export_scores_csv(frame, scores, flags, contributions, feat_cols, out)
    assert path == out
    written = pl.read_csv(out)
    assert written.height == frame.height
    assert set(written.columns) >= {
        "timestamp",
        "temperature",
        "is_anomaly",
        "score",
        "flagged",
        "contrib_temperature_resid",
        "contrib_pressure_resid",
    }
    assert written["score"].to_list() == scores
    assert written["flagged"].to_list() == [int(b) for b in flags]


def test_export_scores_csv_omits_contribution_columns_when_none(tmp_path):
    frame = _frame()
    scores = [0.1] * frame.height
    flags = [False] * frame.height
    out = tmp_path / "scores.csv"
    export_scores_csv(frame, scores, flags, None, [], out)
    written = pl.read_csv(out)
    assert "contrib_temperature_resid" not in written.columns


def test_export_flagged_csv_writes_only_flagged_rows(tmp_path):
    frame = _frame()
    feat_cols = ["temperature_resid", "pressure_resid"]
    scores = [0.1, 0.1, 0.9, 0.1, 0.1, 0.1]
    flags = [False, False, True, False, False, False]
    contributions = [
        [0.1, 0.0],
        [0.1, 0.0],
        [40.0, 1.0],
        [0.1, 0.0],
        [0.1, 0.0],
        [0.1, 0.0],
    ]
    out = tmp_path / "flagged_rows.csv"
    path = export_flagged_csv(
        frame, scores, flags, contributions, feat_cols, ["temperature", "pressure"], 0.5, out
    )
    assert path == out
    written = pl.read_csv(out)
    assert written.height == 1
    assert written["temperature"].to_list() == [50.0]
    assert written["top_feature"].to_list() == ["temperature_resid"]
    assert written["top_contribution"].to_list() == [40.0]


def test_export_flagged_csv_ignores_high_score_when_not_flagged(tmp_path):
    """A calibration row whose score exceeds the threshold is not exported."""
    frame = _frame()
    scores = [0.9, 0.1, 0.9, 0.1, 0.1, 0.1]
    flags = [False, False, True, False, False, False]
    out = tmp_path / "flagged_rows.csv"
    export_flagged_csv(
        frame, scores, flags, None, [], ["temperature", "pressure"], 0.5, out
    )
    written = pl.read_csv(out)
    assert written.height == 1
    assert written["temperature"].to_list() == [50.0]


def test_export_flagged_csv_empty_when_nothing_flagged(tmp_path):
    frame = _frame()
    scores = [0.1] * frame.height
    flags = [False] * frame.height
    out = tmp_path / "flagged_rows.csv"
    export_flagged_csv(
        frame, scores, flags, None, [], ["temperature", "pressure"], 0.5, out
    )
    written = pl.read_csv(out)
    assert written.height == 0
