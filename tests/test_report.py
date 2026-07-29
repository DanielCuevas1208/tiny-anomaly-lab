from datetime import datetime

import polars as pl

from tiny_anomaly_lab.report import ReportInput, render_report


def _input():
    df = pl.DataFrame(
        {
            "timestamp": [datetime(2024, 1, 1, h) for h in range(10)],
            "temperature": [10.0, 10.1, 10.2, 50.0, 10.1, 10.0, 10.0, 10.0, 9.9, 10.0],
            "pressure": [1.0] * 10,
            "is_anomaly": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        }
    )
    scores = [0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    flags = [f > 0.5 for f in scores]
    return ReportInput(
        detector_name="isolation_forest",
        frame=df,
        value_columns=["temperature", "pressure"],
        scores=scores,
        flags=flags,
        metrics={"roc_auc": 1.0, "flagged": 1},
        calibration_end="2024-01-01T04:00:00",
        evaluation_start="2024-01-01T05:00:00",
        threshold=0.5,
    )


def _input_with_contributions():
    base = _input()
    feats = ["temperature_resid", "pressure_resid"]
    contributions = [[0.0, 0.0]] * 10
    contributions[3] = [40.0, 0.5]
    return base, feats, contributions


def test_render_report_writes_self_contained_html(tmp_path):
    out = tmp_path / "report.html"
    path = render_report(_input(), out)
    assert path == out
    assert path.exists()
    html = path.read_text(encoding="utf-8")
    assert "plotly" in html.lower()
    assert "Tiny Anomaly Lab report" in html


def test_render_report_creates_parent_directory(tmp_path):
    out = tmp_path / "nested" / "deep" / "report.html"
    render_report(_input(), out)
    assert out.exists()


def test_render_report_omits_contribution_panel_for_isolation_forest(tmp_path):
    out = tmp_path / "report.html"
    render_report(_input(), out)
    html = out.read_text(encoding="utf-8")
    assert "Mean abs. contribution" not in html


def test_render_report_adds_contribution_panel_when_available(tmp_path):
    base, feats, contributions = _input_with_contributions()
    out = tmp_path / "report.html"
    render_report(
        base.__class__(
            **{**base.__dict__, "feature_columns": feats, "contributions": contributions}
        ),
        out,
    )
    html = out.read_text(encoding="utf-8")
    assert "Mean abs. contribution" in html
    assert "temperature_resid" in html
