"""Render a self-contained Plotly HTML report from an experiment run.

The report contains two stacked panels:
  - the value series with true anomalies marked;
  - the anomaly score series with flagged evaluation points marked.

Plotly offline writes the file with no external network call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
from plotly import graph_objects as go
from plotly.subplots import make_subplots


@dataclass(frozen=True)
class ReportInput:
    detector_name: str
    frame: pl.DataFrame
    value_columns: list[str]
    scores: list[float]
    flags: list[bool]
    metrics: dict[str, float | int]
    calibration_end: str
    evaluation_start: str
    threshold: float


def _row_axis(note: str) -> list[dict]:
    return [{"text": note, "showarrow": False, "xref": "paper", "yref": "paper"}]


def render_report(data: ReportInput, out_path: str | Path) -> Path:
    """Write a self-contained HTML report and return its path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = data.frame.with_columns(
        pl.Series("score", data.scores),
        pl.Series("flagged", [int(b) for b in data.flags]),
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.62, 0.38],
        subplot_titles=("Sensor values and labelled anomalies", "Anomaly score"),
    )

    for col in data.value_columns:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df[col],
                mode="lines",
                name=col,
                line={"width": 1.4},
            ),
            row=1,
            col=1,
        )

    true_anom = df.filter(pl.col("is_anomaly") == 1)
    for col in data.value_columns:
        fig.add_trace(
            go.Scatter(
                x=true_anom["timestamp"],
                y=true_anom[col],
                mode="markers",
                marker={"color": "crimson", "size": 7, "symbol": "x"},
                name=f"{col} (true anomaly)",
                showlegend=col == data.value_columns[0],
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["score"],
            mode="lines",
            name="anomaly score",
            line={"color": "steelblue", "width": 1.4},
        ),
        row=2,
        col=1,
    )
    flagged = df.filter(pl.col("flagged") == 1)
    fig.add_trace(
        go.Scatter(
            x=flagged["timestamp"],
            y=flagged["score"],
            mode="markers",
            marker={"color": "darkorange", "size": 8, "symbol": "circle"},
            name="flagged point",
        ),
        row=2,
        col=1,
    )
    if data.threshold is not None:
        fig.add_hline(
            y=float(data.threshold),
            line={"color": "darkorange", "dash": "dash", "width": 1},
            row=2,
            col=1,
            annotation_text="threshold",
            annotation_position="top left",
        )
    if data.calibration_end and data.evaluation_start:
        fig.add_vrect(
            x0=data.calibration_end,
            x1=data.evaluation_start,
            fillcolor="lightgray",
            opacity=0.25,
            line_width=0,
            annotation_text="split",
            annotation_position="top left",
        )

    metric_text = "  ".join(f"{k}={v}" for k, v in data.metrics.items())
    fig.update_layout(
        title=f"Tiny Anomaly Lab report - {data.detector_name}",
        height=720,
        template="simple_white",
        legend={"orientation": "h", "y": -0.18},
        annotations=[
            *fig.layout.annotations,
            *(
                [
                    {
                        "text": metric_text,
                        "showarrow": False,
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.0,
                        "y": 1.06,
                        "font": {"size": 11},
                    }
                ]
            ),
        ],
    )
    fig.update_xaxes(matches="x")
    html = fig.to_html(
        full_html=True,
        include_plotlyjs="cdn",
        config={"displaylogo": False, "responsive": True},
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
