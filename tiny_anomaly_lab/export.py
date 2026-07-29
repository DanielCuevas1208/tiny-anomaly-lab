"""Write the experiment rows, scores and contributions to CSV.

The lab ships two artifacts next to the report and the model card:

- `scores.csv`: every feature-frame row with its score, flag and per-feature
  contribution columns. Use it to reproduce plots outside the browser.
- `flagged_rows.csv`: the evaluation rows the detector flagged. Each row keeps
  the raw value columns, the score, the dominant feature and its contribution.

Both functions write with Polars and return the path they wrote to. They never
read the evaluation window to pick a threshold; they only record what the
experiment already produced.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl


def _contribution_columns(feature_columns: list[str]) -> list[str]:
    return [f"contrib_{c}" for c in feature_columns]


def export_scores_csv(
    frame: pl.DataFrame,
    scores: list[float],
    flags: list[bool],
    contributions: list[list[float]] | None,
    feature_columns: list[str],
    out_path: str | Path,
) -> Path:
    """Write all rows with score, flag and per-feature contributions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["timestamp", *frame.columns[1:]]
    df = frame.select([c for c in cols if c in frame.columns])
    df = df.with_columns(
        pl.Series("score", scores),
        pl.Series("flagged", [int(b) for b in flags]),
    )
    if contributions is not None and feature_columns:
        columns = {feat: [row[k] for row in contributions] for k, feat in enumerate(feature_columns)}
        for name, feat in zip(
            _contribution_columns(feature_columns), feature_columns, strict=True
        ):
            df = df.with_columns(pl.Series(name, columns[feat]))
    df.write_csv(out_path)
    return out_path


def export_flagged_csv(
    frame: pl.DataFrame,
    scores: list[float],
    flags: list[bool],
    contributions: list[list[float]] | None,
    feature_columns: list[str],
    value_columns: list[str],
    threshold: float,
    out_path: str | Path,
) -> Path:
    """Write the flagged evaluation rows with their dominant contributor.

    The `flags` list is the experiment's evaluation-only flag vector, so
    calibration rows are never exported here even if their score exceeds the
    threshold.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flagged_idx = [i for i, b in enumerate(flags) if b]
    n = len(flagged_idx)
    keep = ["timestamp", *value_columns, "is_anomaly"]

    def _slice(values: list) -> list:
        return [values[i] for i in flagged_idx]

    columns: dict[str, list] = {}
    for c in keep:
        if c in frame.columns:
            columns[c] = _slice(frame[c].to_list())
    columns["score"] = _slice(scores)
    columns["threshold"] = [threshold] * n
    if contributions is not None and feature_columns:
        top_feature: list[str] = []
        top_contribution: list[float] = []
        for i in flagged_idx:
            row = contributions[i]
            j = int(max(range(len(feature_columns)), key=lambda k: abs(row[k])))
            top_feature.append(feature_columns[j])
            top_contribution.append(float(row[j]))
        columns["top_feature"] = top_feature
        columns["top_contribution"] = top_contribution
    if not columns:
        pl.DataFrame().write_csv(out_path)
        return out_path
    df = pl.DataFrame(columns)
    df.write_csv(out_path)
    return out_path
