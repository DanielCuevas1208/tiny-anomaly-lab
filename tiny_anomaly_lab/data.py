"""Load the bundled sample dataset and helpers for custom CSVs."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import polars as pl

BUNDLED_FILE = "sensor_sample.csv"
REQUIRED_COLUMNS = {"timestamp", "temperature", "pressure", "is_anomaly"}
VALUE_COLUMNS = ["temperature", "pressure"]


def bundled_path() -> Path:
    """Return the path to the CSV shipped inside the package."""
    res = resources.files("tiny_anomaly_lab").joinpath("data", BUNDLED_FILE)
    return Path(str(res))


def load_bundled() -> pl.DataFrame:
    """Load the bundled sample dataset as a Polars frame."""
    return load_csv(bundled_path())


def load_csv(path: str | Path) -> pl.DataFrame:
    """Load a CSV and validate the schema the lab expects.

    The CSV must contain `timestamp`, two value columns and `is_anomaly`.
    Rows are ordered by timestamp and a copy is returned.
    """
    df = pl.read_csv(path, try_parse_dates=True)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df.sort("timestamp").with_row_index(name="_row", offset=0)
    df = df.drop("_row")
    return df.select(
        [
            "timestamp",
            *[c for c in VALUE_COLUMNS if c in df.columns],
            "is_anomaly",
            *([c for c in df.columns if c not in REQUIRED_COLUMNS and c != "anomaly_reason"]),
        ]
    )


def value_columns(df: pl.DataFrame) -> list[str]:
    """Return the numeric value columns used for modelling."""
    return [c for c in VALUE_COLUMNS if c in df.columns]
