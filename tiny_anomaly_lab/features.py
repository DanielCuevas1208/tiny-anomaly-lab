"""Build causal, leakage-safe features from time-series columns.

Every feature at index `t` uses only observations at timestamps strictly before
`t` (rolling statistics are computed on a shifted series) or equal to `t`. The
feature builder never reads future rows, so scores produced at `t` could have
been produced online.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

LABEL_COLUMNS = {"is_anomaly", "anomaly_reason"}


@dataclass(frozen=True)
class FeatureSpec:
    """Configuration for a causal feature pipeline."""

    window: int = 6
    lags: tuple[int, ...] = (1, 24)

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("window must be at least 2")
        if any(lag < 1 for lag in self.lags):
            raise ValueError("lags must be positive integers")


def build_features(
    df: pl.DataFrame,
    value_columns: list[str],
    spec: FeatureSpec,
) -> pl.DataFrame:
    """Return a frame of causal features aligned to `df` by row order.

    Output columns:
      - `<col>_resid`: value minus trailing mean of past window
      - `<col>_z`: residual divided by trailing std of past window
      - `<col>_lag_<l>`: shifted value
    Rows without enough history are dropped.
    """
    if df.height == 0:
        raise ValueError("cannot build features from an empty frame")
    if not value_columns:
        raise ValueError("value_columns is empty")

    exprs: list[pl.Expr] = []
    keep: list[pl.Expr] = [pl.col("timestamp")]
    for c in value_columns:
        keep.append(pl.col(c))
        past_mean = pl.col(c).shift(1).rolling_mean(window_size=spec.window)
        past_std = pl.col(c).shift(1).rolling_std(window_size=spec.window)
        resid = pl.col(c) - past_mean
        exprs.append(resid.alias(f"{c}_resid"))
        exprs.append(
            pl.when(past_std > 0).then(resid / past_std).otherwise(0.0).alias(f"{c}_z")
        )
        for lag in spec.lags:
            exprs.append(pl.col(c).shift(lag).alias(f"{c}_lag_{lag}"))

    out = df.with_columns(exprs)
    feature_cols = [c for c in out.columns if c not in ("timestamp", *value_columns, *LABEL_COLUMNS)]
    out = out.with_row_index("_idx").drop_nulls(subset=feature_cols).drop("_idx")
    out = out.select(["timestamp", *value_columns, *LABEL_COLUMNS.intersection(out.columns), *feature_cols])
    return out


def feature_columns(df: pl.DataFrame, value_columns: list[str]) -> list[str]:
    """Return derived feature column names from a features frame."""
    exclude = {"timestamp", *value_columns, *LABEL_COLUMNS}
    return [c for c in df.columns if c not in exclude]
