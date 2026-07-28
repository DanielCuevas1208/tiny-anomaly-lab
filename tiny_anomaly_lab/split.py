"""Leakage-safe chronological splitting of a feature frame.

A split is a pair of row-index ranges. The calibration window is the first rows
(early time). The evaluation window is the later rows. Statistics for scalers
and threshold search are learned from the calibration window only.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Split:
    """Row slices that mark calibration and evaluation windows."""

    calibration: pl.DataFrame
    evaluation: pl.DataFrame

    def sizes(self) -> tuple[int, int]:
        return self.calibration.height, self.evaluation.height


def temporal_split(df: pl.DataFrame, calibration_fraction: float) -> Split:
    """Split a feature frame chronologically by a fraction in [0.1, 0.9]."""
    if not 0.1 <= calibration_fraction <= 0.9:
        raise ValueError("calibration_fraction must be between 0.1 and 0.9")
    n = df.height
    cut = int(round(n * calibration_fraction))
    if cut < 1 or cut > n - 1:
        raise ValueError("split produced an empty partition; choose another fraction")
    return Split(calibration=df.slice(0, cut), evaluation=df.slice(cut, n - cut))
