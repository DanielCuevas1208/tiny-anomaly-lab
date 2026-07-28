"""Build a small, deterministic synthetic time-series dataset for the lab.

The data models two noisy sensor channels sampled hourly across 14 days.
Engineers injected four kinds of anomalies so that labels stay known.

Run this script to regenerate `tiny_anomaly_lab/data/sensor_sample.csv`
from a fixed seed. The committed CSV is the source of truth for tests.

Usage:
    python scripts/build_dataset.py
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

SEED = 20240501
OUT = Path(__file__).resolve().parent.parent / "tiny_anomaly_lab" / "data" / "sensor_sample.csv"
N_HOURS = 24 * 14  # 14 days, hourly


def _base_signal(rng: np.random.Generator, n: int) -> np.ndarray:
    t = np.arange(n, dtype=float)
    daily = 4.0 * np.sin(2 * np.pi * t / 24.0)
    slow = 1.5 * np.sin(2 * np.pi * t / (24 * 7))
    noise = rng.normal(0.0, 0.5, size=n)
    return 20.0 + daily + slow + noise


def build(seed: int = SEED) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = N_HOURS
    t = np.arange(n, dtype=float)

    temperature = _base_signal(rng, n)
    pressure = 101.0 + 0.6 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0.0, 0.2, size=n)

    is_anomaly = np.zeros(n, dtype=int)
    reason = np.array(["" for _ in range(n)], dtype=object)

    # 1. Isolated positive spike.
    idx = 53
    temperature[idx] += 9.0
    pressure[idx] -= 4.0
    is_anomaly[idx] = 1
    reason[idx] = "spike"

    # 2. Sustained level shift for six hours.
    span = slice(140, 146)
    temperature[span] += 5.0
    pressure[span] += 2.5
    is_anomaly[span] = 1
    reason[span] = "level_shift"

    # 3. Flatline (stuck sensor) for four hours.
    span = slice(210, 214)
    temperature[span] = np.take(temperature, 209)
    pressure[span] = np.take(pressure, 209)
    is_anomaly[span] = 1
    reason[span] = "flatline"

    # 4. Variance burst: a few neighbours with doubled noise.
    span = np.array([260, 261, 262, 263, 264, 265])
    temperature[span] += rng.normal(0.0, 2.5, size=len(span))
    pressure[span] += rng.normal(0.0, 1.0, size=len(span))
    is_anomaly[span] = 1
    reason[span] = "variance_burst"

    ts = [datetime(2024, 5, 1) + timedelta(hours=int(i)) for i in range(n)]
    return pl.DataFrame(
        {
            "timestamp": ts,
            "temperature": np.round(temperature, 4),
            "pressure": np.round(pressure, 4),
            "is_anomaly": is_anomaly,
            "anomaly_reason": reason,
        }
    ).with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S"))


def main() -> None:
    df = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(OUT)
    n = df.height
    n_anom = int(df["is_anomaly"].sum())
    print(f"wrote {OUT} ({n} rows, {n_anom} anomalies labeled)")


if __name__ == "__main__":
    main()
