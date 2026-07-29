# Model card: mahalanobis

Generated: 2026-07-29 UTC.

## Overview

Use this card to reproduce a leakage-safe anomaly experiment on small time-series datasets. Treat the output as a teaching and review artifact, not as a production control.

## Identity

| Field | Value |
| --- | --- |
| Detector | mahalanobis |
| Random state | 7 |
| Rolling window (hours) | 6 |
| Lags (hours) | 1, 24 |
| Contamination | 0.05 |
| Threshold source | calibration quantile |
| Calibration anomalies dropped | True |

## Data windows

| Field | Value |
| --- | --- |
| Calibration rows | 156 |
| Calibration start | 2024-05-02 00:00:00 |
| Calibration end | 2024-05-08 11:00:00 |
| Evaluation rows | 156 |
| Evaluation start | 2024-05-08 12:00:00 |
| Evaluation end | 2024-05-14 23:00:00 |
| Evaluation anomalies | 10 |

## Features

Derived features (8): temperature_resid, temperature_z, temperature_lag_1, temperature_lag_24, pressure_resid, pressure_z, pressure_lag_1, pressure_lag_24.

## Leakage controls

- The detector is fit on the calibration window only.
- The scaler is fit on the calibration window only.
- The threshold comes from calibration scores, not evaluation labels.
- All features use past and current rows only; future rows are never read.

## Metrics (evaluation window)

| Field | Value |
| --- | --- |
| roc_auc | 0.6938 |
| average_precision | 0.4756 |
| precision_at_k | 0.5 |
| recall_at_k | 0.5 |
| threshold | 3.919082 |
| flagged | 6 |
| true_positives | 3 |
| false_positives | 3 |

## Local feature contribution

Per-feature contribution equals deviation times precision-weighted deviation. Row contributions sum to the squared Mahalanobis distance. Negative values show features that offset the distance through correlation.

## Intended use

Use this card to reproduce a leakage-safe anomaly experiment on small time-series datasets. Treat the output as a teaching and review artifact, not as a production control.

## Limitations

- The bundled dataset is synthetic and small; results are illustrative.
- Isolation Forest scores shift when the random state or scikit-learn version changes.
- Causal rolling features lag true change points by the window length.
- The detector assumes the calibration window is close to normal operation.
- Mahalanobis contributions are signed; correlated features can offset each other.
