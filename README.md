# Tiny Anomaly Lab

An explainable anomaly-detection workbench for small time-series datasets.

It runs one leakage-safe experiment on bundled data and writes a reproducible
interactive report. The lab shows feature pipelines, evaluation without leakage,
model cards and interactive visualization.

## Scope

The lab targets a few hundred rows with a timestamp, two sensor channels and a
known anomaly label. It is a teaching and review tool. It is not a production
control system.

## Stack

- Polars reads and shapes the data.
- scikit-learn trains the detectors and the scaler.
- Plotly renders a self-contained HTML report.

The project uses only established, open-source dependencies. No paid service,
secret or network call is needed for the demo or for the tests.

## Architecture

| Module | Task |
| --- | --- |
| `data.py` | Loads the bundled CSV and validates the schema. |
| `features.py` | Builds causal rolling and lag features. |
| `split.py` | Splits the feature frame by time only. |
| `models.py` | Holds the detector registry and the scorers. |
| `evaluate.py` | Computes ranking and threshold metrics. |
| `model_card.py` | Renders a Markdown model card. |
| `report.py` | Writes a self-contained Plotly HTML report. |
| `experiment.py` | Runs one experiment from start to finish. |
| `__main__.py` | Exposes the command line interface. |

The experiment pulls these modules into one pipeline. The data step loads the
CSV. The feature step adds causal rows. The split step cuts by time. The model
step fits the detector. The evaluate step scores and flags rows. The report step
writes the artifacts.

## Leakage-safety model

The detector is fit on the calibration window only. The scaler is fit on the
calibration window only. The threshold comes from calibration scores, not from
evaluation labels. All features use past and current rows only.

Each feature at row `t` uses values at rows strictly before `t` or equal to `t`.
Rolling means and standard deviations run on a shifted series, so a score at
`t` could have been produced live at time `t`.

The calibration window may carry labelled anomalies. By default the lab drops
those rows before it fits the detector. This step uses training-time labels
only. It never reads the evaluation window.

## Install

Use a virtual environment.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS and Linux
source .venv/bin/activate
pip install -e ".[dev]"
```

Pin a set of dependencies when you need one.

```bash
pip freeze > requirements.txt
```

## Quick start

Run the built-in experiment.

```bash
tiny-anomaly-lab --output output
```

Or call the package as a module.

```bash
python -m tiny_anomaly_lab --output output
```

The command writes `output/report.html` and `output/model_card.md`. Open the
report in a web browser. No server and no network are needed.

## Detectors

Two detectors ship with the lab.

- `isolation_forest` wraps the scikit-learn Isolation Forest.
- `zscore_rule` scores the largest standardised residual.

Pick the detector with a flag.

```bash
tiny-anomaly-lab --detector zscore_rule --output output
```

## Configuration

| Flag | Default | Meaning |
| --- | --- | --- |
| `--detector` | `isolation_forest` | Detector name. |
| `--calibration-fraction` | `0.5` | Share of rows used for calibration. |
| `--contamination` | `0.05` | Expected anomaly share. |
| `--window` | `6` | Rolling window in hours. |
| `--lags` | `1 24` | Lag offsets in hours. |
| `--random-state` | `7` | Seed for the detector. |
| `--source-csv` | builtin | Optional CSV path. |
| `--output` | `output` | Directory for the artifacts. |

## Bundled data

The file `tiny_anomaly_lab/data/sensor_sample.csv` holds 336 hourly rows. It
spans 14 days of synthetic sensor data. It injects four anomaly types: an
isolated spike, a six-hour level shift, a four-hour flatline and a variance
burst. Seventeen rows carry the anomaly label.

Regenerate the file with a fixed seed.

```bash
python scripts/build_dataset.py
```

## Sample output

This output comes from the default run on the bundled data.

```text
Detector: isolation_forest
ROC AUC: 0.7082  Average precision: 0.3970
Flagged 9 rows in evaluation (TP=3, FP=6).
Report: output\report.html
Model card: output\model_card.md
```

This output comes from the z-score rule run.

```text
Detector: zscore_rule
ROC AUC: 0.7151  Average precision: 0.5175
Flagged 4 rows in evaluation (TP=3, FP=1).
```

A committed sample lives under `examples/sample_run/`. Open
`examples/sample_run/report.html` to view the interactive figure.

The model card records the detector, the data windows, the leakage controls, the
metrics, the intended use and the limitations.

## Tests

Run the deterministic test suite.

```bash
python -m pytest -q
```

Run the linter.

```bash
ruff check .
```

The suite covers data loading, causal features, the split, the metrics, the
detectors, the experiment, the model card and the report.

## Limitations

The bundled dataset is synthetic and small. Results are illustrative. Isolation
Forest scores shift when the random state or the scikit-learn version changes.
Causal rolling features lag true change points by the window length. The
detector assumes the calibration window is close to normal operation.

## Project layout

```text
tiny_anomaly_lab/      Source package.
  data/                Bundled CSV.
tests/                 Deterministic test suite.
scripts/               Dataset builder.
examples/              Committed sample artifacts.
.github/workflows/     Continuous integration.
```

## Roadmap

Later releases stay independent of this one.

- Add a multivariate detector beside the two current scorers.
- Add a stream evaluation that replays rows one at a time.
- Add local feature contribution for the z-score rule.
- Add CSV export of the flagged rows and the scores.
- Add a container image for a fully reproducible run.

## License

MIT.