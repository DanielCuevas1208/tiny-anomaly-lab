"""Orchestrate a leakage-safe anomaly experiment end to end.

The experiment:
  1. loads the bundled dataset (or a supplied CSV);
  2. builds leakage-safe causal features;
  3. splits the feature frame chronologically;
  4. fits the chosen detector on the calibration window only;
  5. scores every row and derives a threshold from calibration scores;
  6. evaluates ranking and threshold metrics on the evaluation window;
  7. writes a model card (Markdown) and a self-contained HTML report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from tiny_anomaly_lab.data import load_bundled, load_csv
from tiny_anomaly_lab.data import value_columns as _value_cols
from tiny_anomaly_lab.evaluate import Metrics, calibration_threshold, evaluate
from tiny_anomaly_lab.export import export_flagged_csv, export_scores_csv
from tiny_anomaly_lab.features import FeatureSpec, build_features, feature_columns
from tiny_anomaly_lab.model_card import CardInput, render_card
from tiny_anomaly_lab.models import make_detector
from tiny_anomaly_lab.report import ReportInput, render_report
from tiny_anomaly_lab.split import temporal_split


@dataclass(frozen=True)
class ExperimentConfig:
    """All knobs for a deterministic, leakage-safe experiment."""

    detector: str = "isolation_forest"
    calibration_fraction: float = 0.5
    contamination: float = 0.05
    window: int = 6
    lags: tuple[int, ...] = (1, 24)
    random_state: int = 7
    source_csv: str | None = None
    detector_n_estimators: int = 120
    drop_calibration_anomalies: bool = True

    def __post_init__(self) -> None:
        if self.calibration_fraction < 0.1 or self.calibration_fraction > 0.9:
            raise ValueError("calibration_fraction must be in [0.1, 0.9]")
        if not 0.0 < self.contamination < 1.0:
            raise ValueError("contamination must be in (0, 1)")


@dataclass
class ExperimentResult:
    metrics: Metrics
    feature_frame: pl.DataFrame
    scores: list[float]
    flags: list[bool]
    calibration_size: int
    threshold: float
    card: str
    feature_columns: list[str]
    contributions: list[list[float]] | None = None
    report_path: Path | None = None
    card_path: Path | None = None
    scores_csv_path: Path | None = None
    flagged_csv_path: Path | None = None


def _timestamps(frame: pl.DataFrame, start: int, end: int) -> tuple[str, str]:
    ts = frame["timestamp"]
    return str(ts[start]), str(ts[end - 1])


def run_experiment(
    config: ExperimentConfig,
    output_dir: str | Path | None = None,
) -> ExperimentResult:
    """Run a single experiment and optionally persist its artifacts."""
    raw = load_csv(config.source_csv) if config.source_csv else load_bundled()
    vals = _value_cols(raw)
    spec = FeatureSpec(window=config.window, lags=config.lags)
    feats = build_features(raw, vals, spec)

    split = temporal_split(feats, config.calibration_fraction)
    cut = split.calibration.height
    feat_cols = feature_columns(feats, vals)
    X = feats.select(feat_cols).to_numpy()
    y = feats["is_anomaly"].to_numpy()

    detector = make_detector(config.detector, random_state=config.random_state)
    if hasattr(detector, "n_estimators"):
        detector.n_estimators = config.detector_n_estimators

    cal_X = X[:cut]
    cal_y = y[:cut]
    if config.drop_calibration_anomalies and cal_y.sum() > 0:
        normal_mask = cal_y == 0
        detector.fit(cal_X[normal_mask])
        threshold_scores = detector.score_samples(cal_X[normal_mask])
    else:
        detector.fit(cal_X)
        threshold_scores = detector.score_samples(cal_X)
    scores_all = detector.score_samples(X)

    threshold = calibration_threshold(threshold_scores, config.contamination)
    y_eval = y[cut:]
    if int(y_eval.sum()) == 0:
        raise ValueError(
            "the evaluation window contains no labelled anomalies; "
            "increase the dataset or lower calibration_fraction"
        )
    metrics = evaluate(y_eval, scores_all[cut:], threshold)

    contrib_all = detector.explain_samples(X)

    flags = [False] * feats.height
    for i in range(cut, feats.height):
        flags[i] = bool(scores_all[i] > threshold)

    cal_start, cal_end = _timestamps(feats, 0, cut)
    eval_start, eval_end = _timestamps(feats, cut, feats.height)
    card_input = CardInput(
        detector_name=config.detector,
        feature_columns=feat_cols,
        calibration_start=cal_start,
        calibration_end=cal_end,
        evaluation_start=eval_start,
        evaluation_end=eval_end,
        n_calibration=cut,
        n_evaluation=feats.height - cut,
        n_evaluation_anomalies=int(y_eval.sum()),
        metrics=metrics.as_dict(),
        random_state=config.random_state,
        window=config.window,
        lags=config.lags,
        contamination=config.contamination,
        threshold_source="calibration quantile",
        calibration_anomalies_dropped=config.drop_calibration_anomalies,
    )
    card = render_card(card_input)

    report_path = None
    card_path = None
    scores_csv_path = None
    flagged_csv_path = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        card_path = out / "model_card.md"
        card_path.write_text(card, encoding="utf-8")
        report_input = ReportInput(
            detector_name=config.detector,
            frame=feats.select(["timestamp", *vals, "is_anomaly"]),
            value_columns=vals,
            scores=scores_all.tolist(),
            flags=flags,
            metrics=metrics.as_dict(),
            calibration_end=cal_end,
            evaluation_start=eval_start,
            threshold=threshold,
            feature_columns=feat_cols,
            contributions=contrib_all.tolist(),
        )
        report_path = render_report(report_input, out / "report.html")
        scores_csv_path = export_scores_csv(
            feats,
            scores_all.tolist(),
            flags,
            contrib_all.tolist(),
            feat_cols,
            out / "scores.csv",
        )
        flagged_csv_path = export_flagged_csv(
            feats,
            scores_all.tolist(),
            flags,
            contrib_all.tolist(),
            feat_cols,
            vals,
            threshold,
            out / "flagged_rows.csv",
        )

    return ExperimentResult(
        metrics=metrics,
        feature_frame=feats,
        scores=scores_all.tolist(),
        flags=flags,
        calibration_size=cut,
        threshold=threshold,
        card=card,
        feature_columns=feat_cols,
        contributions=contrib_all.tolist(),
        report_path=report_path,
        card_path=card_path,
        scores_csv_path=scores_csv_path,
        flagged_csv_path=flagged_csv_path,
    )
