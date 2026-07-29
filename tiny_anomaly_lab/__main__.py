"""Command line entry point for Tiny Anomaly Lab."""

from __future__ import annotations

import argparse
import sys

from tiny_anomaly_lab.experiment import ExperimentConfig, run_experiment

DETECTORS = ("isolation_forest", "zscore_rule", "mahalanobis")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tiny-anomaly-lab",
        description="Run a leakage-safe anomaly experiment and write a report.",
    )
    p.add_argument("--detector", choices=DETECTORS, default="isolation_forest")
    p.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.5,
        help="Share of the feature frame used for calibration (0.1-0.9).",
    )
    p.add_argument("--contamination", type=float, default=0.05)
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--lags", type=int, nargs="+", default=[1, 24])
    p.add_argument("--random-state", type=int, default=7)
    p.add_argument("--source-csv", default=None, help="Optional CSV path. Builtin data is used when omitted.")
    p.add_argument("--output", default="output", help="Directory for the report and card.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = ExperimentConfig(
        detector=args.detector,
        calibration_fraction=args.calibration_fraction,
        contamination=args.contamination,
        window=args.window,
        lags=tuple(args.lags),
        random_state=args.random_state,
        source_csv=args.source_csv,
    )
    result = run_experiment(config, output_dir=args.output)
    m = result.metrics
    print(f"Detector: {args.detector}")
    print(f"ROC AUC: {m.roc_auc:.4f}  Average precision: {m.average_precision:.4f}")
    print(f"Flagged {m.flagged} rows in evaluation (TP={m.true_positives}, FP={m.false_positives}).")
    if result.report_path:
        print(f"Report: {result.report_path}")
    if result.card_path:
        print(f"Model card: {result.card_path}")
    if result.scores_csv_path:
        print(f"Scores: {result.scores_csv_path}")
    if result.flagged_csv_path:
        print(f"Flagged rows: {result.flagged_csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
