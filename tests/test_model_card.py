from dataclasses import replace

from tiny_anomaly_lab.model_card import CardInput, render_card


def _card():
    return CardInput(
        detector_name="isolation_forest",
        feature_columns=["temperature_resid", "temperature_lag_1"],
        calibration_start="2024-05-01T00:00:00",
        calibration_end="2024-05-07T23:00:00",
        evaluation_start="2024-05-08T00:00:00",
        evaluation_end="2024-05-14T23:00:00",
        n_calibration=200,
        n_evaluation=112,
        n_evaluation_anomalies=10,
        metrics={"roc_auc": 0.9, "true_positives": 3},
        random_state=7,
        window=6,
        lags=(1, 24),
        contamination=0.05,
        threshold_source="calibration quantile",
        calibration_anomalies_dropped=True,
    )


def test_render_card_contains_required_sections():
    text = render_card(_card())
    assert "Model card: isolation_forest" in text
    assert "Leakage controls" in text
    assert "Intended use" in text
    assert "Limitations" in text
    assert "Metrics (evaluation window)" in text


def test_render_card_includes_features_and_metrics():
    text = render_card(_card())
    assert "temperature_resid" in text
    assert "roc_auc" in text
    assert "true_positives" in text


def test_render_card_markdown_tables():
    text = render_card(_card())
    assert "| Field | Value |" in text
    assert "| --- | --- |" in text


def test_render_card_includes_explanation_method():
    for detector in ("isolation_forest", "zscore_rule", "mahalanobis"):
        card_text = render_card(replace(_card(), detector_name=detector))
        assert "Local feature contribution" in card_text
