from __future__ import annotations

import pandas as pd
import pytest

from src.alerts import build_alerts
from src.config import Settings
from src.data_loader import generate_demo_pair
from src.model import train_model
from src.monitor import (
    population_stability_index,
    report_is_finite,
    run_drift_report,
    run_performance_report,
)


def test_psi_is_zero_for_identical_values_and_high_for_shift() -> None:
    reference = pd.Series(range(1, 501), dtype=float)

    assert population_stability_index(reference, reference.copy()) == pytest.approx(0.0)
    assert population_stability_index(reference, reference + 500.0) > 1.0


def test_constant_feature_behavior_is_explicit() -> None:
    reference = pd.Series([2.0] * 300)

    assert population_stability_index(reference, pd.Series([2.0] * 200)) == 0.0
    assert population_stability_index(reference, pd.Series([3.0] * 200)) > 10.0


def test_demo_drift_report_is_finite_and_detects_intentional_shift() -> None:
    settings = Settings(demo_reference_rows=500, demo_current_rows=300)
    pair = generate_demo_pair(settings)

    report = run_drift_report(pair, settings)

    assert report_is_finite(report)
    assert report["dataset_drifted"] is True
    assert int(report["drifted_feature_count"]) >= 2
    assert report["method"].endswith("Bonferroni correction")


def test_performance_report_uses_holdout_and_current_labels() -> None:
    settings = Settings(demo_reference_rows=500, demo_current_rows=300)
    pair = generate_demo_pair(settings)
    trained = train_model(pair, settings)

    report = run_performance_report(pair, trained)

    assert report["reference_evaluation"].startswith("stratified holdout")
    assert 0.0 <= float(report["f1_drop"]) <= 1.0
    assert report_is_finite(report)


def test_alerts_do_not_claim_automatic_remediation() -> None:
    settings = Settings(demo_reference_rows=500, demo_current_rows=300)
    pair = generate_demo_pair(settings)
    trained = train_model(pair, settings)
    drift = run_drift_report(pair, settings)
    performance = run_performance_report(pair, trained)

    alerts = build_alerts(drift, performance, settings)
    serialized = str(alerts).casefold()

    assert "review" in serialized
    assert "automatically retrained" not in serialized
    assert "retraining recommended" not in serialized
