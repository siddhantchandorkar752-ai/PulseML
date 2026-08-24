"""Application service composing data, model, drift, performance, and alerts."""

from __future__ import annotations

from src.alerts import build_alerts
from src.config import Settings
from src.data_loader import DatasetPair, generate_demo_pair, validate_pair
from src.model import train_model
from src.monitor import report_is_finite, run_drift_report, run_performance_report


def build_monitoring_snapshot(
    pair: DatasetPair,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Run a complete, JSON-serializable monitoring analysis."""

    active = settings or Settings(target_column=pair.target_column)
    validated = validate_pair(
        pair.reference,
        pair.current,
        target_column=pair.target_column,
        settings=active,
        source=pair.source,
    )
    model = train_model(validated, active)
    drift = run_drift_report(validated, active)
    performance = run_performance_report(validated, model)
    alerts = build_alerts(drift, performance, active)
    snapshot: dict[str, object] = {
        "schema_version": 1,
        "evidence_status": (
            "synthetic demonstration"
            if validated.source == "deterministic synthetic scenario"
            else "user-provided labeled data"
        ),
        "source": validated.source,
        "dataset": {
            "reference_rows": len(validated.reference),
            "current_rows": len(validated.current),
            "feature_count": len(validated.feature_columns),
            "target_column": validated.target_column,
            "reference_positive_rate": round(
                float(validated.reference[validated.target_column].mean()), 6
            ),
            "current_positive_rate": round(
                float(validated.current[validated.target_column].mean()), 6
            ),
        },
        "model": {
            "type": "XGBoost binary classifier",
            "training_rows": model.training_rows,
            "holdout_rows": model.holdout_rows,
            "evaluation_boundary": "metrics are not accuracy claims beyond these datasets",
        },
        "drift": drift,
        "performance": performance,
        "alerts": alerts,
        "limitations": [
            "Statistical drift is evidence of distribution change, not proof of model failure.",
            "Labeled current data is required for performance comparison.",
            "Synthetic demo metrics do not establish real-world fraud-detection quality.",
            "Thresholds are configurable review criteria, not universal production standards.",
        ],
    }
    if not report_is_finite(snapshot):
        raise RuntimeError("Monitoring snapshot contains a non-finite statistic.")
    return snapshot


def build_demo_snapshot(settings: Settings | None = None) -> dict[str, object]:
    """Run the complete pipeline on the deterministic synthetic scenario."""

    active = settings or Settings()
    return build_monitoring_snapshot(generate_demo_pair(active), active)
