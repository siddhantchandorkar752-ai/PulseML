"""Explainable alert decisions derived from monitoring reports."""

from __future__ import annotations

from src.config import Settings


def build_alerts(
    drift_report: dict[str, object],
    performance_report: dict[str, object],
    settings: Settings | None = None,
) -> dict[str, dict[str, object]]:
    """Create neutral review signals without claiming automatic remediation."""

    active = settings or Settings()
    dataset_drifted = bool(drift_report["dataset_drifted"])
    drifted_count = int(drift_report["drifted_feature_count"])
    feature_count = int(drift_report["feature_count"])
    f1_drop = float(performance_report["f1_drop"])
    performance_degraded = f1_drop >= active.performance_drop_threshold
    return {
        "drift": {
            "alert": dataset_drifted,
            "severity": "review" if dataset_drifted else "stable",
            "message": (
                f"Review required: {drifted_count} of {feature_count} features crossed "
                "the configured statistical criteria."
                if dataset_drifted
                else "No dataset-level drift alert under the configured criteria."
            ),
        },
        "performance": {
            "alert": performance_degraded,
            "severity": "review" if performance_degraded else "stable",
            "threshold": active.performance_drop_threshold,
            "message": (
                f"Review required: held-out-to-current F1 decreased by {f1_drop:.3f}."
                if performance_degraded
                else "No configured F1 degradation alert."
            ),
        },
    }
