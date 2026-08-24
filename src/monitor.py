"""Transparent PSI/KS drift statistics and model-performance comparison."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import Settings
from src.data_loader import DatasetPair
from src.model import TrainedModel, evaluate_model

_EPSILON = 1e-6


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
) -> float:
    """Calculate PSI using reference-derived quantile bins."""

    if bins < 2:
        raise ValueError("bins must be at least 2.")
    reference_values = reference.to_numpy(dtype=float)
    current_values = current.to_numpy(dtype=float)
    if not np.isfinite(reference_values).all() or not np.isfinite(current_values).all():
        raise ValueError("PSI inputs must be finite.")
    if np.allclose(reference_values, reference_values[0]):
        return 0.0 if np.allclose(current_values, reference_values[0]) else 13.815484

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference_values, quantiles))
    if len(edges) < 3:
        midpoint = float(np.median(reference_values))
        edges = np.array([-np.inf, midpoint, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference_values, bins=edges)
    current_counts, _ = np.histogram(current_values, bins=edges)
    reference_share = np.clip(reference_counts / reference_counts.sum(), _EPSILON, None)
    current_share = np.clip(current_counts / current_counts.sum(), _EPSILON, None)
    value = np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    return round(float(value), 6)


def run_drift_report(
    pair: DatasetPair,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Evaluate feature drift with PSI plus family-wise corrected KS tests."""

    active = settings or Settings(target_column=pair.target_column)
    adjusted_alpha = active.ks_family_alpha / len(pair.feature_columns)
    features = []
    for feature in pair.feature_columns:
        reference = pair.reference[feature]
        current = pair.current[feature]
        psi = population_stability_index(reference, current)
        ks_result = ks_2samp(reference, current, alternative="two-sided", method="auto")
        ks_statistic = round(float(ks_result.statistic), 6)
        ks_pvalue = round(float(ks_result.pvalue), 10)
        drifted = psi >= active.psi_feature_threshold or ks_pvalue < adjusted_alpha
        features.append(
            {
                "feature": feature,
                "psi": psi,
                "ks_statistic": ks_statistic,
                "ks_pvalue": ks_pvalue,
                "drifted": bool(drifted),
                "reference_mean": round(float(reference.mean()), 6),
                "current_mean": round(float(current.mean()), 6),
            }
        )

    features.sort(key=lambda item: (bool(item["drifted"]), float(item["psi"])), reverse=True)
    drifted_count = sum(bool(item["drifted"]) for item in features)
    drift_share = drifted_count / len(features)
    return {
        "dataset_drifted": drift_share >= active.dataset_drift_share_threshold,
        "drift_share": round(float(drift_share), 6),
        "drifted_feature_count": drifted_count,
        "feature_count": len(features),
        "features": features,
        "thresholds": {
            "psi_feature": active.psi_feature_threshold,
            "ks_family_alpha": active.ks_family_alpha,
            "ks_bonferroni_alpha": round(adjusted_alpha, 10),
            "dataset_drift_share": active.dataset_drift_share_threshold,
        },
        "method": "PSI quantile bins + two-sided KS with Bonferroni correction",
    }


def run_performance_report(
    pair: DatasetPair,
    model: TrainedModel,
) -> dict[str, object]:
    """Compare untouched reference holdout metrics with labeled current data."""

    current_metrics = evaluate_model(
        model.estimator,
        pair.current,
        feature_columns=model.feature_columns,
        target_column=model.target_column,
    )
    reference_f1 = model.holdout_metrics["f1"]
    current_f1 = current_metrics["f1"]
    return {
        "reference_holdout": model.holdout_metrics,
        "current": current_metrics,
        "f1_drop": round(max(0.0, reference_f1 - current_f1), 6),
        "f1_change": round(current_f1 - reference_f1, 6),
        "reference_evaluation": "stratified holdout excluded from model fitting",
        "current_evaluation": "all labeled current rows",
    }


def report_is_finite(report: dict[str, object]) -> bool:
    """Return whether every scalar statistic in a report is finite."""

    def walk(value: object) -> bool:
        if isinstance(value, dict):
            return all(walk(item) for item in value.values())
        if isinstance(value, list):
            return all(walk(item) for item in value)
        if isinstance(value, float):
            return math.isfinite(value)
        return True

    return walk(report)
