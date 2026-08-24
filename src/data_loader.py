"""Dataset generation, loading, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from src.config import Settings

FEATURE_COLUMNS = (
    "amount",
    "velocity_1h",
    "merchant_risk",
    "account_age_days",
    "distance_from_home",
    "night_transaction",
)


class DataValidationError(ValueError):
    """Raised when a monitoring dataset violates the explicit data contract."""


@dataclass(frozen=True, slots=True)
class DatasetPair:
    reference: pd.DataFrame
    current: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_column: str
    source: str


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def _simulate_period(
    rows: int,
    rng: np.random.Generator,
    *,
    drift: bool,
    target_column: str,
) -> pd.DataFrame:
    amount = rng.lognormal(mean=3.25 + (0.28 if drift else 0.0), sigma=0.85, size=rows)
    velocity = rng.poisson(lam=1.8 + (1.1 if drift else 0.0), size=rows)
    merchant_risk = rng.beta(2.0 + (0.7 if drift else 0.0), 5.2, size=rows)
    account_age = rng.gamma(shape=2.4, scale=260.0, size=rows)
    distance = rng.lognormal(mean=2.0 + (0.35 if drift else 0.0), sigma=0.72, size=rows)
    night = rng.binomial(1, 0.18 + (0.08 if drift else 0.0), size=rows)

    log_odds = (
        -4.4
        + 0.0045 * amount
        + 0.28 * velocity
        + 3.2 * merchant_risk
        - 0.00045 * account_age
        + 0.018 * distance
        + 0.75 * night
    )
    target = rng.binomial(1, _sigmoid(log_odds))
    return pd.DataFrame(
        {
            "amount": amount.round(4),
            "velocity_1h": velocity.astype(float),
            "merchant_risk": merchant_risk.round(6),
            "account_age_days": account_age.round(3),
            "distance_from_home": distance.round(4),
            "night_transaction": night.astype(float),
            target_column: target.astype(int),
        }
    )


def generate_demo_pair(settings: Settings | None = None) -> DatasetPair:
    """Generate a deterministic, labeled simulation with intentional covariate drift."""

    active = settings or Settings()
    seed = np.random.SeedSequence(active.random_state)
    reference_seed, current_seed = seed.spawn(2)
    reference = _simulate_period(
        active.demo_reference_rows,
        np.random.default_rng(reference_seed),
        drift=False,
        target_column=active.target_column,
    )
    current = _simulate_period(
        active.demo_current_rows,
        np.random.default_rng(current_seed),
        drift=True,
        target_column=active.target_column,
    )
    return validate_pair(
        reference,
        current,
        target_column=active.target_column,
        settings=active,
        source="deterministic synthetic scenario",
    )


def _normalise_target(frame: pd.DataFrame, target_column: str) -> pd.DataFrame:
    result = frame.copy()
    target = pd.to_numeric(result[target_column], errors="raise")
    labels = set(target.dropna().unique().tolist())
    if not labels or not labels.issubset({0, 1}) or len(labels) != 2:
        raise DataValidationError(f"{target_column!r} must contain both binary labels 0 and 1.")
    result[target_column] = target.astype(int)
    return result


def validate_pair(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    target_column: str,
    settings: Settings | None = None,
    source: str = "user-provided CSV pair",
) -> DatasetPair:
    """Validate, align, and copy a reference/current monitoring pair."""

    active = settings or Settings(target_column=target_column)
    if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
        raise TypeError("reference and current must be pandas DataFrames.")
    for name, frame in (("reference", reference), ("current", current)):
        if not 200 <= len(frame) <= active.max_request_rows:
            raise DataValidationError(
                f"{name} must contain between 200 and {active.max_request_rows} rows."
            )
        if target_column not in frame.columns:
            raise DataValidationError(f"{name} is missing target column {target_column!r}.")
        if frame.columns.duplicated().any():
            raise DataValidationError(f"{name} contains duplicate column names.")

    reference_features = tuple(column for column in reference if column != target_column)
    current_features = tuple(column for column in current if column != target_column)
    if set(reference_features) != set(current_features):
        raise DataValidationError("Reference and current feature columns must match exactly.")
    if not 1 <= len(reference_features) <= active.max_features:
        raise DataValidationError(
            f"Datasets must contain between 1 and {active.max_features} features."
        )

    ordered_columns = [*reference_features, target_column]
    normalised_reference = _normalise_target(reference[ordered_columns], target_column)
    normalised_current = _normalise_target(current[ordered_columns], target_column)
    normalised_frames: list[pd.DataFrame] = []
    for name, frame in (("reference", normalised_reference), ("current", normalised_current)):
        numeric = frame.loc[:, reference_features].apply(pd.to_numeric, errors="raise")
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
            raise DataValidationError(f"{name} features must be finite and non-null.")
        converted = frame.copy()
        for column in reference_features:
            converted[column] = numeric[column].astype(float)
        normalised_frames.append(converted)

    normalised_reference, normalised_current = normalised_frames

    return DatasetPair(
        reference=normalised_reference,
        current=normalised_current,
        feature_columns=reference_features,
        target_column=target_column,
        source=source,
    )


def read_csv_pair(
    reference_source: str | Path | IO[bytes] | IO[str],
    current_source: str | Path | IO[bytes] | IO[str],
    *,
    target_column: str,
    settings: Settings | None = None,
) -> DatasetPair:
    """Read two CSV sources and enforce the monitoring data contract."""

    reference = pd.read_csv(reference_source)
    current = pd.read_csv(current_source)
    return validate_pair(
        reference,
        current,
        target_column=target_column,
        settings=settings,
    )
