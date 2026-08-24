"""Validated runtime settings for PulseML."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _environment_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a finite number.") from error


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable settings with thresholds expressed as proportions."""

    target_column: str = "is_fraud"
    random_state: int = 42
    holdout_fraction: float = 0.25
    psi_feature_threshold: float = 0.20
    ks_family_alpha: float = 0.05
    dataset_drift_share_threshold: float = 0.25
    performance_drop_threshold: float = 0.05
    demo_reference_rows: int = 2_400
    demo_current_rows: int = 1_200
    max_request_rows: int = 5_000
    max_features: int = 50
    model_path: Path = Path("models/pulseml_model.json")

    def __post_init__(self) -> None:
        proportion_fields = {
            "holdout_fraction": self.holdout_fraction,
            "psi_feature_threshold": self.psi_feature_threshold,
            "ks_family_alpha": self.ks_family_alpha,
            "dataset_drift_share_threshold": self.dataset_drift_share_threshold,
            "performance_drop_threshold": self.performance_drop_threshold,
        }
        for name, value in proportion_fields.items():
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if not self.target_column.strip():
            raise ValueError("target_column must not be empty.")
        if self.demo_reference_rows < 200 or self.demo_current_rows < 200:
            raise ValueError("Demo datasets must contain at least 200 rows each.")
        if self.max_request_rows < 200:
            raise ValueError("max_request_rows must be at least 200.")
        if not 1 <= self.max_features <= 200:
            raise ValueError("max_features must be between 1 and 200.")

    @classmethod
    def from_environment(cls) -> Settings:
        """Create settings from explicit environment variables without reading files."""

        return cls(
            target_column=os.getenv("PULSEML_TARGET_COLUMN", "is_fraud"),
            psi_feature_threshold=_environment_float("PULSEML_PSI_THRESHOLD", 0.20),
            ks_family_alpha=_environment_float("PULSEML_KS_ALPHA", 0.05),
            dataset_drift_share_threshold=_environment_float("PULSEML_DRIFT_SHARE_THRESHOLD", 0.25),
            performance_drop_threshold=_environment_float(
                "PULSEML_PERFORMANCE_DROP_THRESHOLD", 0.05
            ),
            model_path=Path(os.getenv("PULSEML_MODEL_PATH", "models/pulseml_model.json")),
        )
