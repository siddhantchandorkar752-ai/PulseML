"""XGBoost training, held-out evaluation, and safe model persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.config import Settings
from src.data_loader import DatasetPair


@dataclass(frozen=True, slots=True)
class TrainedModel:
    estimator: XGBClassifier
    feature_columns: tuple[str, ...]
    target_column: str
    holdout_metrics: dict[str, float]
    training_rows: int
    holdout_rows: int


def evaluate_model(
    estimator: XGBClassifier,
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    target_column: str,
) -> dict[str, float]:
    """Evaluate a binary classifier with explicit labels and probabilities."""

    features = frame.loc[:, feature_columns]
    target = frame[target_column]
    predictions = estimator.predict(features)
    probabilities = estimator.predict_proba(features)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(target, predictions)), 6),
        "f1": round(float(f1_score(target, predictions, zero_division=0)), 6),
        "precision": round(float(precision_score(target, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(target, predictions, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(target, probabilities)), 6),
        "average_precision": round(float(average_precision_score(target, probabilities)), 6),
    }


def train_model(pair: DatasetPair, settings: Settings | None = None) -> TrainedModel:
    """Train on one split and report metrics only from an untouched holdout split."""

    active = settings or Settings(target_column=pair.target_column)
    train_frame, holdout_frame = train_test_split(
        pair.reference,
        test_size=active.holdout_fraction,
        random_state=active.random_state,
        stratify=pair.reference[pair.target_column],
    )
    train_target = train_frame[pair.target_column]
    negative_count = int((train_target == 0).sum())
    positive_count = int((train_target == 1).sum())
    scale_pos_weight = negative_count / positive_count
    estimator = XGBClassifier(
        n_estimators=80,
        max_depth=4,
        learning_rate=0.06,
        min_child_weight=2,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=active.random_state,
        n_jobs=1,
    )
    estimator.fit(
        train_frame.loc[:, pair.feature_columns],
        train_target,
        verbose=False,
    )
    metrics = evaluate_model(
        estimator,
        holdout_frame,
        feature_columns=pair.feature_columns,
        target_column=pair.target_column,
    )
    return TrainedModel(
        estimator=estimator,
        feature_columns=pair.feature_columns,
        target_column=pair.target_column,
        holdout_metrics=metrics,
        training_rows=len(train_frame),
        holdout_rows=len(holdout_frame),
    )


def save_model(artifact: TrainedModel, path: Path) -> tuple[Path, Path]:
    """Persist an XGBoost model as JSON plus validated, human-readable metadata."""

    if path.suffix.casefold() != ".json":
        raise ValueError("Model path must use the .json extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact.estimator.save_model(path)
    metadata_path = path.with_suffix(".metadata.json")
    metadata = {
        "schema_version": 1,
        "feature_columns": list(artifact.feature_columns),
        "target_column": artifact.target_column,
        "holdout_metrics": artifact.holdout_metrics,
        "training_rows": artifact.training_rows,
        "holdout_rows": artifact.holdout_rows,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path, metadata_path


def load_model(path: Path) -> TrainedModel:
    """Load a PulseML-produced XGBoost JSON artifact and its metadata sidecar."""

    metadata_path = path.with_suffix(".metadata.json")
    metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported PulseML model metadata schema.")
    feature_columns = tuple(str(item) for item in metadata["feature_columns"])
    if not feature_columns:
        raise ValueError("Model metadata contains no feature columns.")
    estimator = XGBClassifier()
    estimator.load_model(path)
    return TrainedModel(
        estimator=estimator,
        feature_columns=feature_columns,
        target_column=str(metadata["target_column"]),
        holdout_metrics={
            str(key): float(value) for key, value in dict(metadata["holdout_metrics"]).items()
        },
        training_rows=int(metadata["training_rows"]),
        holdout_rows=int(metadata["holdout_rows"]),
    )
