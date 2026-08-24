from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Settings
from src.data_loader import generate_demo_pair
from src.model import evaluate_model, load_model, save_model, train_model


@pytest.fixture(scope="module")
def trained_fixture():
    settings = Settings(demo_reference_rows=500, demo_current_rows=250)
    pair = generate_demo_pair(settings)
    return pair, train_model(pair, settings)


def test_training_reports_only_heldout_metrics(trained_fixture) -> None:
    pair, trained = trained_fixture

    assert trained.training_rows + trained.holdout_rows == len(pair.reference)
    assert trained.holdout_rows == 125
    assert set(trained.holdout_metrics) == {
        "accuracy",
        "f1",
        "precision",
        "recall",
        "roc_auc",
        "average_precision",
    }
    assert all(0.0 <= value <= 1.0 for value in trained.holdout_metrics.values())


def test_current_evaluation_is_bounded(trained_fixture) -> None:
    pair, trained = trained_fixture

    metrics = evaluate_model(
        trained.estimator,
        pair.current,
        feature_columns=trained.feature_columns,
        target_column=trained.target_column,
    )

    assert all(0.0 <= value <= 1.0 for value in metrics.values())


def test_model_round_trip_uses_json_not_pickle(
    trained_fixture,
    tmp_path: Path,
) -> None:
    pair, trained = trained_fixture
    model_path, metadata_path = save_model(trained, tmp_path / "model.json")

    loaded = load_model(model_path)
    expected = trained.estimator.predict(pair.current.loc[:, trained.feature_columns])
    actual = loaded.estimator.predict(pair.current.loc[:, loaded.feature_columns])

    assert model_path.suffix == ".json"
    assert metadata_path.name == "model.metadata.json"
    assert model_path.read_bytes()[:1] == b"{"
    assert actual.tolist() == expected.tolist()


def test_model_path_requires_json(trained_fixture, tmp_path: Path) -> None:
    _, trained = trained_fixture

    with pytest.raises(ValueError, match=r"\.json"):
        save_model(trained, tmp_path / "unsafe.pkl")
