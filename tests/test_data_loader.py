from __future__ import annotations

import pandas as pd
import pytest

from src.config import Settings
from src.data_loader import DataValidationError, generate_demo_pair, validate_pair


def test_demo_pair_is_deterministic_and_labeled() -> None:
    settings = Settings(demo_reference_rows=400, demo_current_rows=250)

    first = generate_demo_pair(settings)
    second = generate_demo_pair(settings)

    pd.testing.assert_frame_equal(first.reference, second.reference)
    pd.testing.assert_frame_equal(first.current, second.current)
    assert first.source == "deterministic synthetic scenario"
    assert len(first.reference) == 400
    assert len(first.current) == 250
    assert set(first.reference[settings.target_column]) == {0, 1}


def test_explicit_credit_card_target_contract_is_supported() -> None:
    reference = pd.DataFrame(
        {
            "Time": list(range(200)),
            "Amount": [float(index % 17) for index in range(200)],
            "Class": [index % 2 for index in range(200)],
        }
    )
    current = reference.copy()

    pair = validate_pair(
        reference,
        current,
        target_column="Class",
        settings=Settings(target_column="Class", max_request_rows=500),
    )

    assert pair.target_column == "Class"
    assert pair.feature_columns == ("Time", "Amount")


def test_mismatched_features_are_rejected() -> None:
    pair = generate_demo_pair(Settings(demo_reference_rows=300, demo_current_rows=200))
    current = pair.current.drop(columns=[pair.feature_columns[0]])

    with pytest.raises(DataValidationError, match="must match exactly"):
        validate_pair(
            pair.reference,
            current,
            target_column=pair.target_column,
        )


def test_missing_or_nonbinary_target_is_rejected() -> None:
    pair = generate_demo_pair(Settings(demo_reference_rows=300, demo_current_rows=200))
    missing = pair.current.drop(columns=[pair.target_column])
    with pytest.raises(DataValidationError, match="missing target"):
        validate_pair(pair.reference, missing, target_column=pair.target_column)

    nonbinary = pair.current.copy()
    nonbinary[pair.target_column] = 1
    with pytest.raises(DataValidationError, match="both binary labels"):
        validate_pair(pair.reference, nonbinary, target_column=pair.target_column)


def test_nonfinite_feature_is_rejected() -> None:
    pair = generate_demo_pair(Settings(demo_reference_rows=300, demo_current_rows=200))
    current = pair.current.copy()
    current.loc[0, pair.feature_columns[0]] = float("inf")

    with pytest.raises(DataValidationError, match="finite and non-null"):
        validate_pair(pair.reference, current, target_column=pair.target_column)
