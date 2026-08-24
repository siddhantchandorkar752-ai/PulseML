from __future__ import annotations

from src.config import Settings
from src.service import build_demo_snapshot


def test_demo_snapshot_is_reproducible_and_truthfully_labeled() -> None:
    settings = Settings(demo_reference_rows=500, demo_current_rows=300)

    first = build_demo_snapshot(settings)
    second = build_demo_snapshot(settings)

    assert first == second
    assert first["evidence_status"] == "synthetic demonstration"
    assert first["source"] == "deterministic synthetic scenario"
    assert first["model"]["evaluation_boundary"].startswith("metrics are not")
    assert any("real-world" in item for item in first["limitations"])


def test_snapshot_contains_complete_observability_evidence() -> None:
    snapshot = build_demo_snapshot(Settings(demo_reference_rows=400, demo_current_rows=250))

    assert set(snapshot) == {
        "schema_version",
        "evidence_status",
        "source",
        "dataset",
        "model",
        "drift",
        "performance",
        "alerts",
        "limitations",
    }
    assert len(snapshot["drift"]["features"]) == snapshot["dataset"]["feature_count"]
