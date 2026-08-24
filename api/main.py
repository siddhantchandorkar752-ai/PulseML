"""FastAPI surface for PulseML's verified demo and bounded custom analyses."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings
from src.data_loader import DataValidationError, validate_pair
from src.service import build_demo_snapshot, build_monitoring_snapshot

API_VERSION = "2.0.0"


class MonitorRequest(BaseModel):
    """Bounded labeled reference/current records for one analysis."""

    model_config = ConfigDict(extra="forbid")

    reference: list[dict[str, float]] = Field(min_length=200, max_length=5_000)
    current: list[dict[str, float]] = Field(min_length=200, max_length=5_000)
    target_column: str = Field(default="is_fraud", min_length=1, max_length=100)


@lru_cache(maxsize=1)
def get_demo_snapshot() -> dict[str, object]:
    """Build the deterministic demo once per API process."""

    return build_demo_snapshot(Settings.from_environment())


def create_app() -> FastAPI:
    app = FastAPI(
        title="PulseML API",
        description=(
            "Transparent model monitoring with held-out performance metrics and "
            "PSI/KS drift evidence."
        ),
        version=API_VERSION,
    )

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "service": "PulseML",
            "version": API_VERSION,
            "docs": "/docs",
            "evidence": "/v1/demo",
        }

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "PulseML", "version": API_VERSION}

    @app.get("/v1/demo")
    def demo() -> dict[str, object]:
        return get_demo_snapshot()

    @app.get("/v1/drift")
    def demo_drift() -> object:
        return get_demo_snapshot()["drift"]

    @app.get("/v1/performance")
    def demo_performance() -> object:
        return get_demo_snapshot()["performance"]

    @app.get("/v1/alerts")
    def demo_alerts() -> object:
        return get_demo_snapshot()["alerts"]

    @app.post("/v1/monitor")
    def monitor(request: MonitorRequest) -> dict[str, object]:
        settings = replace(
            Settings.from_environment(),
            target_column=request.target_column,
        )
        try:
            pair = validate_pair(
                pd.DataFrame.from_records(request.reference),
                pd.DataFrame.from_records(request.current),
                target_column=request.target_column,
                settings=settings,
                source="user-provided labeled API records",
            )
            return build_monitoring_snapshot(pair, settings)
        except DataValidationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
