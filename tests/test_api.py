from __future__ import annotations

import asyncio

import httpx

import api.main as api_module


def _get(app, path: str) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(request())


def _post(app, path: str, payload: dict[str, object]) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, json=payload)

    return asyncio.run(request())


def test_health_is_lightweight(monkeypatch) -> None:
    def fail_demo() -> dict[str, object]:
        raise AssertionError("health endpoint initialized the model pipeline")

    monkeypatch.setattr(api_module, "get_demo_snapshot", fail_demo)
    response = _get(api_module.create_app(), "/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "PulseML",
        "version": api_module.API_VERSION,
    }


def test_demo_endpoints_are_structured(monkeypatch) -> None:
    fixture = {
        "drift": {"dataset_drifted": True},
        "performance": {"f1_drop": 0.1},
        "alerts": {"drift": {"alert": True}},
    }
    monkeypatch.setattr(api_module, "get_demo_snapshot", lambda: fixture)
    app = api_module.create_app()

    assert _get(app, "/v1/demo").json() == fixture
    assert _get(app, "/v1/drift").json() == fixture["drift"]
    assert _get(app, "/v1/performance").json() == fixture["performance"]
    assert _get(app, "/v1/alerts").json() == fixture["alerts"]


def test_custom_monitor_enforces_bounded_request_shape() -> None:
    response = _post(
        api_module.create_app(),
        "/v1/monitor",
        {
            "reference": [{"amount": 1.0, "is_fraud": 0.0}],
            "current": [{"amount": 2.0, "is_fraud": 1.0}],
            "target_column": "is_fraud",
        },
    )

    assert response.status_code == 422


def test_openapi_lists_all_public_routes() -> None:
    paths = _get(api_module.create_app(), "/openapi.json").json()["paths"]

    assert set(paths) == {
        "/",
        "/health",
        "/v1/demo",
        "/v1/drift",
        "/v1/performance",
        "/v1/alerts",
        "/v1/monitor",
    }
