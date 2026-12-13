from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel

from service.stats import RequestStats, install_stats


def test_counts_survive_bounded_timing_window() -> None:
    store = RequestStats(sample_limit=3)
    for duration in [10.0, 20.0, 30.0, 40.0]:
        store.record("POST", "/forward", 200, duration)
    result = store.snapshot()
    assert result.total_calls == 4
    assert result.routes[0].calls == 4
    assert result.routes[0].status_counts == {"200": 4}
    assert result.latency.samples == 3
    assert result.latency.p50_ms == 30
    assert result.latency.p95_ms == 39
    assert result.latency.p99_ms == 39.8


def test_concurrent_recording_keeps_every_call() -> None:
    store = RequestStats(sample_limit=10)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: store.record("GET", "/info", 200, 1.0), range(400)))
    result = store.snapshot()
    assert result.total_calls == 400
    assert result.routes[0].status_counts == {"200": 400}
    assert result.latency.samples == 10


class Input(BaseModel):
    value: int


def make_test_app() -> FastAPI:
    app = FastAPI()
    install_stats(app, sample_limit=10)

    @app.get("/items/{item_id}")
    def item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    @app.post("/input")
    def take_input(payload: Input) -> Input:
        return payload

    @app.get("/private")
    def private() -> None:
        raise HTTPException(status_code=401, detail="Token required")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/broken")
    def broken() -> None:
        raise RuntimeError("request failed")

    return app


def test_stats_include_validation_and_auth_errors_and_route_templates() -> None:
    with TestClient(make_test_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/stats").json()["total_calls"] == 0
        assert client.get("/items/1").status_code == 200
        assert client.get("/items/2").status_code == 200
        assert client.post("/input", json={"value": "invalid"}).status_code == 422
        assert client.get("/private").status_code == 401
        assert client.get("/not-found").status_code == 404
        result = client.get("/stats").json()
        assert result["total_calls"] == 5
        routes = {route["path"]: route for route in result["routes"]}
        assert routes["/items/{item_id}"]["calls"] == 2
        assert routes["/input"]["status_counts"] == {"422": 1}
        assert routes["/private"]["status_counts"] == {"401": 1}
        assert routes["<unmatched>"]["status_counts"] == {"404": 1}
        assert all(route["latency"]["p50_ms"] >= 0 for route in result["routes"])
        assert client.get("/stats").json()["total_calls"] == 5


def test_stats_count_unhandled_server_errors() -> None:
    with TestClient(make_test_app(), raise_server_exceptions=False) as client:
        assert client.get("/broken").status_code == 500
        result = client.get("/stats").json()
        assert result["total_calls"] == 1
        assert result["routes"][0]["status_counts"] == {"500": 1}


def test_stats_schema_is_available_in_openapi() -> None:
    with TestClient(make_test_app()) as client:
        spec = client.get("/openapi.json").json()
        response_schema = spec["paths"]["/stats"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["schema"]
        assert response_schema == {"$ref": "#/components/schemas/ServiceStats"}


def test_zero_sample_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        RequestStats(sample_limit=0)
