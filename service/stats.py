"""Request counts and bounded response-time samples for one service process."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import cast

from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class LatencyQuantiles(BaseModel):
    samples: int
    p50_ms: float
    p95_ms: float
    p99_ms: float


class RouteStats(BaseModel):
    method: str
    path: str
    calls: int
    status_counts: dict[str, int]
    latency: LatencyQuantiles


class ServiceStats(BaseModel):
    uptime_seconds: float
    total_calls: int
    sample_limit: int
    latency: LatencyQuantiles
    routes: list[RouteStats]


def _latency(values: Iterable[float]) -> LatencyQuantiles:
    ordered = sorted(values)

    def percentile(q: float) -> float:
        if not ordered:
            return 0.0
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 6)

    return LatencyQuantiles(
        samples=len(ordered),
        p50_ms=percentile(0.5),
        p95_ms=percentile(0.95),
        p99_ms=percentile(0.99),
    )


@dataclass
class _RouteRecord:
    calls: int
    statuses: Counter[int]
    durations: deque[float]


class RequestStats:
    """Keep counters for all calls and timings for the latest sample_limit calls."""

    def __init__(self, sample_limit: int = 2048) -> None:
        if sample_limit < 1:
            raise ValueError("sample_limit must be positive")
        self._sample_limit = sample_limit
        self._started = perf_counter()
        self._lock = Lock()
        self._calls = 0
        self._durations: deque[float] = deque(maxlen=sample_limit)
        self._routes: dict[tuple[str, str], _RouteRecord] = {}

    def record(self, method: str, path: str, status: int, duration_ms: float) -> None:
        with self._lock:
            self._calls += 1
            self._durations.append(duration_ms)
            key = (method, path)
            if key not in self._routes:
                self._routes[key] = _RouteRecord(0, Counter(), deque(maxlen=self._sample_limit))
            route = self._routes[key]
            route.calls += 1
            route.statuses[status] += 1
            route.durations.append(duration_ms)

    def snapshot(self) -> ServiceStats:
        with self._lock:
            return ServiceStats(
                uptime_seconds=round(perf_counter() - self._started, 3),
                total_calls=self._calls,
                sample_limit=self._sample_limit,
                latency=_latency(self._durations),
                routes=[
                    RouteStats(
                        method=method,
                        path=path,
                        calls=record.calls,
                        status_counts={str(k): v for k, v in sorted(record.statuses.items())},
                        latency=_latency(record.durations),
                    )
                    for (method, path), record in sorted(self._routes.items())
                ],
            )


class RequestStatsMiddleware:
    def __init__(self, app: ASGIApp, store: RequestStats) -> None:
        self.app = app
        self.store = store

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in {"/stats", "/health"}:
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        status = 500
        recorded = False

        def record() -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True
            route = scope.get("route")
            path = getattr(route, "path", "<unmatched>")
            self.store.record(scope["method"], path, status, (perf_counter() - started) * 1000)

        async def send_with_stats(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                record()

        try:
            await self.app(scope, receive, send_with_stats)
        finally:
            record()


router = APIRouter(tags=["service"])


@router.get("/stats", response_model=ServiceStats, summary="Request counts and response times")
def read_stats(request: Request) -> ServiceStats:
    return cast(RequestStats, request.app.state.request_stats).snapshot()


def install_stats(app: FastAPI, *, sample_limit: int = 2048) -> None:
    app.state.request_stats = RequestStats(sample_limit)
    app.add_middleware(RequestStatsMiddleware, store=app.state.request_stats)
    app.include_router(router)
