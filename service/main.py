"""Создание приложения, загрузка модели и подключение маршрутов."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from ecg_ptbxl.baseline import load_model
from service.auth import auth_router, jwt_secret
from service.history import router as history_router
from service.routes import router as model_router
from service.stats import install_stats

ROOT = Path(__file__).resolve().parents[1]


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        jwt_secret()
        path = model_path or Path(os.environ.get("MODEL_PATH", str(ROOT / "models/baseline.pkl")))
        app.state.artifact = load_model(path)
        yield

    app = FastAPI(title="PTB-XL ECG classification", version="0.1.0", lifespan=lifespan)
    install_stats(app)
    app.include_router(history_router)
    app.include_router(auth_router)
    app.include_router(model_router)

    return app


app = create_app()
