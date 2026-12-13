"""FastAPI inference endpoints for the statistical ECG baseline."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ecg_ptbxl.baseline import (
    CLASSES,
    LEADS,
    THRESHOLD,
    load_model,
    predict_signal,
)
from service.auth import auth_router, current_user, jwt_secret
from service.db import get_db
from service.history import router as history_router
from service.models import User
from service.predictions import save_prediction
from service.stats import install_stats

ROOT = Path(__file__).resolve().parents[1]
LeadRow = Annotated[list[FiniteFloat], Field(min_length=12, max_length=12)]
ECGSignal = Annotated[list[LeadRow], Field(min_length=1000, max_length=1000)]
Probability = Annotated[float, Field(ge=0, le=1)]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signal: ECGSignal = Field(description="1000 time samples x 12 leads, in mV")
    sampling_rate: Literal[100] = 100


class ForwardResponse(BaseModel):
    model_version: str
    probabilities: dict[str, Probability]
    labels: list[str]
    threshold: float


class InfoResponse(BaseModel):
    model_version: str
    model_type: str
    classes: list[str]
    lead_order: list[str]
    sampling_rate: int
    input_shape: list[int]
    units: str
    threshold: float
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_version: str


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

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, db: Annotated[Session, Depends(get_db)]) -> HealthResponse:
        try:
            db.execute(text("SELECT 1"))
        except SQLAlchemyError:
            raise HTTPException(status_code=503, detail="Database unavailable") from None
        return HealthResponse(model_version=request.app.state.artifact["version"])

    @app.get("/info", response_model=InfoResponse)
    def info(request: Request) -> InfoResponse:
        return InfoResponse(
            model_version=request.app.state.artifact["version"],
            model_type="One-vs-Rest logistic regression (48 features)",
            classes=list(CLASSES),
            lead_order=list(LEADS),
            sampling_rate=100,
            input_shape=[1000, 12],
            units="mV",
            threshold=THRESHOLD,
            disclaimer="Research prototype; not for clinical diagnosis.",
        )

    @app.post("/forward", response_model=ForwardResponse)
    def forward(
        payload: ForwardRequest,
        request: Request,
        db: Annotated[Session, Depends(get_db)],
        user: Annotated[User, Depends(current_user)],
    ) -> ForwardResponse:
        artifact = request.app.state.artifact
        probabilities = predict_signal(artifact, np.asarray(payload.signal, dtype=np.float64))
        response = ForwardResponse(
            model_version=artifact["version"],
            probabilities=probabilities,
            labels=[label for label, p in probabilities.items() if p >= THRESHOLD],
            threshold=THRESHOLD,
        )
        save_prediction(
            db,
            response=response,
            request=payload,
            sampling_rate=payload.sampling_rate,
            user_id=user.id,
        )
        return response

    return app


app = create_app()
