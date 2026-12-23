"""Маршруты состояния сервиса и предсказания модели."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ecg_ptbxl.baseline import CLASSES, LEADS, THRESHOLD, predict_signal
from service.auth import current_user
from service.db import get_db
from service.models import User
from service.predictions import save_prediction
from service.schemas import (
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    HealthResponse,
    InfoResponse,
)

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": ErrorResponse, "description": "База данных недоступна"}},
)
def health(request: Request, db: Annotated[Session, Depends(get_db)]) -> HealthResponse:
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database unavailable") from None
    return HealthResponse(model_version=request.app.state.artifact["version"])


@router.get("/info", response_model=InfoResponse)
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


@router.post(
    "/forward",
    response_model=ForwardResponse,
    responses={401: {"model": ErrorResponse, "description": "Требуется действующий JWT"}},
)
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
