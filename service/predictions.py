"""Сохранение результатов работы модели в истории предсказаний."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .models import Prediction, PredictionLabel


def signal_hash(request: BaseModel | None) -> str | None:
    """Вычисляет SHA-256 хеш входного сигнала.

    Хеш позволяет находить или идентифицировать повторяющиеся запросы,
    не сохраняя сам сигнал в базе данных.
    """

    signal = getattr(request, "signal", None)
    if signal is None:
        return None
    array = np.asarray(signal, dtype="<f4")
    return hashlib.sha256(array.tobytes()).hexdigest()


def save_prediction(
    session: Session,
    *,
    response: BaseModel,
    user_id: int,
    request: BaseModel | None = None,
    sampling_rate: int = 100,
) -> Prediction:
    """Сохраняет результат одного вызова /forward в базе данных.

    Принимает Pydantic-модель с результатом предсказания и, при наличии,
    исходный запрос. Использует model_dump(), поэтому функция не зависит
    от конкретных схем из service.main и не создаёт циклических импортов.
    """

    payload: dict[str, Any] = response.model_dump()

    probabilities = {str(label): float(p) for label, p in payload["probabilities"].items()}

    flagged = {str(label) for label in payload["labels"]}

    top_label = max(probabilities, key=probabilities.__getitem__) if probabilities else None

    prediction = Prediction(
        user_id=user_id,
        model_version=str(payload["model_version"]),
        sampling_rate=int(sampling_rate),
        threshold=float(payload["threshold"]),
        top_label=top_label,
        top_probability=probabilities[top_label] if top_label is not None else None,
        request_hash=signal_hash(request),
        # Для каждого класса создаём отдельную запись в prediction_labels.
        label_links=[
            PredictionLabel(
                label=label,
                probability=probability,
                flagged=label in flagged,
                position=position,
            )
            for position, (label, probability) in enumerate(probabilities.items())
        ],
    )

    session.add(prediction)

    # Сохраняем изменения в базе данных.
    session.commit()
    return prediction
