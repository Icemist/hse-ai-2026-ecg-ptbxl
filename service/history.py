"""GET /history - получение истории предсказаний с фильтрацией и пагинацией."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import ColumnElement, and_, delete, func, select
from sqlalchemy.orm import Session

from .auth import current_user
from .db import get_db
from .models import Prediction, PredictionLabel, User
from .schemas import DeletedHistory, ErrorResponse, HistoryPage, PredictionOut

# Создаём роутер для эндпоинта истории предсказаний.
router = APIRouter(tags=["history"])

# Значения пагинации по умолчанию и максимально допустимый размер страницы.
DEFAULT_LIMIT = 20
MAX_LIMIT = 100


def _as_utc(value: datetime) -> datetime:
    """Приводит дату и время к часовому поясу UTC.

    Если часовой пояс не указан, считаем, что время уже задано в UTC.
    Если часовой пояс указан, переводим время в UTC.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _flagged_label_filter(
    labels: list[str] | None, min_probability: float | None
) -> ColumnElement[bool]:
    """Формирует условие для фильтрации предсказаний по классам.

    Учитываются только классы, которые прошли заданный порог вероятности.
    Использование any() позволяет проверить наличие подходящей записи
    в связанной таблице без JOIN, поэтому подсчёт общего количества записей
    остаётся корректным.
    """
    clauses: list[ColumnElement[bool]] = [PredictionLabel.flagged.is_(True)]

    if labels:
        # Оставляем только указанные классы.
        clauses.append(PredictionLabel.label.in_(labels))

    if min_probability is not None:
        # Оставляем классы с вероятностью не ниже заданного значения.
        clauses.append(PredictionLabel.probability >= min_probability)

    return Prediction.label_links.any(and_(*clauses))


@router.get(
    "/history",
    response_model=HistoryPage,
    responses={401: {"model": ErrorResponse, "description": "Требуется действующий JWT"}},
    summary="Получение истории предсказаний",
    description=(
        "Возвращает сохранённые результаты работы эндпоинта `/forward`. "
        "По умолчанию сначала показываются самые новые предсказания. "
        "Все фильтры применяются одновременно. "
        "Параметр `label` можно указать несколько раз "
        "(`?label=MI&label=CD`), чтобы найти предсказания с любым из этих классов."
    ),
)
def read_history(
    # Получаем сессию базы данных через зависимость FastAPI.
    db: Annotated[Session, Depends(get_db)],
    # Получаем текущего пользователя из JWT.
    user: Annotated[User, Depends(current_user)],
    # Фильтр по точной версии модели.
    model_version: Annotated[
        str | None, Query(max_length=64, description="Точная версия модели")
    ] = None,
    # Фильтр по классам, которые прошли установленный порог вероятности.
    # Можно передать несколько значений параметра label.
    label: Annotated[
        list[str] | None,
        Query(description="Можно указать несколько классов, прошедших порог вероятности."),
    ] = None,
    # Минимальная вероятность класса, при которой предсказание учитывается.
    min_probability: Annotated[
        float | None,
        Query(
            ge=0,
            le=1,
            description="Минимальная вероятность класса, прошедшего порог.",
        ),
    ] = None,
    # Начальная дата поиска включительно.
    created_from: Annotated[
        datetime | None,
        Query(description="Начальная дата поиска включительно (ISO 8601)."),
    ] = None,
    # Конечная дата поиска включительно.
    created_to: Annotated[
        datetime | None,
        Query(description="Конечная дата поиска включительно (ISO 8601)."),
    ] = None,
    # Порядок сортировки по дате создания: от старых к новым или наоборот.
    order: Annotated[
        Literal["asc", "desc"], Query(description="Порядок сортировки по дате.")
    ] = "desc",
    # Количество записей на одной странице.
    limit: Annotated[
        int, Query(ge=1, le=MAX_LIMIT, description="Количество записей на странице")
    ] = DEFAULT_LIMIT,
    # Количество записей, которые нужно пропустить перед началом выдачи.
    offset: Annotated[int, Query(ge=0, description="Количество пропускаемых записей")] = 0,
) -> HistoryPage:

    # Приводим даты фильтрации к UTC.
    start = _as_utc(created_from) if created_from is not None else None
    end = _as_utc(created_to) if created_to is not None else None

    # Проверяем, что начальная дата не позже конечной.
    if start is not None and end is not None and start > end:
        raise HTTPException(
            status_code=422,
            detail="created_from must be earlier than or equal to created_to",
        )

    # Собираем условия фильтрации.
    # Если параметр не передан, соответствующее условие не добавляется.
    conditions: list[ColumnElement[bool]] = []

    # Пользователь всегда должен быть задан
    conditions.append(Prediction.user_id == user.id)

    if model_version:
        conditions.append(Prediction.model_version == model_version)

    if label or min_probability is not None:
        conditions.append(_flagged_label_filter(label, min_probability))

    if start is not None:
        conditions.append(Prediction.created_at >= start)

    if end is not None:
        conditions.append(Prediction.created_at <= end)

    # Выбираем порядок сортировки.
    # При одинаковой дате дополнительно сортируем по id,
    # чтобы порядок записей оставался стабильным.
    if order == "asc":
        ordering = (Prediction.created_at.asc(), Prediction.id.asc())
    else:
        ordering = (Prediction.created_at.desc(), Prediction.id.desc())

    # Получаем записи из базы данных с учётом фильтров,
    # порядка сортировки и параметров пагинации.
    rows = db.scalars(
        select(Prediction).where(*conditions).order_by(*ordering).limit(limit).offset(offset)
    ).all()

    # Отдельно считаем общее количество записей,
    # подходящих под фильтры, без учёта limit и offset.
    total = db.scalar(select(func.count()).select_from(Prediction).where(*conditions)) or 0

    # Преобразуем ORM-объекты из базы данных в Pydantic-схемы для ответа API.
    items = [PredictionOut.from_row(row) for row in rows]

    # Формируем итоговый ответ с записями и информацией о пагинации.
    return HistoryPage(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_next=offset + len(items) < total,
    )


@router.delete(
    "/history",
    response_model=DeletedHistory,
    responses={401: {"model": ErrorResponse, "description": "Требуется действующий JWT"}},
    summary="Удаление истории предсказаний",
    description="Удаляет все предсказания текущего авторизованного пользователя.",
)
def delete_history(
    # Получаем сессию базы данных через зависимость FastAPI
    db: Annotated[Session, Depends(get_db)],
    # Получаем текущего пользователя из JWT
    user: Annotated[User, Depends(current_user)],
) -> DeletedHistory:
    """Удаляет все предсказания текущего пользователя"""

    # Находим id предсказаний текущего пользователя
    prediction_ids = select(Prediction.id).where(Prediction.user_id == user.id)

    # Удаляем метки предсказаний
    db.execute(delete(PredictionLabel).where(PredictionLabel.prediction_id.in_(prediction_ids)))

    # Удаляем сами предсказания
    result = db.execute(delete(Prediction).where(Prediction.user_id == user.id))
    deleted_count = getattr(result, "rowcount", 0) or 0

    # Сохраняем изменения в базе данных.
    db.commit()

    # Возвращаем количество удалённых записей.
    return DeletedHistory(deleted=deleted_count)
