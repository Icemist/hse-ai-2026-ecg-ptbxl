"""Pydantic-схемы запросов и ответов сервиса (Pydantic v2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, FiniteFloat, field_validator

from .models import Prediction

LeadRow = Annotated[list[FiniteFloat], Field(min_length=12, max_length=12)]
ECGSignal = Annotated[list[LeadRow], Field(min_length=1000, max_length=1000)]
Probability = Annotated[float, Field(ge=0, le=1)]


class ErrorResponse(BaseModel):
    """Описание ошибки HTTP, возвращаемой сервисом."""

    detail: str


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


class PredictionOut(BaseModel):
    """Схема одной записи истории, возвращаемой через GET /history."""

    id: int
    created_at: datetime = Field(description="Дата и время выполнения предсказания в UTC")
    model_version: str
    sampling_rate: int
    threshold: float

    labels: list[str] = Field(
        description="Классы, вероятность которых достигла установленного порога"
    )
    probabilities: dict[str, float] = Field(
        description="Вероятность каждого класса в порядке следования классов"
    )

    top_label: str | None = None
    top_probability: float | None = None

    @field_validator("created_at")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        """Приводит дату и время к часовому поясу UTC.

        SQLite может возвращать дату без информации о часовом поясе.
        В таком случае считаем, что время уже указано в UTC.
        """
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)

        return value.astimezone(UTC)

    @classmethod
    def from_row(cls, row: Prediction) -> PredictionOut:
        """Преобразует ORM-запись из базы данных в Pydantic-схему.

        Получает связанную информацию о классах, сортирует её
        в исходном порядке и формирует объект для ответа API.
        """
        # Сортируем классы по их исходной позиции.
        links = sorted(row.label_links, key=lambda link: link.position)

        return cls(
            id=row.id,
            created_at=row.created_at,
            model_version=row.model_version,
            sampling_rate=row.sampling_rate,
            threshold=row.threshold,
            labels=[link.label for link in links if link.flagged],
            probabilities={link.label: link.probability for link in links},
            top_label=row.top_label,
            top_probability=row.top_probability,
        )


class HistoryPage(BaseModel):
    """Схема общего ответа GET /history с поддержкой пагинации."""

    items: list[PredictionOut]

    total: int = Field(
        ge=0,
        description="Количество записей, соответствующих фильтрам, без учёта limit и offset",
    )

    limit: int = Field(ge=1)

    offset: int = Field(ge=0)

    has_next: bool = Field(description="True, если после текущей страницы остались записи")


class RegisterRequest(BaseModel):
    """Данные для регистрации нового пользователя."""

    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Пароль не может быть пустым")
        return value


class TokenResponse(BaseModel):
    """Ответ с JWT-токеном после успешной авторизации."""

    access_token: str
    token_type: str


class UserOut(BaseModel):
    """Данные пользователя, возвращаемые API."""

    id: int
    email: str


class DeletedHistory(BaseModel):
    deleted: int = Field(ge=0)
