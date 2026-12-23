"""ORM-модели для хранения истории предсказаний.

Одна запись в таблице predictions соответствует одному вызову POST /forward.
Вероятности отдельных классов хранятся в отдельной таблице prediction_labels,
а не в одном JSON-поле. Благодаря этому можно удобно фильтровать предсказания
по классам, а код будет одинаково работать с SQLite и PostgreSQL.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Базовый класс для всех ORM-моделей.

    Alembic использует Base.metadata, чтобы получать информацию
    о таблицах и отслеживать изменения их структуры.
    """


def _utcnow() -> datetime:
    """Возвращает текущие дату и время в часовом поясе UTC."""
    return datetime.now(UTC)


class User(Base):
    """Модель зарегистрированного пользователя."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )

    hashed_password: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )


class Prediction(Base):
    """Модель основной таблицы с информацией о предсказаниях."""

    __tablename__ = "predictions"

    __table_args__ = (
        Index(
            "ix_predictions_model_version_created_at",
            "model_version",
            "created_at",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # NULL сохраняется только у старой истории, для которой владелец неизвестен.
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    model_version: Mapped[str] = mapped_column(String(64), nullable=False)

    sampling_rate: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=100,
    )

    threshold: Mapped[float] = mapped_column(Float, nullable=False)

    top_label: Mapped[str | None] = mapped_column(String(16))
    top_probability: Mapped[float | None] = mapped_column(Float)

    request_hash: Mapped[str | None] = mapped_column(String(64), index=True)

    label_links: Mapped[list[PredictionLabel]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
        order_by="PredictionLabel.position",
        lazy="selectin",  # Загружает связанные классы заранее, чтобы избежать лишних запросов к БД.
    )

    def __repr__(self) -> str:  # pragma: no cover — вспомогательный метод для отладки
        return f"Prediction(id={self.id}, model_version={self.model_version!r})"


class PredictionLabel(Base):
    """Модель таблицы с вероятностями отдельных классов предсказания."""

    __tablename__ = "prediction_labels"

    __table_args__ = (
        Index(
            "ix_prediction_labels_label_flagged",
            "label",
            "flagged",
        ),
    )

    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"),
        primary_key=True,
    )

    label: Mapped[str] = mapped_column(String(16), primary_key=True)

    probability: Mapped[float] = mapped_column(Float, nullable=False)

    flagged: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    position: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    prediction: Mapped[Prediction] = relationship(back_populates="label_links")

    def __repr__(self) -> str:  # pragma: no cover — вспомогательный метод для отладки
        return f"PredictionLabel(label={self.label!r}, probability={self.probability!r})"
