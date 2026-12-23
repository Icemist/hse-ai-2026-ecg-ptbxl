"""Tests for the SQLAlchemy + Alembic prediction history"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine, func, inspect, select

from ecg_ptbxl.baseline import CLASSES, FEATURES, make_model, save_model
from service.db import get_engine, get_sessionmaker
from service.models import Base, Prediction, PredictionLabel
from service.predictions import save_prediction

ROOT = Path(__file__).resolve().parents[1]


class _Response(BaseModel):
    """Stand-in for service.main.ForwardResponse with hand-picked values."""

    model_version: str = "test-v1"
    probabilities: dict[str, float]
    labels: list[str]
    threshold: float = 0.5


def _insert(
    probabilities: dict[str, float],
    labels: list[str],
    *,
    version: str = "test-v1",
) -> Prediction:
    with get_sessionmaker()() as session:
        return save_prediction(
            session,
            response=_Response(model_version=version, probabilities=probabilities, labels=labels),
            user_id=1,
        )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'history.db'}")
    Base.metadata.create_all(get_engine())

    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(20, 48)), columns=FEATURES)
    y = np.tile(np.array([[0] * 5, [1] * 5]), (10, 1))
    model_path = tmp_path / "model.pkl"
    save_model(make_model().fit(x, y), model_path)

    from service.main import create_app

    with TestClient(create_app(model_path)) as test_client:
        # Создаём тестового пользователя
        email = "test@example.com"
        password = "test-password"

        registration = test_client.post(
            "/register",
            json={"email": email, "password": password},
        )
        assert registration.status_code == 201

        # Получаем JWT через эндпоинт входа
        login = test_client.post(
            "/token",
            data={"username": email, "password": password},
        )
        assert login.status_code == 200

        # Добавляем токен ко всем запросам этого тестового клиента
        token = login.json()["access_token"]
        test_client.headers.update({"Authorization": f"Bearer {token}"})

        yield test_client


def test_forward_is_persisted_and_readable(client: TestClient) -> None:
    info = client.get("/info").json()
    assert client.get("/history").json()["total"] == 0

    response = client.post("/forward", json={"signal": [[0.0] * 12 for _ in range(1000)]})
    assert response.status_code == 200
    body = response.json()

    page = client.get("/history").json()
    assert page["total"] == 1
    assert page["has_next"] is False
    item = page["items"][0]
    assert item["model_version"] == body["model_version"] == info["model_version"]
    assert item["labels"] == body["labels"]
    assert item["probabilities"] == pytest.approx(body["probabilities"])
    assert item["sampling_rate"] == 100
    assert item["threshold"] == pytest.approx(body["threshold"])
    assert datetime.fromisoformat(item["created_at"]).tzinfo is not None


def test_rows_and_links_are_written(client: TestClient) -> None:
    client.post("/forward", json={"signal": [[0.0] * 12 for _ in range(1000)]})

    with get_sessionmaker()() as session:
        row = session.scalars(select(Prediction)).one()
        assert {link.label for link in row.label_links} == set(CLASSES)
        assert row.request_hash is not None and len(row.request_hash) == 64
        assert row.top_label is not None
        # ON DELETE CASCADE / delete-orphan removes the child rows
        session.delete(row)
        session.commit()
        assert session.scalar(select(func.count()).select_from(PredictionLabel)) == 0


def test_pagination(client: TestClient) -> None:
    for _ in range(5):
        _insert({"NORM": 0.9, "MI": 0.2}, ["NORM"])
        time.sleep(0.002)

    first = client.get("/history", params={"limit": 2, "offset": 0}).json()
    second = client.get("/history", params={"limit": 2, "offset": 2}).json()
    third = client.get("/history", params={"limit": 2, "offset": 4}).json()

    assert first["total"] == second["total"] == third["total"] == 5
    assert len(first["items"]) == 2 and first["has_next"] is True
    assert len(third["items"]) == 1 and third["has_next"] is False

    ids = [item["id"] for page in (first, second, third) for item in page["items"]]
    assert len(set(ids)) == 5, "pages must not overlap"
    assert ids == sorted(ids, reverse=True), "default order is newest first"

    ascending = client.get("/history", params={"limit": 5, "order": "asc"}).json()
    assert [item["id"] for item in ascending["items"]] == sorted(ids)

    empty = client.get("/history", params={"limit": 2, "offset": 50}).json()
    assert empty["items"] == [] and empty["has_next"] is False


def test_filters(client: TestClient) -> None:
    _insert({"NORM": 0.95, "MI": 0.1}, ["NORM"], version="v1")
    time.sleep(0.005)
    moment = datetime.now(UTC)
    _insert({"MI": 0.8, "CD": 0.6}, ["MI", "CD"], version="v1")
    _insert({"HYP": 0.4}, [], version="v2")

    by_version = client.get("/history", params={"model_version": "v2"}).json()
    assert by_version["total"] == 1
    assert by_version["items"][0]["model_version"] == "v2"
    assert client.get("/history", params={"model_version": "nope"}).json()["total"] == 0

    by_label = client.get("/history", params={"label": "MI"}).json()
    assert by_label["total"] == 1
    assert by_label["items"][0]["labels"] == ["MI", "CD"]

    any_of = client.get("/history", params=[("label", "MI"), ("label", "NORM")]).json()
    assert any_of["total"] == 2

    # HYP is stored with a probability but never crossed the threshold
    assert client.get("/history", params={"label": "HYP"}).json()["total"] == 0

    assert client.get("/history", params={"min_probability": 0.7}).json()["total"] == 2
    assert (
        client.get("/history", params={"label": "CD", "min_probability": 0.9}).json()["total"] == 0
    )

    after = client.get("/history", params={"created_from": moment.isoformat()}).json()
    assert after["total"] == 2
    before = client.get("/history", params={"created_to": moment.isoformat()}).json()
    assert before["total"] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
        {"min_probability": 1.5},
        {"order": "sideways"},
        {"created_from": "2025-01-02T00:00:00Z", "created_to": "2025-01-01T00:00:00Z"},
    ],
)
def test_invalid_query_params_are_rejected(client: TestClient, params: dict[str, object]) -> None:
    assert client.get("/history", params=params).status_code == 422


def test_alembic_upgrade_head_and_no_drift(tmp_path: Path) -> None:
    """`alembic upgrade head` must work from a clean DB and match the models."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    url = f"sqlite:///{tmp_path / 'migrated.db'}"
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": url},
        check=True,
        capture_output=True,
    )

    engine = create_engine(url)
    tables = set(inspect(engine).get_table_names())
    assert {"predictions", "prediction_labels", "alembic_version"} <= tables
    with engine.connect() as connection:
        assert connection.exec_driver_sql("select version_num from alembic_version").scalar()
        context = MigrationContext.configure(connection)
        assert compare_metadata(context, Base.metadata) == [], "migrations drifted from models"


def test_delete_history(client: TestClient) -> None:
    # Создаём два предсказания
    for _ in range(2):
        response = client.post(
            "/forward",
            json={"signal": [[0.0] * 12 for _ in range(1000)]},
        )
        assert response.status_code == 200

    # Проверяем, что оба предсказания сохранены
    assert client.get("/history").json()["total"] == 2

    # Удаляем историю текущего пользователя
    response = client.delete("/history")

    assert response.status_code == 200
    assert response.json() == {"deleted": 2}

    # Проверяем, что история и связанные метки удалены
    assert client.get("/history").json()["total"] == 0

    with get_sessionmaker()() as session:
        assert session.scalar(select(func.count()).select_from(PredictionLabel)) == 0


def test_delete_history_requires_auth(client: TestClient) -> None:
    # Убираем JWT из заголовков клиента
    client.headers.pop("Authorization", None)

    # Без токена удаление истории запрещено
    response = client.delete("/history")

    assert response.status_code == 401


def test_history_is_isolated_between_users(client: TestClient) -> None:
    # Пользователь 1 создаёт предсказание
    response = client.post(
        "/forward",
        json={"signal": [[0.0] * 12 for _ in range(1000)]},
    )
    assert response.status_code == 200
    assert client.get("/history").json()["total"] == 1

    # Регистрируем пользователя 2
    email = "hi@example.com"
    password = "mypassword"

    registration = client.post(
        "/register",
        json={"email": email, "password": password},
    )
    assert registration.status_code == 201

    # Пользователь 2 входит в систему
    login = client.post(
        "/token",
        data={"username": email, "password": password},
    )
    assert login.status_code == 200

    # Переключаемся на пользователя 2
    token = login.json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})

    # Пользователь 2 не должен видеть историю пользователя 1
    history = client.get("/history")
    assert history.status_code == 200
    assert history.json()["total"] == 0
    assert history.json()["items"] == []

    # Переключаемся обратно на пользователя 1
    login = client.post(
        "/token",
        data={"username": "test@example.com", "password": "test-password"},
    )
    assert login.status_code == 200

    token = login.json()["access_token"]
    client.headers.update({"Authorization": f"Bearer {token}"})

    # Пользователь 1 видит своё предсказание
    assert client.get("/history").json()["total"] == 1
