"""Migrate anonymous history without changing its data or exposing it through the API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi.testclient import TestClient

from alembic import command
from service.db import get_engine
from service.models import Base

ROOT = Path(__file__).resolve().parents[1]
HEAD = "b91a6f2d8e40"
PRE_AUTH = "0001_create_predictions"
AUTH = "4ffc023ebf3c"
LEGACY_IDS = (11, 47)
CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def _config() -> Config:
    return Config(str(ROOT / "alembic.ini"))


def _seed_history(engine: sa.Engine, *, user_id: int | None = None) -> None:
    has_owner = "user_id" in {
        column["name"] for column in sa.inspect(engine).get_columns("predictions")
    }
    with engine.begin() as connection:
        for offset, prediction_id in enumerate(LEGACY_IDS):
            owner_column = ", user_id" if has_owner else ""
            owner_value = ", :user_id" if has_owner else ""
            connection.execute(
                sa.text(
                    "INSERT INTO predictions (id, created_at, model_version, sampling_rate, "
                    "threshold, top_label, top_probability, request_hash"
                    + owner_column
                    + ") VALUES (:id, :created_at, :model_version, :sampling_rate, "
                    ":threshold, :top_label, :top_probability, :request_hash" + owner_value + ")"
                ),
                {
                    "id": prediction_id,
                    "created_at": f"2026-01-0{offset + 2} 12:34:56.123456",
                    "model_version": f"legacy-v{offset + 1}",
                    "sampling_rate": 100,
                    "threshold": 0.5,
                    "top_label": "MI",
                    "top_probability": 0.91 - offset * 0.02,
                    "request_hash": str(offset + 1) * 64,
                    "user_id": user_id,
                },
            )
            probabilities = (0.13 + offset * 0.01, 0.91 - offset * 0.02, 0.37, 0.62, 0.04)
            connection.execute(
                sa.text(
                    "INSERT INTO prediction_labels "
                    "(prediction_id, label, probability, flagged, position) "
                    "VALUES (:prediction_id, :label, :probability, :flagged, :position)"
                ),
                [
                    {
                        "prediction_id": prediction_id,
                        "label": label,
                        "probability": probability,
                        "flagged": probability >= 0.5,
                        "position": position,
                    }
                    for position, (label, probability) in enumerate(
                        zip(CLASSES, probabilities, strict=True)
                    )
                ],
            )


def _snapshot(engine: sa.Engine) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """All original prediction fields and links, compared exactly before and after migration."""
    with engine.connect() as connection:
        predictions = connection.execute(
            sa.text(
                "SELECT id, created_at, model_version, sampling_rate, threshold, "
                "top_label, top_probability, request_hash FROM predictions "
                "WHERE id IN (11, 47) ORDER BY id"
            )
        ).mappings()
        rows = [dict(row) for row in predictions]
        labels = connection.execute(
            sa.text(
                "SELECT prediction_id, label, probability, flagged, position "
                "FROM prediction_labels WHERE prediction_id IN (11, 47) "
                "ORDER BY prediction_id, position"
            )
        ).mappings()
        return rows, [dict(row) for row in labels]


def _nullable(engine: sa.Engine) -> bool:
    return bool(
        next(c for c in sa.inspect(engine).get_columns("predictions") if c["name"] == "user_id")[
            "nullable"
        ]
    )


def _register(client: TestClient, email: str) -> tuple[int, dict[str, str]]:
    registered = client.post("/register", json={"email": email, "password": "legacy-test-password"})
    assert registered.status_code == 201
    login = client.post("/token", data={"username": email, "password": "legacy-test-password"})
    assert login.status_code == 200
    return registered.json()["id"], {"Authorization": f"Bearer {login.json()['access_token']}"}


def test_populated_pre_auth_history_is_preserved_and_inaccessible_to_users(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'anonymous.db'}")
    command.upgrade(_config(), PRE_AUTH)
    engine = get_engine()
    _seed_history(engine)
    before = _snapshot(engine)
    assert [row["id"] for row in before[0]] == list(LEGACY_IDS)
    assert len(before[1]) == 10

    command.upgrade(_config(), "head")
    assert _snapshot(engine) == before
    assert _nullable(engine)
    with engine.connect() as connection:
        assert connection.execute(sa.text("SELECT user_id FROM predictions ORDER BY id")).all() == [
            (None,),
            (None,),
        ]

    import service.main
    import service.routes

    # Model computation is unrelated to ownership; exercise the real /forward persistence path.
    monkeypatch.setattr(service.main, "load_model", lambda _: {"version": "migration-test"})
    monkeypatch.setattr(
        service.routes,
        "predict_signal",
        lambda *_: dict(zip(CLASSES, (0.8, 0.2, 0.1, 0.4, 0.05), strict=True)),
    )
    signal = {"signal": [[0.0] * 12 for _ in range(1000)]}
    with TestClient(service.main.create_app(tmp_path / "unused-model.pkl")) as client:
        alice_id, alice = _register(client, "legacy-alice@example.com")
        bob_id, bob = _register(client, "legacy-bob@example.com")
        for headers in (alice, bob):
            for params in ({}, {"model_version": "legacy-v1"}, {"label": "MI"}):
                history = client.get("/history", headers=headers, params=params)
                assert history.status_code == 200
                assert history.json()["total"] == 0 and history.json()["items"] == []
            assert client.delete("/history", headers=headers).json() == {"deleted": 0}
            assert _snapshot(engine) == before
            assert client.post("/forward", headers=headers, json=signal).status_code == 200

        alice_page = client.get("/history", headers=alice).json()
        bob_page = client.get("/history", headers=bob).json()
        assert alice_page["total"] == bob_page["total"] == 1
        alice_prediction = alice_page["items"][0]["id"]
        bob_prediction = bob_page["items"][0]["id"]
        assert len({*LEGACY_IDS, alice_prediction, bob_prediction}) == 4
        with engine.connect() as connection:
            owners = dict(connection.execute(sa.text("SELECT id, user_id FROM predictions")).all())
            assert owners == {
                11: None,
                47: None,
                alice_prediction: alice_id,
                bob_prediction: bob_id,
            }
            assert connection.scalar(sa.text("SELECT COUNT(*) FROM prediction_labels")) == 20
        assert client.delete("/history", headers=alice).json() == {"deleted": 1}
        assert client.get("/history", headers=bob).json() == bob_page
        assert _snapshot(engine) == before
        assert client.delete("/history", headers=bob).json() == {"deleted": 1}
        assert _snapshot(engine) == before
        for headers in (alice, bob):
            assert client.get("/history", headers=headers).json()["items"] == []
            assert client.delete("/history", headers=headers).json() == {"deleted": 0}

    # A downgrade cannot invent owners or discard the anonymous history.
    with pytest.raises(RuntimeError, match="anonymous predictions exist"):
        command.downgrade(_config(), AUTH)
    assert _snapshot(engine) == before
    with engine.connect() as connection:
        assert connection.scalar(sa.text("SELECT version_num FROM alembic_version")) == HEAD
        assert connection.scalar(sa.text("SELECT COUNT(*) FROM predictions")) == 2
        assert connection.scalar(sa.text("SELECT COUNT(*) FROM prediction_labels")) == 10
        assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    engine.dispose()


def test_previously_applied_not_null_revision_keeps_owned_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'owned.db'}")
    command.upgrade(_config(), AUTH)
    engine = get_engine()
    # Reconstruct the original, already deployed 4ffc schema, not its corrected version.
    with engine.begin() as connection:
        operations = Operations(MigrationContext.configure(connection))
        with operations.batch_alter_table("predictions") as batch_op:
            batch_op.alter_column("user_id", existing_type=sa.Integer(), nullable=False)
        connection.execute(
            sa.text(
                "INSERT INTO users (id, email, hashed_password) VALUES (31, :email, :password)"
            ),
            {"email": "original-owner@example.com", "password": "original-password-hash"},
        )
    assert not _nullable(engine)
    _seed_history(engine, user_id=31)
    before = _snapshot(engine)

    for action, target, expected_nullable in (
        (command.upgrade, "head", True),
        (command.downgrade, AUTH, False),
        (command.upgrade, "head", True),
    ):
        action(_config(), target)
        assert _nullable(engine) is expected_nullable
        assert _snapshot(engine) == before
        with engine.connect() as connection:
            assert connection.execute(
                sa.text("SELECT user_id FROM predictions ORDER BY id")
            ).all() == [
                (31,),
                (31,),
            ]
            assert connection.execute(sa.text("SELECT * FROM users")).all() == [
                (31, "original-owner@example.com", "original-password-hash")
            ]
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
    command.downgrade(_config(), AUTH)
    with pytest.raises(RuntimeError, match="Cannot remove users or prediction ownership"):
        command.downgrade(_config(), PRE_AUTH)
    assert _snapshot(engine) == before
    with engine.connect() as connection:
        assert connection.scalar(sa.text("SELECT version_num FROM alembic_version")) == AUTH
        assert connection.execute(sa.text("SELECT * FROM users")).all() == [
            (31, "original-owner@example.com", "original-password-hash")
        ]
    engine.dispose()


def test_fresh_migration_matches_nullable_owner_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'fresh.db'}")
    command.upgrade(_config(), "head")
    engine = get_engine()
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
        assert connection.scalar(sa.text("SELECT version_num FROM alembic_version")) == HEAD
    assert _nullable(engine)
    command.downgrade(_config(), "base")
    assert sa.inspect(engine).get_table_names() == ["alembic_version"]
    engine.dispose()
