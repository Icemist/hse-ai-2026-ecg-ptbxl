"""Authentication, personal history and service readiness through the public API."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import jwt
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from ecg_ptbxl.baseline import FEATURES, MODEL_VERSION, make_model, save_model
from service.auth import jwt_secret
from service.db import get_db, get_engine
from service.main import create_app
from service.models import Base, Prediction, PredictionLabel

SIGNAL = {"signal": [[0.0] * 12 for _ in range(1000)]}
PROTECTED = [("POST", "/forward"), ("GET", "/history"), ("DELETE", "/history")]


@pytest.fixture()
def model_path(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.normal(size=(20, 48)), columns=FEATURES)
    targets = np.tile(np.array([[0] * 5, [1] * 5]), (10, 1))
    path = tmp_path / "model.pkl"
    save_model(make_model().fit(features, targets), path)
    return path


@pytest.fixture()
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: Path
) -> Iterator[TestClient]:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'service.db'}")
    Base.metadata.create_all(get_engine())
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def _register(client: TestClient, email: str) -> tuple[int, dict[str, str]]:
    registered = client.post("/register", json={"email": email, "password": "test-password"})
    assert registered.status_code == 201
    body = registered.json()
    assert set(body) == {"id", "email"}
    assert body["email"] == email
    login = client.post("/token", data={"username": email, "password": "test-password"})
    assert login.status_code == 200
    token = login.json()
    assert set(token) == {"access_token", "token_type"}
    assert token["token_type"] == "bearer"
    return int(body["id"]), {"Authorization": f"Bearer {token['access_token']}"}


@pytest.mark.parametrize(
    ("registered_email", "login_email", "canonical_email"),
    [
        ("reader@example.com", "reader@example.com", "reader@example.com"),
        ("Reader@EXAMPLE.COM", "Reader@EXAMPLE.COM", "Reader@example.com"),
        ("Reader@EXAMPLE.COM", "Reader@example.com", "Reader@example.com"),
        ("cafe\u0301@example.com", "café@EXAMPLE.COM", "café@example.com"),
    ],
)
def test_login_uses_the_same_email_normalization_as_registration(
    client: TestClient, registered_email: str, login_email: str, canonical_email: str
) -> None:
    registration = client.post(
        "/register", json={"email": registered_email, "password": "test-password"}
    )
    assert registration.status_code == 201
    assert registration.json()["email"] == canonical_email
    response = client.post("/token", data={"username": login_email, "password": "test-password"})
    assert response.status_code == 200
    token = response.json()["access_token"]
    claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"])
    assert claims["sub"] == str(registration.json()["id"])
    assert client.get("/history", headers={"Authorization": f"Bearer {token}"}).status_code == 200


@pytest.mark.parametrize(
    ("email", "password"),
    [
        ("not-an-email", "test-password"),
        ("CaseSensitive@", "test-password"),
        ("CaseSensitive@example.com", "wrong-password"),
        ("casesensitive@example.com", "test-password"),
    ],
)
def test_login_rejects_bad_credentials_and_keeps_local_part_case(
    client: TestClient, email: str, password: str
) -> None:
    _register(client, "CaseSensitive@example.com")
    response = client.post("/token", data={"username": email, "password": password})
    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect email or password"}


def test_auth_error_responses_are_typed_in_openapi(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    for path, code in [("/register", "409"), ("/token", "401")]:
        error = schema["paths"][path]["post"]["responses"][code]
        assert error["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ErrorResponse"
        }


def test_issued_jwt_contains_user_id_and_expiry(client: TestClient) -> None:
    user_id, headers = _register(client, "claims@example.com")
    token = headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"])
    assert claims["sub"] == str(user_id)
    assert isinstance(claims["exp"], int)
    remaining = claims["exp"] - datetime.now(UTC).timestamp()
    assert 0 < remaining <= 30 * 60


@pytest.mark.parametrize(("method", "path"), PROTECTED)
def test_routes_require_jwt(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, json=SIGNAL if method == "POST" else None)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("kind", ["malformed", "wrong-signature", "expired"])
def test_invalid_tokens_are_rejected(client: TestClient, kind: str) -> None:
    user_id, _ = _register(client, "token-test@example.com")
    expires = datetime.now(UTC) + timedelta(minutes=5)
    if kind == "expired":
        expires = datetime.now(UTC) - timedelta(minutes=1)
    secret = (
        "different-test-signing-secret-with-32-bytes" if kind == "wrong-signature" else jwt_secret()
    )
    token = jwt.encode({"sub": str(user_id), "exp": expires}, secret, algorithm="HS256")
    if kind == "malformed":
        token = "not-a-jwt"
    for method, path in PROTECTED:
        response = client.request(
            method,
            path,
            headers={"Authorization": f"Bearer {token}"},
            json=SIGNAL if method == "POST" else None,
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


def test_signed_token_without_expiry_keeps_both_histories(client: TestClient) -> None:
    alice_id, alice = _register(client, "alice-no-expiry@example.com")
    _, bob = _register(client, "bob-no-expiry@example.com")
    for headers in (alice, bob):
        assert client.post("/forward", json=SIGNAL, headers=headers).status_code == 200
    alice_before = client.get("/history", headers=alice).json()
    bob_before = client.get("/history", headers=bob).json()
    token = jwt.encode({"sub": str(alice_id)}, jwt_secret(), algorithm="HS256")
    for method, path in PROTECTED:
        response = client.request(
            method,
            path,
            headers={"Authorization": f"Bearer {token}"},
            json=SIGNAL if method == "POST" else None,
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert client.get("/history", headers=alice).json() == alice_before
        assert client.get("/history", headers=bob).json() == bob_before


def test_authentication_and_payload_validation_have_different_errors(client: TestClient) -> None:
    invalid = {"signal": [[0.0] * 12]}
    assert client.post("/forward", json=invalid).status_code == 401
    _, headers = _register(client, "validation@example.com")
    response = client.post("/forward", json=invalid, headers=headers)
    assert response.status_code == 422
    assert any(error["loc"][:2] == ["body", "signal"] for error in response.json()["detail"])
    assert client.get("/history", headers=headers).json()["total"] == 0
    login = client.post(
        "/token", data={"username": "validation@example.com", "password": "wrong-password"}
    )
    assert login.status_code == 401


def test_history_reading_and_deletion_are_limited_to_its_owner(client: TestClient) -> None:
    _, alice = _register(client, "alice@example.com")
    _, bob = _register(client, "bob@example.com")
    for headers in (alice, alice, bob):
        assert client.post("/forward", json=SIGNAL, headers=headers).status_code == 200

    alice_history = client.get("/history", headers=alice).json()
    bob_history = client.get("/history", headers=bob).json()
    assert alice_history["total"] == 2
    assert bob_history["total"] == 1
    alice_ids = {row["id"] for row in alice_history["items"]}
    bob_ids = {row["id"] for row in bob_history["items"]}
    assert alice_ids.isdisjoint(bob_ids)

    deleted = client.delete("/history", headers=alice)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": 2}
    assert client.get("/history", headers=alice).json()["total"] == 0
    remaining = client.get("/history", headers=bob).json()
    assert remaining["total"] == 1
    assert {row["id"] for row in remaining["items"]} == bob_ids
    assert remaining["items"][0]["probabilities"] == bob_history["items"][0]["probabilities"]
    assert client.delete("/history", headers=alice).json() == {"deleted": 0}


def test_refused_requests_keep_history_and_deletion_survives_app_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: Path
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'restart.db'}")
    engine = get_engine()
    Base.metadata.create_all(engine)
    with TestClient(create_app(model_path)) as first_app:
        alice_id, alice = _register(first_app, "alice-restart@example.com")
        _, bob = _register(first_app, "bob-restart@example.com")
        for headers in (alice, alice, bob):
            assert first_app.post("/forward", json=SIGNAL, headers=headers).status_code == 200
        alice_before = first_app.get("/history", headers=alice).json()
        bob_before = first_app.get("/history", headers=bob).json()
        expired = jwt.encode(
            {"sub": str(alice_id), "exp": datetime(2020, 1, 1, tzinfo=UTC)},
            jwt_secret(),
            algorithm="HS256",
        )
        for headers in (
            {},
            {"Authorization": "Bearer not-a-jwt"},
            {"Authorization": f"Bearer {expired}"},
        ):
            for method, path in PROTECTED:
                response = first_app.request(
                    method, path, headers=headers, json=SIGNAL if method == "POST" else None
                )
                assert response.status_code == 401
                assert first_app.get("/history", headers=alice).json() == alice_before
                assert first_app.get("/history", headers=bob).json() == bob_before
        assert alice_before["total"] == 2 and bob_before["total"] == 1
        deleted = first_app.delete("/history", headers=alice)
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": 2}
        assert first_app.get("/history", headers=alice).json()["items"] == []
        assert first_app.get("/history", headers=bob).json() == bob_before

    # Close physical connections before constructing another app over the same file.
    engine.dispose()
    with TestClient(create_app(model_path)) as restarted_app:
        alice_after = restarted_app.get("/history", headers=alice).json()
        assert alice_after["total"] == 0 and alice_after["items"] == []
        assert restarted_app.get("/history", headers=bob).json() == bob_before
        with get_engine().connect() as connection:
            assert connection.scalar(select(func.count()).select_from(Prediction)) == 1
            assert connection.scalar(select(func.count()).select_from(PredictionLabel)) == 5
    engine.dispose()


def test_health_checks_loaded_model_and_database(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": MODEL_VERSION}

    class UnavailableSession(Session):
        def execute(self, *args: Any, **kwargs: Any) -> Any:
            raise OperationalError("SELECT 1", {}, RuntimeError("database is unavailable"))

    def unavailable_database() -> Iterator[Session]:
        with UnavailableSession() as session:
            yield session

    client.app.dependency_overrides[get_db] = unavailable_database
    try:
        failed = client.get("/health")
        assert failed.status_code == 503
        assert failed.json() == {"detail": "Database unavailable"}
    finally:
        client.app.dependency_overrides.pop(get_db)


def test_missing_model_prevents_startup(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError), TestClient(create_app(tmp_path / "missing.pkl")):
        pass
