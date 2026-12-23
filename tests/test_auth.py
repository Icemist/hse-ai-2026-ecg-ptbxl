import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from ecg_ptbxl.baseline import FEATURES, make_model, save_model
from service.main import create_app


def create_test_app(tmp_path):
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(20, 48)), columns=FEATURES)
    y = np.tile(np.array([[0] * 5, [1] * 5]), (10, 1))

    path = tmp_path / "model.pkl"
    save_model(make_model().fit(x, y), path)

    return create_app(path)


def test_login_with_wrong_password(tmp_path):
    """Не выдаем токен при неверном пароле."""
    with TestClient(create_test_app(tmp_path)) as client:
        registration = client.post(
            "/register",
            json={"email": "wrongpassword@example.com", "password": "set_password"},
        )
        assert registration.status_code == 201
        response = client.post(
            "/token",
            data={"username": "wrongpassword@example.com", "password": "123"},
        )
        assert response.status_code == 401


def test_register_duplicate_email(tmp_path):
    """Попытка регистрации с тем же email."""
    with TestClient(create_test_app(tmp_path)) as client:
        client_data = {"email": "duplicate@example.com", "password": "001password"}
        assert client.post("/register", json=client_data).status_code == 201
        assert client.post("/register", json=client_data).status_code == 409


def test_forward_requires_authentication(tmp_path):
    """Попытка предсказания без токена."""
    with TestClient(create_test_app(tmp_path)) as client:
        response = client.post(
            "/forward",
            json={"signal": [[0.0] * 12 for _ in range(1000)]},
        )
        assert response.status_code == 401
