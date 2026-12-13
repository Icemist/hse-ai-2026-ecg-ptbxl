from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from ecg_ptbxl.baseline import CLASSES, FEATURES, make_model, save_model


def test_info_forward_and_validation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from service.main import create_app

    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(20, 48)), columns=FEATURES)
    y = np.tile(np.array([[0] * 5, [1] * 5]), (10, 1))
    path = tmp_path / "model.pkl"
    save_model(make_model().fit(x, y), path)
    with TestClient(create_app(path)) as client:
        # Создаём тестового пользователя.
        email = "test@example.com"
        password = "test-password"

        registration = client.post(
            "/register",
            json={"email": email, "password": password},
        )
        assert registration.status_code == 200

        # Получаем JWT через эндпоинт входа.
        login = client.post(
            "/token",
            data={"username": email, "password": password},
        )
        assert login.status_code == 200

        token = login.json()["access_token"]
        client.headers.update({"Authorization": f"Bearer {token}"})

        info = client.get("/info")
        assert info.status_code == 200
        assert info.json()["input_shape"] == [1000, 12]
        response = client.post("/forward", json={"signal": [[0.0] * 12 for _ in range(1000)]})
        assert response.status_code == 200
        body = response.json()
        assert list(body["probabilities"]) == list(CLASSES)
        assert body["model_version"] == info.json()["model_version"]
        assert all(0 <= p <= 1 for p in body["probabilities"].values())
        assert client.post("/forward", json={"signal": [[0.0] * 12]}).status_code == 422
        invalid = {"signal": [[0.0] * 11 for _ in range(1000)]}
        assert client.post("/forward", json=invalid).status_code == 422
        assert (
            client.post(
                "/forward", json={"signal": [[0.0] * 12 for _ in range(1000)], "sampling_rate": 500}
            ).status_code
            == 422
        )
        assert client.get("/docs").status_code == 200
