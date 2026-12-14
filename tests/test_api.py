from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml_service import train
from ml_service.api import app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    d: Path = tmp_path_factory.mktemp("art")
    mp = pytest.MonkeyPatch()
    mp.setenv("ML_MODEL_PATH", str(d / "model.joblib"))
    mp.setenv("ML_METRICS_PATH", str(d / "metrics.json"))
    train.main()
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_index(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "Iris Classifier" in r.text


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client: TestClient) -> None:
    r = client.post(
        "/predict",
        json={"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    )
    j = r.json()
    assert r.status_code == 200
    assert j["label"] == "setosa"
    assert abs(sum(j["probabilities"].values()) - 1) < 1e-6


def test_predict_invalid(client: TestClient) -> None:
    r = client.post("/predict", json={"sepal_length": -1})
    assert r.status_code == 422
