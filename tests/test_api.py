from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_service_name():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["service"] == "waste-detection-api"


def test_models():
    response = client.get("/models")

    assert response.status_code == 200
    assert isinstance(response.json(), list)
    assert len(response.json()) > 0
    assert response.json()[0]["alias"] == "production"


def test_invalid_model_name():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
        data={
            "latitude": 48.8566,
            "longitude": 2.3522,
            "model_name": "unknown_model",
        },
    )

    assert response.status_code == 422


def test_invalid_latitude():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
        data={
            "latitude": 999,
            "longitude": 2.3522,
            "model_name": "yolov8",
        },
    )

    assert response.status_code == 422