import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.camera import camera, camera_router

BASE = "/api/v1/camera"


@pytest.fixture
def api(monkeypatch):
    app = FastAPI()
    calls = []
    monkeypatch.setenv("AGRIGLIDE_CAMERA_KEY", "local-secret")
    monkeypatch.setattr(camera, "request", lambda command: calls.append(command) or b"jpeg")

    def infer(image, crop, *, identify_only):
        calls.append((image, crop, identify_only))
        return {"accepted": False, "gate": {"status": "UNKNOWN"}}

    app.include_router(camera_router(infer))
    return app, calls


def test_camera_private(api, monkeypatch):
    app, calls = api
    headers = {"X-Camera-Key": "local-secret"}
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        assert client.get(BASE + "/status").status_code == 403
        assert client.get(BASE + "/preview").status_code == 403
        assert client.post(BASE + "/capture").status_code == 403
        monkeypatch.delenv("AGRIGLIDE_CAMERA_KEY")
        assert client.get(BASE + "/status", headers=headers).status_code == 403
    monkeypatch.setenv("AGRIGLIDE_CAMERA_KEY", "local-secret")
    with TestClient(app, client=("192.168.1.3", 5000)) as client:
        assert client.get(BASE + "/status", headers=headers).status_code == 403
    assert not calls


def test_confirmation_reuses_capture_and_preserves_rejection(api):
    app, calls = api
    with TestClient(app, client=("127.0.0.1", 5000),
                    headers={"X-Camera-Key": "local-secret"}) as client:
        url = BASE + "/capture"
        first = client.post(url).json()
        still = BASE + "/still/" + first["capture_id"]
        response = client.get(still)
        assert response.content == b"jpeg"
        assert response.headers["cache-control"] == "no-store"
        assert TestClient(app).get(still, headers=client.headers).status_code == 403
        assert TestClient(app, client=("127.0.0.1", 5000)).get(still).status_code == 403
        params = dict(capture_id=first["capture_id"], crop="Apple")
        assert client.post(url, params=params).json() == first
        assert calls == [b"C", (b"jpeg", "", True), (b"jpeg", "Apple", False)]
        for _ in range(4):
            client.post(url)
        assert client.post(url, params=params).status_code == 404
        assert client.get(still).status_code == 404
