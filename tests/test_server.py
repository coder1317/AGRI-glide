import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from server.app import app

def test_health():
    c=TestClient(app)
    r=c.get("/health")
    assert r.status_code==200
    assert "model_loaded" in r.json()

def test_index():
    c=TestClient(app)
    r=c.get("/")
    assert r.status_code==200
    assert "AGRI-GLIDE" in r.text

if __name__=="__main__":
    test_health(); print("PASS health")
    test_index(); print("PASS index")

def test_crop_form_and_unknown_response():
    import cv2
    import numpy as np
    from unittest.mock import patch
    img = np.zeros((64,64,3), dtype=np.uint8)
    img[:,:,1] = np.random.default_rng(42).integers(90,220,(64,64))
    files = {"file": ("leaf.png", cv2.imencode(".png", img)[1].tobytes(), "image/png")}
    with patch("server.app.pipeline", None), TestClient(app) as client:
        assert not client.post("/api/predict", files=files).json()["success"]
        response = client.post("/api/predict", files=files, data={"crop":"tomato"})
        assert response.json()["success"]
