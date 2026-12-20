"""Offline integration checks using the pinned deployment and synthetic input."""
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import server.app as server
from inference.automatic import verified


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as session:
        yield session


def upload(image=None):
    if image is None:
        image = np.zeros((128, 128, 3), np.uint8)
        image[:, :, 1] = np.random.default_rng(9).integers(90, 220, (128, 128))
    return {"file": ("leaf.png", cv2.imencode(".png", image)[1].tobytes(), "image/png")}


def test_verified_startup(client, tmp_path):
    health = client.get("/health").json()
    assert health["device"] == "cpu" and health["threads"] == 4
    assert health["models"]["cropnet"]["epoch"] == 12
    assert health["models"]["agrinet"]["epoch"] == 18
    bad = tmp_path / "wrong.pth"
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest mismatch"):
        verified(bad, health["models"]["agrinet"]["sha256"])


def test_selection_and_details(client):
    files = upload()
    model = server.pipeline
    with patch.object(model.model, "forward", side_effect=AssertionError):
        suggestion = client.post("/api/identify", files=files).json()
    crop = suggestion["predicted_crop"]
    assert len(suggestion["top3_crops"]) == 3
    assert suggestion["top3_crops"][0] == dict(crop=crop, confidence=suggestion["crop_confidence"])
    other = "Tomato" if crop != "Tomato" else "Apple"
    for selected, source in [("", "automatic"), (crop, "confirmed"), (other, "corrected")]:
        result = client.post("/api/analyze", files=files, data={"crop": selected}).json()
        assert result["predicted_crop"] == crop and result["crop_source"] == source
        key = (selected or crop).lower()
        assert result["crop"] == key
        assert len(result["top3"]) == 3
        assert result["timing_ms"]["total"] >= result["timing_ms"]["network"] > 0
        assert result["timing_ms"]["cropnet"] > 0
        expected = model.engine.centers[key]
        np.testing.assert_allclose(list(result["healthy_reference"].values()), expected)
        assert len(result["observed"]) == len(result["deviation_signature"]) == 26
        assert client.get("/api/predictions/" + result["prediction_id"]).json() == result
    assert client.get("/api/predictions/missing").status_code == 404


@pytest.mark.parametrize("label,expected", [
    ("Mango___Healthy", "healthy"), ("Apple___Apple_scab", "diseased"),
    ("Tomato___healthy", "unknown"), (None, "unknown"),
])
def test_gated_labels(client, label, expected):
    model = server.pipeline
    logits = torch.zeros(1, 56)
    if label:
        logits[0, list(model.label_map.values()).index(label)] = 20
    crop = "Mango" if expected == "healthy" else "Apple"
    with patch.object(model.model, "forward", return_value=(logits,)):
        result = client.post("/api/analyze", files=upload(), data={"crop": crop}).json()
    assert result["classification"] == expected
    assert result["accepted"] == ("disease" in result) == (expected != "unknown")
    if not result["accepted"]:
        assert result["gate"]["status"] == "UNKNOWN"


def test_bad_inputs_and_quality(client):
    assert client.post("/api/analyze").status_code == 422
    for mime, code in [("text/plain", 400), ("image/png", 422)]:
        files = {"file": ("bad", b"x"*300, mime)}
        assert client.post("/api/identify", files=files).status_code == code
    assert client.post("/api/analyze", files=upload(), data={"crop": "Rice"}).status_code == 422
    with patch.object(server.pipeline.crop_model, "predict", side_effect=AssertionError):
        result = client.post("/api/analyze", files=upload(np.zeros((128,128,3), np.uint8))).json()
    assert not result["accepted"] and "blurry" in result["quality_reasons"]
    assert "predicted_crop" not in result and "disease" not in result
