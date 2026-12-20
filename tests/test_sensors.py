from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.sensor_simulator import app as simulator
from server import sensors
from server.app import app
from server.sensors import Reading, SensorStore

BASE = "/api/v1/sensors"
DATA = dict(node_id="GROUND_01", temperature_c=28.5, humidity_pct=65.4,
            soil_moisture_pct=42.8, soil_raw=2450)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRIGLIDE_SENSOR_DB", str(tmp_path / "test.db"))
    monkeypatch.delenv("AGRIGLIDE_SENSOR_KEYS", raising=False)
    monkeypatch.setenv("AGRIGLIDE_SENSOR_RETENTION_DAYS", "1")
    api = FastAPI()
    api.include_router(sensors.router)
    api.state.sensors = SensorStore.from_env()
    with TestClient(api, base_url="http://testserver" + BASE + "/") as c:
        yield c


def test_main_server_and_keys(client, monkeypatch):
    monkeypatch.setenv("AGRIGLIDE_SENSOR_KEYS", '{"GROUND_01":"one","GROUND_02":"two"}')
    with TestClient(app) as api:
        url = BASE + "/readings"
        assert api.get("/health").json()["model_loaded"]
        assert api.post(url, json=DATA).status_code == 401
        assert api.post(url, json=DATA, headers={"X-Device-Key": "two"}).status_code == 401
        r = api.post(url, json=DATA, headers={"X-Device-Key": "one"})
        assert r.status_code == 201 and r.json()["timestamp"].endswith("Z")
    assert client.get("latest").json() == [r.json()]


@pytest.mark.parametrize("keys", ["", "{}", '{"a":""}', "invalid"])
def test_bad_key_config(client, monkeypatch, keys):
    monkeypatch.setenv("AGRIGLIDE_SENSOR_KEYS", keys)
    with pytest.raises(ValueError):
        SensorStore.from_env()


@pytest.mark.parametrize("changes", [
    {"humidity_pct": 101}, {"temperature_c": -51}, {"soil_raw": 4096},
    {"soil_raw": 1.5}, {"soil_raw": True}, {"temperature_c": "25"},
    {"soil_moisture_pct": -1}, {"node_id": "../bad"}, {"node_id": "sim_02"},
    {"timestamp": "2026-01-01"}, {"simulated": True},
])
def test_invalid(client, changes):
    assert client.post("readings", json=DATA | changes).status_code == 422
    assert client.get("nodes").json() == []


def test_history_status_retention(client, monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    now = start
    monkeypatch.setattr(sensors, "utcnow", lambda: now)
    first = client.post("readings", json=DATA).json()
    now += timedelta(seconds=5)
    second = client.post("readings", json=DATA | {"soil_raw": None}).json()
    assert second["soil_raw"] is None
    empty = dict.fromkeys(DATA)
    empty["node_id"] = "GROUND_02"
    assert client.post("readings", json=empty).status_code == 201
    assert len(client.get("nodes").json()) == len(client.get("latest").json()) == 2
    params = {"node_id": DATA["node_id"]}
    assert client.get("latest", params=params).json() == [second]
    assert client.get("history", params=params | {"limit": 1}).json() == [second]
    assert client.get("history", params={"since": first["timestamp"],
                                         "until": second["timestamp"]}).json() == [first]
    for bad in [{"limit": 0}, {"limit": 1001}, {"since": "2026-01-01T00:00:00"},
                {"since": second["timestamp"], "until": first["timestamp"]}]:
        assert client.get("history", params=bad).status_code == 422
    for age, expected in [(15, "online"), (16, "stale"), (60, "stale"), (61, "offline")]:
        now = start + timedelta(seconds=5+age)
        status = client.get("status", params=params).json()
        assert status["nodes"][0]["status"] == expected
    now += timedelta(days=1)
    assert client.get("history").json() == client.get("latest").json() == []
    assert len(client.get("nodes").json()) == 2
    assert SensorStore.from_env().fetch("SELECT * FROM readings") == []


def test_simulator_isolation(client):
    real = client.post("readings", json=DATA).json()
    with TestClient(simulator) as sim:
        path = simulator.state.sensors.path
        rows = sim.get(BASE + "/latest").json()
        assert len(rows) == 2 and all(row["simulated"] for row in rows)
        assert sim.post(BASE + "/readings", json=DATA).status_code == 404
    assert not path.exists()
    assert client.get("history").json() == [real] and not real["simulated"]


def test_concurrent_writers(client):
    db = SensorStore.from_env()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(db.insert, [Reading(**DATA)] * 20))
    assert len(client.get("history").json()) == 20
    assert client.get("latest").json()[0]["id"] == max(r["id"] for r in results)
