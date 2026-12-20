from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from server import pi
from server.app import app


def test_dashboard_is_local():
    client = TestClient(app)
    html = client.get("/").text
    for page in ("overview", "analysis", "camera", "deviation", "station", "history", "system"):
        assert f'<section id="{page}"' in html
    for asset in ("dashboard.css", "dashboard.js", "station.js", "camera.js"):
        path = "/static/" + asset
        assert path in html
        response = client.get(path)
        assert response.status_code == 200
        assert "https://" not in response.text and "http://" not in response.text
    assert client.get("/leaf.jpg").headers["content-type"] == "image/jpeg"


def test_hotspot_keeps_loopback_and_disables_proxy_headers(monkeypatch):
    listener, server = MagicMock(), MagicMock()
    monkeypatch.setattr(pi.socket, "create_server", listener)
    monkeypatch.setattr(pi.uvicorn, "Server", server)
    monkeypatch.setenv("AGRIGLIDE_LINK_ADDRESS", "192.168.4.1")
    monkeypatch.delenv("AGRIGLIDE_SENSOR_KEYS", raising=False)
    with pytest.raises(SystemExit):
        pi.main()
    assert not listener.called
    monkeypatch.setenv("AGRIGLIDE_SENSOR_KEYS", '{"test":"fixture"}')
    pi.main()
    assert [call.args[0] for call in listener.call_args_list] == [
        ("127.0.0.1", 8000), ("192.168.4.1", 8000)
    ]
    assert not server.call_args.args[0].proxy_headers
    monkeypatch.setenv("AGRIGLIDE_LINK_ADDRESS", "0.0.0.0")
    with pytest.raises(SystemExit):
        pi.main()
