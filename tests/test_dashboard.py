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
    monkeypatch.delenv("AGRIGLIDE_AP_UUID", raising=False)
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
    assert server.call_args.args[0].workers == 1
    assert not server.call_args.args[0].proxy_headers
    monkeypatch.setenv("AGRIGLIDE_LINK_ADDRESS", "0.0.0.0")
    with pytest.raises(SystemExit):
        pi.main()


@pytest.mark.parametrize("profile,active,returncode,expected_ap", [
    (None, "", 0, False),
    ("exhibition", "home", 0, False),
    ("exhibition", "exhibition", 1, False),
    ("exhibition", "exhibition", 0, True),
])
def test_managed_pi_listeners(monkeypatch, profile, active, returncode, expected_ap):
    """Only a matching active wlan0 profile adds the exhibition listener."""
    monkeypatch.delenv("AGRIGLIDE_LINK_ADDRESS", raising=False)
    monkeypatch.delenv("AGRIGLIDE_AP_UUID", raising=False)
    if profile:
        monkeypatch.setenv("AGRIGLIDE_AP_UUID", profile)
    monkeypatch.setenv("AGRIGLIDE_SENSOR_KEYS", '{"test":"fixture"}')
    probe = MagicMock(return_value=pi.subprocess.CompletedProcess(
        [], returncode, stdout=active + "\n"))
    monkeypatch.setattr(pi.subprocess, "run", probe)
    factory, listener, server = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setattr(pi.socket, "socket", factory)
    monkeypatch.setattr(pi.socket, "create_server", listener)
    monkeypatch.setattr(pi.uvicorn, "Server", server)
    pi.main()

    if profile:
        probe.assert_called_once_with(
            ["nmcli", "-g", "GENERAL.CON-UUID", "device", "show", "wlan0"],
            capture_output=True, text=True, timeout=10,
        )
    else:
        probe.assert_not_called()
    eth = factory.return_value.__enter__.return_value
    eth.setsockopt.assert_any_call(pi.socket.IPPROTO_IP, getattr(pi.socket, "IP_FREEBIND", 15), 1)
    eth.bind.assert_called_once_with(("10.42.5.2", 8000))
    eth.listen.assert_called_once_with()
    expected = [("127.0.0.1", 8000)]
    if expected_ap:
        expected.append(("10.42.0.1", 8000))
    assert [call.args[0] for call in listener.call_args_list] == expected
    sockets = server.return_value.run.call_args.kwargs["sockets"]
    assert len(sockets) == len(expected) + 1 and sockets[1] is eth
    assert server.call_args.args[0].workers == 1
    assert not server.call_args.args[0].proxy_headers


@pytest.mark.parametrize("address", ["invalid", "0.0.0.0", "127.0.0.1", "8.8.8.8", "10.42.0.1"])
def test_link_override_cannot_bypass_managed_ap(monkeypatch, address):
    monkeypatch.setenv("AGRIGLIDE_AP_UUID", "exhibition")
    monkeypatch.setenv("AGRIGLIDE_LINK_ADDRESS", address)
    with pytest.raises(SystemExit):
        pi.link_listener(MagicMock())
