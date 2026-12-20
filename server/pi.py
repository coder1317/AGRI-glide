"""Single worker for loopback, direct Ethernet and the exhibition AP."""
import os
import socket
import subprocess
from contextlib import ExitStack

import uvicorn


def exhibition_active():
    profile = os.getenv("AGRIGLIDE_AP_UUID")
    if not profile:
        return False
    active = subprocess.run(
        ["nmcli", "-g", "GENERAL.CON-UUID", "device", "show", "wlan0"],
        capture_output=True, text=True, timeout=10,
    )
    return active.returncode == 0 and active.stdout.strip() == profile


def listeners(stack, exhibition):
    sockets = [stack.enter_context(socket.create_server(("127.0.0.1", 8000)))]
    # Linux IP_FREEBIND lets the Pi boot without an Ethernet cable.
    eth = stack.enter_context(socket.socket())
    eth.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    eth.setsockopt(socket.IPPROTO_IP, getattr(socket, "IP_FREEBIND", 15), 1)
    eth.bind(("10.42.5.2", 8000))
    eth.listen()
    sockets.append(eth)
    if exhibition:
        ap = stack.enter_context(socket.create_server(("10.42.0.1", 8000)))
        sockets.append(ap)
    return sockets


def main():
    if not os.environ.get("AGRIGLIDE_SENSOR_KEYS"):
        raise SystemExit("Network access requires sensor write authentication")
    config = uvicorn.Config("server.app:app", workers=1, proxy_headers=False)
    with ExitStack() as stack:
        uvicorn.Server(config).run(sockets=listeners(stack, exhibition_active()))


if __name__ == "__main__":
    main()
