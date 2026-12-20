"""One Uvicorn process serving loopback and the direct Ethernet link."""
from ipaddress import IPv4Address
import os
import socket
from contextlib import ExitStack

import uvicorn


def main():
    if not os.environ.get("AGRIGLIDE_SENSOR_KEYS"):
        raise SystemExit("Ethernet requires sensor write authentication")
    # A hotspot-only Pi can substitute its Wi-Fi address for the Ethernet link.
    link = IPv4Address(os.environ.get("AGRIGLIDE_LINK_ADDRESS", "10.42.5.2"))
    if link.is_unspecified or link.is_loopback or link.is_multicast or not link.is_private:
        raise SystemExit("Use a private interface address for AGRIGLIDE_LINK_ADDRESS")
    config = uvicorn.Config("server.app:app", workers=1, proxy_headers=False)
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.create_server((host, 8000)))
                   for host in ("127.0.0.1", str(link))]
        uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    main()
