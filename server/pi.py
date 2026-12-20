"""One Uvicorn process serving loopback and the direct Ethernet link."""
import os
import socket
from contextlib import ExitStack

import uvicorn


def main():
    if not os.environ.get("AGRIGLIDE_SENSOR_KEYS"):
        raise SystemExit("Ethernet requires sensor write authentication")
    config = uvicorn.Config("server.app:app", workers=1, proxy_headers=False)
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.create_server((host, 8000)))
                   for host in ("127.0.0.1", "10.42.5.2")]
        uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    main()
