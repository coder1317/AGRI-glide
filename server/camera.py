"""Private, single-owner Hawkeye subprocess and authenticated loopback API."""
import asyncio
import os
import secrets
import socket
import subprocess
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

ROOT = Path.home() / "agriglide-camera"
PRIVATE = {"Cache-Control": "no-store"}


def authorize(request: Request):
    key = os.getenv("AGRIGLIDE_CAMERA_KEY", "")
    supplied = request.headers.get("x-camera-key", "")
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or not key or not secrets.compare_digest(key.encode(), supplied.encode())):
        raise HTTPException(403, "Camera access denied")


class Hawkeye:
    def __init__(self):
        self.lock = Lock()
        self.child = None

    def _stop(self):
        if self.child:
            self.link.close()
            try:
                self.child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
            self.child = None

    def close(self):
        with self.lock:
            self._stop()

    def _read(self, size):
        data = bytearray()
        while len(data) < size:
            chunk = self.link.recv(size - len(data))
            if not chunk:
                raise ConnectionError("Camera worker exited")
            data.extend(chunk)
        return bytes(data)

    def request(self, command):
        with self.lock:
            try:
                if self.child is None:
                    self.link, peer = socket.socketpair()
                    self.link.settimeout(55)
                    with peer:
                        fd = peer.fileno()
                        self.child = subprocess.Popen(
                            [ROOT / "with-camera", "/usr/bin/python3", "-B",
                             Path(__file__).with_name("hawkeye.py"), str(fd)],
                            cwd=ROOT, pass_fds=(fd,),
                            env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"})
                self.link.sendall(command)
                size = int.from_bytes(self._read(4))
                if not 0 < size <= 10 * 1024 * 1024:
                    raise OSError("Invalid camera response")
                data = self._read(size)
                if data == b"focus failed":
                    raise HTTPException(503, "Autofocus failed. Reframe and retry.")
                return data
            except OSError as exc:
                self._stop()
                if hasattr(self, "link"):
                    self.link.close()
                raise HTTPException(503, "Camera unavailable") from exc


camera = Hawkeye()


def camera_router(infer):
    router = APIRouter(prefix="/api/v1/camera", dependencies=[Depends(authorize)])
    capture_lock = Lock()
    pending = {}

    @router.get("/status")
    def status():
        camera.request(b"S")
        return dict(ready=True, preview=[640, 360], capture=[1920, 1080])

    @router.get("/preview")
    def preview():
        first = camera.request(b"P")

        async def frames():
            image = first
            while True:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"
                await asyncio.sleep(0.1)
                try:
                    image = await run_in_threadpool(camera.request, b"P")
                except HTTPException:
                    return

        return StreamingResponse(frames(), headers=PRIVATE,
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @router.get("/still/{capture_id}")
    def still(capture_id: str):
        with capture_lock:
            image = pending.get(capture_id)
        if image is None:
            raise HTTPException(404, "Unknown or expired capture")
        return Response(image, media_type="image/jpeg", headers=PRIVATE)

    @router.post("/capture")
    def capture(crop: str = "", capture_id: str = ""):
        with capture_lock:
            if capture_id:
                if capture_id not in pending:
                    raise HTTPException(404, "Unknown or expired capture")
                image = pending[capture_id]
            else:
                image = camera.request(b"C")
                capture_id = uuid4().hex
                pending[capture_id] = image
                if len(pending) > 4:
                    del pending[next(iter(pending))]
            try:
                result = infer(image, crop, identify_only=not crop)
            except HTTPException as exc:
                raise HTTPException(exc.status_code, dict(capture_id=capture_id, error=exc.detail)) from exc
            return dict(result, capture_id=capture_id)

    return router
