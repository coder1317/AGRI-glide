"""Run only via with-camera and system Python, with the vendor directory as cwd."""
import io
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from camera_service import CameraService
from PIL import Image


def frame(service, command):
    service.configure(service.resolution)
    if command == b"S":
        return b"ready"
    if command == b"C" and not service.autofocus():
        return b"focus failed"
    image = Image.fromarray(service.rgb())
    if command == b"P":
        image = image.resize((640, 360), Image.Resampling.BILINEAR)
    output = io.BytesIO()
    image.save(output, "JPEG", quality=85 if command == b"P" else 95)
    return output.getvalue()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as link, CameraService() as service:
        while command := link.recv(1):
            data = frame(service, command)
            link.sendall(len(data).to_bytes(4) + data)
