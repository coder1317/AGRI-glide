"""Single-owner, headless Hawkeye service. Serialize calls in the application."""
import time
from pathlib import Path

from PIL import Image
from picamera2 import Picamera2


class CameraService:
    def __init__(self, resolution=(1920, 1080)):
        self.resolution = resolution
        self.camera = self.size = None

    @staticmethod
    def detect():
        return Picamera2.global_camera_info()

    def open(self):
        if self.camera is None:
            for index, info in enumerate(self.detect()):
                if info.get("Model", "").lower().replace("-", "_") == "arducam_64mp":
                    self.camera = Picamera2(index)
                    break
            else:
                raise RuntimeError("Hawkeye arducam_64mp unavailable")
        return self

    def configure(self, size):
        self.open()
        if self.size == size:
            return
        cam = self.camera
        if self.size:
            cam.stop()
            self.size = None
        # Picamera2 BGR888 exposes RGB bytes on little-endian Pi systems.
        config = cam.create_still_configuration(
            main={"size": size, "format": "BGR888"}, raw=None, buffer_count=1,
            queue=False)
        cam.configure(config)
        cam.start()
        self.size = size
        time.sleep(1)

    def autofocus(self):
        self.configure(self.size or self.resolution)
        cam = self.camera
        if not {"AfMode", "AfTrigger"} <= cam.camera_controls.keys():
            return None
        return cam.wait(cam.autofocus_cycle(wait=False), timeout=15)

    def rgb(self, resolution=None):
        size = resolution or self.resolution
        for attempt in range(2):
            try:
                self.configure(size)
                frame = self.camera.wait(self.camera.capture_array(wait=False), timeout=30)
                if frame.shape != (size[1], size[0], 3):
                    raise ValueError(f"Unexpected frame shape {frame.shape}")
                return frame
            except (RuntimeError, OSError):
                self.close()
                if attempt:
                    raise
                time.sleep(0.5)

    def preview(self):
        return self.rgb((640, 480))

    def jpeg(self, path, resolution=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.rgb(resolution)).save(path, "JPEG", quality=93)
        return path

    def close(self):
        cam, self.camera, self.size = self.camera, None, None
        if cam is not None:
            cam.close()

    __enter__ = open

    def __exit__(self, *args):
        self.close()
