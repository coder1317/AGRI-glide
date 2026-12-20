import sys, time
from collections import OrderedDict
from threading import Lock
from uuid import uuid4
import torch
from pathlib import Path
from contextlib import asynccontextmanager
from html import escape
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from config import Config
from inference.automatic import load_pipeline
from server.camera import camera, camera_router
from server.sensors import SensorStore, router as sensor_router
from models.deviation import KNOWN_VERSION

pipeline = None
details = OrderedDict()
inference_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    global pipeline
    app.state.sensors = SensorStore.from_env()
    pipeline = load_pipeline()
    try:
        yield
    finally:
        camera.close()
        details.clear()
        pipeline = None


app = FastAPI(title="AGRI-GLIDE", lifespan=lifespan)
app.include_router(sensor_router)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"))


@app.get("/leaf.jpg")
def leaf_photo():
    return FileResponse(Path(__file__).resolve().parents[1] / "assets/hackathon/hero_leaf.jpg")


INDEX_HTML = (Path(__file__).parent / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "ok" if pipeline and pipeline.loaded else "unavailable",
            "models": pipeline.versions if pipeline else {},
            "device": str(pipeline.device) if pipeline else None,
            "threads": torch.get_num_threads(),
            "model_loaded": pipeline.loaded if pipeline else False,
            "load_error": pipeline.load_error if pipeline else "not initialized",
            "time": time.time()}

@app.get("/", response_class=HTMLResponse)
def index():
    options = ""
    version = "Models unavailable"
    if pipeline and pipeline.loaded and pipeline.version == KNOWN_VERSION:
        crops = sorted({label.partition("___")[0] for label in pipeline.label_map.values()})
        options = "".join(f'<option value="{escape(c)}">{escape(c.replace("_", " "))}</option>'
                          for c in crops)
        version = f"AGRINet · {KNOWN_VERSION} · Epoch {escape(str(pipeline.epoch))}"
    return HTMLResponse(INDEX_HTML.replace("__OPTIONS__", options).replace("__VERSION__", version))


def process(file, crop=None, *, identify_only=False):
    if not pipeline or not pipeline.loaded:
        raise HTTPException(503, "Models unavailable")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Upload an image file.")
    limit = 10 * 1024 * 1024
    contents = file.file.read(limit + 1)
    if len(contents) > limit:
        raise HTTPException(413, "Image too large (max 10MB).")
    if len(contents) < 100:
        raise HTTPException(400, "Image too small/empty.")
    return infer(contents, crop, identify_only=identify_only)


def infer(contents, crop, *, identify_only):
    if not pipeline or not pipeline.loaded:
        raise HTTPException(503, "Models unavailable")
    with inference_lock:
        result = pipeline.predict(contents, crop=crop, identify_only=identify_only)
        if not result["success"]:
            raise HTTPException(422, result["error"])
        if not identify_only:
            key = uuid4().hex
            result["prediction_id"] = key
            details[key] = result
            if len(details) > 64:
                details.popitem(last=False)
        return result


app.include_router(camera_router(infer))


@app.post("/api/identify")
def identify(file: UploadFile = File(...)):
    return process(file, identify_only=True)


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), crop: str = Form("")):
    return process(file, crop)


@app.get("/api/predictions/{prediction_id}")
def prediction_details(prediction_id: str):
    result = details.get(prediction_id)
    if result is None:
        raise HTTPException(404, "Unknown or expired prediction")
    return result


@app.post("/api/predict")
def predict(file: UploadFile = File(...), crop: str = Form("")):
    """Compatibility route for clients requiring explicit crop selection."""
    if not crop:
        return dict(success=False, accepted=False, error="Select a known crop before analysis")
    return process(file, crop)


@app.get("/api/status")
def status():
    return {"model_loaded": pipeline.loaded if pipeline else False,
            "load_error": pipeline.load_error if pipeline else None,
            "num_classes": len(pipeline.label_map) if pipeline else 0}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("server.app:app", host=Config.HOST, port=Config.PORT, log_level="info")
