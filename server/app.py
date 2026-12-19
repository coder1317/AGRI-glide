import os, sys, time, json
from pathlib import Path
from contextlib import asynccontextmanager
from html import escape
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
from config import Config
from inference.pipeline import InferencePipeline
from models.deviation import KNOWN_VERSION

pipeline = None
@asynccontextmanager
async def lifespan(app):
    global pipeline
    print("[SERVER] starting up, loading pipeline...")
    pipeline = InferencePipeline()
    print(f"[SERVER] pipeline loaded={pipeline.loaded} err={pipeline.load_error}")
    yield
    print("[SERVER] shutting down")

app = FastAPI(title="AGRI-GLIDE Rebuilt", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

INDEX_HTML = (Path(__file__).parent / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status":"ok","model_loaded": pipeline.loaded if pipeline else False,
            "load_error": pipeline.load_error if pipeline else "not initialized",
            "time": time.time()}

@app.get("/", response_class=HTMLResponse)
def index():
    status = "loaded" if (pipeline and pipeline.loaded) else "unloaded"
    html = INDEX_HTML.replace("__STATUS__", status)
    control = '<label>Known crop for legacy models <input id="crop"></label>'
    if pipeline and pipeline.loaded and pipeline.version == KNOWN_VERSION:
        crops = sorted({label.partition("___")[0] for label in pipeline.label_map.values()})
        options = "".join(f'<option value="{escape(c)}">{escape(c.replace("_", " "))}</option>'
                          for c in crops)
        control = (f'<p>AGRINet · {KNOWN_VERSION} · Epoch {escape(str(pipeline.epoch))}</p>'
                   '<label>Known crop <select id="crop" required>'
                   '<option value="">Select a crop</option>' + options + '</select></label>'
                   '<p>Choose the actual crop before uploading a single leaf. '
                   'Experimental predictions depend on this choice.</p>')
    return HTMLResponse(html.replace("__CROP_CONTROL__", control))

@app.post("/api/predict")
async def predict(file: UploadFile = File(...), crop: str = Form("")):
    if not pipeline or not pipeline.loaded:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {pipeline.load_error if pipeline else 'init'}")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file.")
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bad image: {e}")
    if len(contents) > 10*1024*1024:
        raise HTTPException(status_code=413, detail="Image too large (max 10MB).")
    if len(contents) < 100:
        raise HTTPException(status_code=400, detail="Image too small/empty.")
    try:
        result = pipeline.predict(contents, crop=crop)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    return result

@app.get("/api/status")
def status():
    return {"model_loaded": pipeline.loaded if pipeline else False,
            "load_error": pipeline.load_error if pipeline else None,
            "num_classes": len(pipeline.label_map) if pipeline else 0}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("server.app:app", host=Config.HOST, port=Config.PORT, log_level="info")
