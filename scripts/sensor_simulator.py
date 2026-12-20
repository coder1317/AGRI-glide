"""Loopback-only demo with its own temporary database and no outbound HTTP."""
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from fastapi import FastAPI

from server.sensors import INTERVAL, Reading, SensorStore, read_router


def emit(db, tick):
    for i in (1, 2):
        db.insert(Reading(node_id=f"SIM_{i:02}", temperature_c=25 + i + tick % 10 / 10,
                          humidity_pct=60 + i, soil_moisture_pct=40 + tick % 5,
                          soil_raw=2400 + i if i == 1 else None))


@asynccontextmanager
async def lifespan(app):
    with TemporaryDirectory(prefix="agriglide-sim-") as temp:
        db = SensorStore(Path(temp) / "simulation.sqlite3", simulated=True)
        app.state.sensors = db
        stop = Event()
        emit(db, 0)

        def generate():
            tick = 0
            while not stop.wait(INTERVAL):
                tick += 1
                emit(db, tick)

        worker = Thread(target=generate, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join()


app = FastAPI(title="AGRI-GLIDE simulated telemetry only", lifespan=lifespan)
app.include_router(read_router, prefix="/api/v1/sensors")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
