"""Ground telemetry, independent of the image inference pipeline."""
import json
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

INTERVAL = 5
DEFAULT_DB = Path(__file__).resolve().parents[1] / "var" / "sensors.sqlite3"
NodeId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Percent = Annotated[float, Field(ge=0, le=100)]
Token = Annotated[str, Field(pattern=r"^[!-~]{1,256}$")]


class Reading(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    node_id: NodeId
    temperature_c: Annotated[float, Field(ge=-50, le=100)] | None
    humidity_pct: Percent | None
    soil_moisture_pct: Percent | None
    soil_raw: Annotated[int, Field(ge=0, le=4095)] | None


def stamp(value):
    return value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def utcnow():
    return datetime.now(UTC)


class SensorStore:
    @classmethod
    def from_env(cls):
        keys = None
        if "AGRIGLIDE_SENSOR_KEYS" in os.environ:
            try:
                keys = TypeAdapter(dict[NodeId, Token]).validate_python(
                    json.loads(os.environ["AGRIGLIDE_SENSOR_KEYS"]))
                if not keys:
                    raise ValueError
            except ValueError:
                raise ValueError("Expected a nonempty AGRIGLIDE_SENSOR_KEYS JSON object") from None
        return cls(Path(os.getenv("AGRIGLIDE_SENSOR_DB", DEFAULT_DB)),
                   int(os.getenv("AGRIGLIDE_SENSOR_RETENTION_DAYS", "30")), keys)

    def __init__(self, path, days=30, keys=None, *, simulated=False):
        if not 1 <= days <= 3650:
            raise ValueError("Sensor retention must be 1–3650 days")
        self.path = path
        self.retention = timedelta(days=days)
        self.keys = keys
        self.simulated = simulated
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                    temperature_c REAL, humidity_pct REAL,
                    soil_moisture_pct REAL, soil_raw INTEGER
                );
                CREATE INDEX IF NOT EXISTS node_time ON readings(node_id, timestamp, id);
                CREATE INDEX IF NOT EXISTS reading_time ON readings(timestamp, id);
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY, last_seen TEXT NOT NULL, latest_id INTEGER NOT NULL
                );
            """)
            self.prune(db, utcnow())

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def prune(self, db, now):
        db.execute("DELETE FROM readings WHERE timestamp < ?", (stamp(now - self.retention),))

    def insert(self, reading):
        if reading.node_id.upper().startswith("SIM_") != self.simulated:
            raise HTTPException(422, "SIM_ node IDs are reserved for the isolated simulator")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = utcnow()
            data = dict(**reading.model_dump(), timestamp=stamp(now))
            cursor = db.execute("""
                INSERT INTO readings(node_id,timestamp,temperature_c,humidity_pct,soil_moisture_pct,soil_raw)
                VALUES (:node_id,:timestamp,:temperature_c,:humidity_pct,:soil_moisture_pct,:soil_raw)
            """, data)
            db.execute("""
                INSERT INTO nodes VALUES (?,?,?)
                ON CONFLICT(node_id) DO UPDATE SET
                    last_seen=excluded.last_seen, latest_id=excluded.latest_id
            """, (reading.node_id, data["timestamp"], cursor.lastrowid))
            self.prune(db, now)
            return dict(data, id=cursor.lastrowid, simulated=self.simulated)

    def fetch(self, sql, params=()):
        with closing(self.connect()) as db:
            return [dict(row, simulated=self.simulated) for row in db.execute(sql, params)]


router = APIRouter(prefix="/api/v1/sensors", tags=["Ground sensors"])
read_router = APIRouter()


def store(request: Request) -> SensorStore:
    return request.app.state.sensors


Database = Annotated[SensorStore, Depends(store)]


@router.post("/readings", status_code=201)
def post_reading(reading: Reading, db: Database, x_device_key: str | None = Header(None)):
    if db.keys is not None:
        expected = db.keys.get(reading.node_id)
        if not expected or not secrets.compare_digest(expected.encode(), (x_device_key or "").encode()):
            raise HTTPException(401, "Invalid device credentials")
    return db.insert(reading)


@read_router.get("/latest")
def latest(db: Database, node_id: NodeId | None = None):
    sql = """SELECT r.* FROM nodes n JOIN readings r ON r.id=n.latest_id
             WHERE r.timestamp >= ?"""
    params = [stamp(utcnow() - db.retention)]
    if node_id is not None:
        sql += " AND n.node_id=?"
        params.append(node_id)
    return db.fetch(sql + " ORDER BY n.node_id", params)


@read_router.get("/history")
def history(db: Database, node_id: NodeId | None = None, since: AwareDatetime | None = None,
            until: AwareDatetime | None = None, limit: int = Query(100, ge=1, le=1000)):
    if since and until and since >= until:
        raise HTTPException(422, "since must precede until")
    cutoff = utcnow() - db.retention
    sql = "SELECT * FROM readings WHERE timestamp >= ?"
    params = [stamp(max(cutoff, since) if since else cutoff)]
    if until:
        sql += " AND timestamp < ?"
        params.append(stamp(until))
    if node_id is not None:
        sql += " AND node_id=?"
        params.append(node_id)
    return db.fetch(sql + " ORDER BY timestamp DESC, id DESC LIMIT ?", [*params, limit])


@read_router.get("/nodes")
def nodes(db: Database):
    return db.fetch("SELECT node_id,last_seen FROM nodes ORDER BY node_id")


@read_router.get("/status")
def status(db: Database, node_id: NodeId | None = None):
    sql = "SELECT node_id,last_seen FROM nodes"
    rows = db.fetch(sql + " WHERE node_id=?", (node_id,)) if node_id else nodes(db)
    now = utcnow()
    for row in rows:
        age = max(0, (now - datetime.fromisoformat(row["last_seen"])).total_seconds())
        state = "online" if age <= 15 else "stale" if age <= 60 else "offline"
        row.update(age_seconds=age, status=state)
    return dict(timestamp=stamp(now), interval_seconds=INTERVAL, nodes=rows, simulated=db.simulated)


router.include_router(read_router)
