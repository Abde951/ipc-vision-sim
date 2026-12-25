import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from hmi_log.logger import QualityLogger
from quality_analytics.api import router as analytics_router

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
REJECTS_DIR = BASE_DIR / "rejects"
DB_PATH = BASE_DIR / "inspections.db"
ARTIFACTS_DIR = BASE_DIR.parent / "artifacts"

quality_logger = QualityLogger(db_path=DB_PATH, rejects_dir=REJECTS_DIR)

app = FastAPI(title="IPC Vision Supervision HMI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/rejects", StaticFiles(directory=REJECTS_DIR), name="rejects")
app.include_router(analytics_router)

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
Timing = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class InspectionEventPayload(BaseModel):
    piece_id: int = Field(gt=0)
    source_name: str = Field(min_length=1, max_length=255)
    decision: Literal["OK", "NOK"]
    score: FiniteFloat
    threshold: FiniteFloat
    preproc_ms: Timing
    infer_ms: Timing
    postproc_ms: Timing
    total_ms: Timing
    queue_depth: int = Field(ge=0)
    dropped_count: int = Field(ge=0)
    image_path: str | None = Field(default=None, max_length=2048)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/recent")
def get_recent(limit: int = 30) -> dict[str, Any]:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        counts = conn.execute("""
            SELECT COUNT(*) AS total,
                COALESCE(SUM(decision = 'OK'), 0) AS ok_total,
                COALESCE(SUM(decision = 'NOK'), 0) AS nok_total,
                AVG(total_ms) AS avg_ms
            FROM inspections
        """).fetchone()
    return {"summary": dict(counts), "items": [dict(row) for row in rows]}


def optional_snapshot(image_path: str | None) -> Image.Image | None:
    if not image_path:
        return None
    try:
        path = (BASE_DIR.parent / image_path).resolve()
        if not path.is_relative_to(ARTIFACTS_DIR.resolve()):
            return None
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            return None
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        return None


@app.post("/api/ingest")
def ingest_event(payload: InspectionEventPayload) -> dict[str, Any]:
    image = optional_snapshot(payload.image_path) if payload.decision == "NOK" else None
    fields = payload.model_dump(exclude={"image_path"})
    return {"status": "ok", "reject_image_path": quality_logger.record(**fields, image=image)}


def inspection_rows(after: int) -> list[dict]:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(
            "SELECT * FROM inspections WHERE id > ? ORDER BY id LIMIT 100", (after,)
        )]


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        cursor = conn.execute("SELECT COALESCE(MAX(id), 0) FROM inspections").fetchone()[0]
    await websocket.accept()
    try:
        while True:
            rows = await asyncio.to_thread(inspection_rows, cursor)
            for event in rows:
                await websocket.send_json(event)
                cursor = event["id"]
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=0.5)
            except TimeoutError:
                continue
            if message["type"] == "websocket.disconnect":
                return
    except (WebSocketDisconnect, OSError):
        return
