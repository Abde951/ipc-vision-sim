import asyncio
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hmi_log.logger import QualityLogger

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
REJECTS_DIR = BASE_DIR / "rejects"
DB_PATH = BASE_DIR / "inspections.db"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
REJECTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="IPC Vision Supervision HMI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/rejects", StaticFiles(directory=REJECTS_DIR), name="rejects")

quality_logger = QualityLogger(db_path=DB_PATH, rejects_dir=REJECTS_DIR)
clients: set[WebSocket] = set()


class InspectionEventPayload(BaseModel):
    piece_id: int
    source_name: str
    decision: str
    score: float
    threshold: float
    preproc_ms: float
    infer_ms: float
    postproc_ms: float
    total_ms: float
    queue_depth: int
    dropped_count: int
    image_path: str | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/recent")
async def get_recent(limit: int = 30) -> dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        counts = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN decision = 'OK' THEN 1 ELSE 0 END) AS ok_total,
                SUM(CASE WHEN decision = 'NOK' THEN 1 ELSE 0 END) AS nok_total,
                AVG(total_ms) AS avg_ms
            FROM inspections
            """).fetchone()

    items = [dict(r) for r in rows]
    return {
        "summary": (
            dict(counts)
            if counts
            else {"total": 0, "ok_total": 0, "nok_total": 0, "avg_ms": 0.0}
        ),
        "items": items,
    }


@app.post("/api/ingest")
async def ingest_event(payload: InspectionEventPayload) -> dict[str, Any]:
    from PIL import Image

    reject_rel: str | None = None
    if payload.image_path and Path(payload.image_path).exists():
        img = Image.open(payload.image_path).convert("RGB")
        reject_rel = quality_logger.record(
            piece_id=payload.piece_id,
            source_name=payload.source_name,
            decision=payload.decision,
            score=payload.score,
            threshold=payload.threshold,
            preproc_ms=payload.preproc_ms,
            infer_ms=payload.infer_ms,
            postproc_ms=payload.postproc_ms,
            total_ms=payload.total_ms,
            queue_depth=payload.queue_depth,
            dropped_count=payload.dropped_count,
            image=img,
        )

    event_dict = payload.model_dump()
    event_dict["reject_image_path"] = reject_rel

    dead: list[WebSocket] = []
    for ws in list(clients):
        try:
            await ws.send_json(event_dict)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)

    return {"status": "ok", "reject_image_path": reject_rel}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    clients.add(websocket)
    try:
        while True:
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        clients.discard(websocket)
