import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


class QualityLogger:
    """Thread-safe SQLite logger + NOK image archiver for traceability."""

    def __init__(
        self,
        db_path: Path = Path("hmi_log/inspections.db"),
        rejects_dir: Path = Path("hmi_log/rejects"),
    ) -> None:
        self.db_path = db_path
        self.rejects_dir = rejects_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.rejects_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    piece_id INTEGER NOT NULL,
                    source_name TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    preproc_ms REAL NOT NULL,
                    infer_ms REAL NOT NULL,
                    postproc_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    queue_depth INTEGER NOT NULL,
                    dropped_count INTEGER NOT NULL,
                    reject_image_path TEXT
                )
                """)
            conn.commit()

    def record(
        self,
        piece_id: int,
        source_name: str,
        decision: str,
        score: float,
        threshold: float,
        preproc_ms: float,
        infer_ms: float,
        postproc_ms: float,
        total_ms: float,
        queue_depth: int,
        dropped_count: int,
        image: Image.Image,
    ) -> str | None:
        ts_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        reject_rel_path: str | None = None

        if decision == "NOK":
            safe_ts = ts_utc.replace(":", "-").replace("+", "Z")
            filename = f"piece_{piece_id:05d}_{safe_ts}_score_{score:.3f}.png"
            full_path = self.rejects_dir / filename
            image.save(full_path)
            # Store relative path under hmi_log for serving cleanly
            reject_rel_path = f"rejects/{filename}"

        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO inspections (
                        ts_utc, piece_id, source_name, decision, score, threshold,
                        preproc_ms, infer_ms, postproc_ms, total_ms,
                        queue_depth, dropped_count, reject_image_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts_utc,
                        piece_id,
                        source_name,
                        decision,
                        score,
                        threshold,
                        preproc_ms,
                        infer_ms,
                        postproc_ms,
                        total_ms,
                        queue_depth,
                        dropped_count,
                        reject_rel_path,
                    ),
                )
                conn.commit()

        return reject_rel_path
