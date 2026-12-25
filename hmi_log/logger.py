import logging
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

LOG = logging.getLogger(__name__)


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
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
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
            columns = {row[1] for row in conn.execute("PRAGMA table_info(inspections)")}
            if "run_id" not in columns:
                conn.execute("ALTER TABLE inspections ADD COLUMN run_id TEXT")
            conn.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS inspections_run_piece
                ON inspections(run_id, piece_id)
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
        image: Image.Image | None = None,
        run_id: str | None = None,
    ) -> str | None:
        ts_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        reject_rel_path: str | None = None

        with self._lock, closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if run_id is not None:
                saved = conn.execute(
                    "SELECT reject_image_path FROM inspections WHERE run_id = ? AND piece_id = ?",
                    (run_id, piece_id),
                ).fetchone()
                if saved is not None:
                    return saved[0]
            if decision == "NOK" and image is not None:
                safe_ts = ts_utc.replace(":", "-").replace("+", "Z")
                filename = f"piece_{piece_id:05d}_{safe_ts}_score_{score:.3f}.png"
                full_path = self.rejects_dir / filename
                try:
                    image.save(full_path)
                    reject_rel_path = f"rejects/{filename}"
                except OSError:
                    LOG.warning("Could not save snapshot for piece %s", piece_id, exc_info=True)
            conn.execute(
                """
                INSERT INTO inspections (
                    ts_utc, piece_id, source_name, decision, score, threshold,
                    preproc_ms, infer_ms, postproc_ms, total_ms,
                    queue_depth, dropped_count, reject_image_path, run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    run_id,
                ),
            )

        return reject_rel_path
