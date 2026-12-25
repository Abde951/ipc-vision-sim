"""Durable run and piece telemetry shared by the simulator and local HMI."""

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

DB_PATH = Path(__file__).resolve().parents[1] / "hmi_log" / "inspections.db"
RESULT_FIELDS = (
    "decision", "score", "preproc_ms", "infer_ms", "postproc_ms", "total_ms",
    "queue_depth", "reject_image_path",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Telemetry:
    def __init__(self, path=DB_PATH):
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS analytics_runs (
                    run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
                    heartbeat_at TEXT NOT NULL, status TEXT NOT NULL,
                    mode TEXT NOT NULL, config_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analytics_pieces (
                    run_id TEXT NOT NULL REFERENCES analytics_runs(run_id),
                    piece_id INTEGER NOT NULL CHECK (piece_id > 0),
                    generated_at TEXT NOT NULL, resolved_at TEXT, source_name TEXT NOT NULL,
                    brightness_factor REAL,
                    ground_truth TEXT CHECK (ground_truth IN ('OK', 'NOK')),
                    state TEXT NOT NULL CHECK (state IN ('pending', 'dropped', 'inspected')),
                    decision TEXT CHECK (decision IN ('OK', 'NOK')), score REAL,
                    preproc_ms REAL, infer_ms REAL, postproc_ms REAL, total_ms REAL,
                    queue_depth INTEGER, reject_image_path TEXT,
                    PRIMARY KEY (run_id, piece_id)
                );
                CREATE INDEX IF NOT EXISTS analytics_piece_date
                    ON analytics_pieces(run_id, generated_at, piece_id);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def start(self, config, mode="repeated_images", run_id=None):
        timestamp = utc_now()
        run_id = run_id or str(uuid4())
        serialized = json.dumps(config, sort_keys=True, allow_nan=False)
        with self.connect() as db:
            db.execute("""
                INSERT INTO analytics_runs
                (run_id, started_at, heartbeat_at, status, mode, config_json)
                VALUES (?, ?, ?, 'running', ?, ?) ON CONFLICT(run_id) DO NOTHING
            """, (run_id, timestamp, timestamp, mode, serialized))
            saved = db.execute(
                "SELECT mode, config_json FROM analytics_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if (saved["mode"], saved["config_json"]) != (mode, serialized):
                raise ValueError("The run ID already has a different configuration")
        return run_id

    def generated(self, run_id, piece_id, source_name, ground_truth=None,
                  generated_at=None, brightness_factor=None):
        timestamp = generated_at or utc_now()
        if brightness_factor is not None and (
            not math.isfinite(brightness_factor) or brightness_factor < 0
        ):
            raise ValueError("Brightness must be finite and nonnegative")
        with self.connect() as db:
            db.execute("""
                INSERT INTO analytics_pieces
                    (run_id, piece_id, generated_at, source_name, ground_truth, brightness_factor, state)
                SELECT run_id, ?, ?, ?, ?, ?, 'pending' FROM analytics_runs
                WHERE run_id = ? AND status = 'running'
                ON CONFLICT(run_id, piece_id) DO NOTHING
            """, (piece_id, timestamp, source_name, ground_truth, brightness_factor, run_id))
            saved = db.execute("""
                SELECT source_name, ground_truth, brightness_factor FROM analytics_pieces
                WHERE run_id = ? AND piece_id = ?
            """, (run_id, piece_id)).fetchone()
            if saved is None or tuple(saved) != (source_name, ground_truth, brightness_factor):
                raise ValueError("Unknown or closed run, or conflicting piece identity")
            self._heartbeat(db, run_id)

    def resolve(self, run_id, piece_id, state, *, decision=None, score=None,
                preproc_ms=None, infer_ms=None, postproc_ms=None, total_ms=None,
                queue_depth=None, reject_image_path=None):
        values = (decision, score, preproc_ms, infer_ms, postproc_ms, total_ms,
                  queue_depth, reject_image_path)
        if state == "inspected":
            if decision not in ("OK", "NOK") or score is None or not math.isfinite(score):
                raise ValueError("An inspected piece requires a valid decision and score")
            if any(value is not None and (not math.isfinite(value) or value < 0)
                   for value in (preproc_ms, infer_ms, postproc_ms, total_ms, queue_depth)):
                raise ValueError("Timing and queue data must be finite and nonnegative")
        elif state != "dropped" or any(value is not None for value in values):
            raise ValueError("Dropped pieces cannot have inspection results")
        with self.connect() as db:
            outcome = db.execute("""
                UPDATE analytics_pieces SET state = ?, resolved_at = ?, decision = ?,
                    score = ?, preproc_ms = ?, infer_ms = ?, postproc_ms = ?, total_ms = ?,
                    queue_depth = ?, reject_image_path = ?
                WHERE run_id = ? AND piece_id = ? AND state = 'pending'
                  AND EXISTS (SELECT 1 FROM analytics_runs WHERE run_id = ? AND status = 'running')
            """, (state, utc_now(), *values, run_id, piece_id, run_id))
            if outcome.rowcount == 0:
                saved = db.execute("""
                    SELECT state, decision, score, preproc_ms, infer_ms, postproc_ms, total_ms,
                        queue_depth, reject_image_path FROM analytics_pieces
                        WHERE run_id = ? AND piece_id = ?
                """, (run_id, piece_id)).fetchone()
                if (saved is None or tuple(saved)[:-1] != (state, *values[:-1])
                        or reject_image_path is not None and saved["reject_image_path"] != reject_image_path):
                    raise ValueError("Unknown piece or conflicting terminal result")
            self._heartbeat(db, run_id)

    def attach_snapshot(self, run_id, piece_id, reject_image_path):
        with self.connect() as db:
            db.execute("""
                UPDATE analytics_pieces SET reject_image_path = ? WHERE run_id = ?
                AND piece_id = ? AND decision = 'NOK' AND reject_image_path IS NULL
            """, (reject_image_path, run_id, piece_id))

    def finish(self, run_id, status):
        if status not in ("completed", "interrupted", "failed"):
            raise ValueError("Invalid run status")
        with self.connect() as db:
            db.execute("""
                UPDATE analytics_runs SET status = ?, ended_at = ?, heartbeat_at = ?
                WHERE run_id = ? AND status = 'running'
            """, (status, utc_now(), utc_now(), run_id))

    @staticmethod
    def _heartbeat(db, run_id):
        db.execute("""
            UPDATE analytics_runs SET heartbeat_at = ? WHERE run_id = ? AND status = 'running'
        """, (utc_now(), run_id))

    def runs(self, db):
        result = []
        for row in db.execute("SELECT * FROM analytics_runs ORDER BY started_at DESC"):
            run = dict(row)
            run["config"] = json.loads(run.pop("config_json"))
            result.append(run)
        return result

    def pieces(self, db, run_id, start=None, end=None):
        return [dict(row) for row in db.execute("""
            SELECT * FROM analytics_pieces WHERE run_id = ?
                AND (? IS NULL OR generated_at >= ?)
                AND (? IS NULL OR generated_at < ?)
            ORDER BY generated_at, piece_id
        """, (run_id, start, start, end, end))]
