import csv
import io
import queue
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from hmi_log import app as hmi
from hmi_log.logger import QualityLogger
from quality_analytics import api
from quality_analytics.metrics import make_report, percentile
from quality_analytics.store import Telemetry
from vision_engine.run_line import offer_frame


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = self.root / "inspections.db"
        self.store = Telemetry(self.db)

    def test_duplicates_distinct_runs_and_missing_outcomes(self):
        run = self.store.start({"threshold": 0.5}, run_id="first")
        for piece in range(1, 9):
            ts = f"2026-01-03T00:00:0{piece}+00:00"
            self.store.generated(run, piece, "bottle.png", generated_at=ts, brightness_factor=1)
        self.store.generated(run, 1, "bottle.png", brightness_factor=1)
        for piece in (2, 7):
            self.store.resolve(run, piece, "dropped")
            self.store.resolve(run, piece, "dropped")
        for piece, decision in ((1, "OK"), (3, "NOK"), (4, "OK"), (8, "OK")):
            self.store.resolve(run, piece, "inspected", decision=decision, score=0.1)
            self.store.resolve(run, piece, "inspected", decision=decision, score=0.1)
        with self.assertRaises(ValueError):
            self.store.resolve(run, 2, "inspected", decision="OK", score=0.1)
        self.store.finish(run, "interrupted")
        second = self.store.start({}, run_id="second")
        self.store.generated(second, 1, "another.png", ground_truth="NOK")
        with self.store.connect() as db:
            first = next(row for row in self.store.runs(db) if row["run_id"] == run)
            report = make_report(first, self.store.pieces(db, run))
        for key, value in {
            "generated": 8, "inspected": 4, "dropped": 2, "missing": 2, "coverage": 0.5,
            "nok": 1, "nok_rate": 0.25, "p95": None,
        }.items():
            self.assertEqual(report["metrics"][key], value, key)
        self.assertIsNone(report["records"][0]["ground_truth"])
        self.assertEqual(report["records"][4]["state"], "missing")
        self.assertIsNone(report["records"][4]["decision"])

    def test_throughput_includes_drain_and_truth_ignores_drops(self):
        run = self.store.start({"threshold": 0.5}, run_id="cadence")
        self.store.generated(run, 1, "good.png", "OK", "2026-01-03T00:00:00+00:00")
        self.store.generated(run, 2, "defect.png", "NOK", "2026-01-03T00:00:01+00:00")
        self.store.generated(run, 3, "defect.png", "NOK", "2026-01-03T00:00:02+00:00")
        with patch("quality_analytics.store.utc_now", return_value="2026-01-03T00:00:03+00:00"):
            self.store.resolve(run, 1, "inspected", decision="NOK", score=0.8)
            self.store.resolve(run, 2, "dropped")
        with patch("quality_analytics.store.utc_now", return_value="2026-01-03T00:00:05+00:00"):
            self.store.resolve(run, 3, "inspected", decision="OK", score=0.2)
            self.store.finish(run, "completed")
        with self.store.connect() as db:
            report = make_report(self.store.runs(db)[0], self.store.pieces(db, run))
        self.assertEqual(report["metrics"]["throughput"], 0.4)
        self.assertEqual(report["series"][0]["throughput"], 0.4)
        self.assertEqual(report["metrics"]["false_reject_rate"], 1)
        self.assertEqual(report["metrics"]["false_accept_rate"], 1)
        self.assertEqual(report["metrics"]["actual_nok_inspected"], 1)

    def test_strict_validation_and_snapshot_retry(self):
        run = self.store.start({})
        self.store.generated(run, 1, "sample.png")
        with self.assertRaises(ValueError):
            self.store.resolve(run, 1, "inspected", decision="NOK", score=float("nan"))
        self.store.resolve(run, 1, "inspected", decision="NOK", score=0.5)
        self.store.attach_snapshot(run, 1, "rejects/demo.png")
        self.store.resolve(run, 1, "inspected", decision="NOK", score=0.5)
        with self.store.connect() as db:
            record = self.store.pieces(db, run)[0]
        self.assertEqual(record["reject_image_path"], "rejects/demo.png")

    def test_stale_and_live_runs(self):
        run = self.store.start({"pieces_per_sec": 1})
        self.store.generated(run, 1, "sample.png")
        with self.store.connect() as db:
            current = self.store.runs(db)[0]
            rows = self.store.pieces(db, run)
        self.assertEqual(make_report(current, rows)["metrics"]["pending"], 1)
        current["heartbeat_at"] = "2026-01-01T00:00:00+00:00"
        stale = make_report(current, rows)
        self.assertEqual(stale["status"], "stale")
        self.assertEqual(stale["metrics"]["missing"], 1)
        self.assertEqual(stale["metrics"]["coverage"], 0)
        self.assertIsNone(stale["metrics"]["nok_rate"])

    def test_legacy_migration_and_cumulative_reset_not_in_analytics(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript("""
                CREATE TABLE inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_utc TEXT NOT NULL,
                    piece_id INTEGER NOT NULL, source_name TEXT NOT NULL, decision TEXT NOT NULL,
                    score REAL NOT NULL, threshold REAL NOT NULL, preproc_ms REAL NOT NULL,
                    infer_ms REAL NOT NULL, postproc_ms REAL NOT NULL, total_ms REAL NOT NULL,
                    queue_depth INTEGER NOT NULL, dropped_count INTEGER NOT NULL,
                    reject_image_path TEXT
                );
                INSERT INTO inspections VALUES
                    (1, '2026-01-01', 1, 'x.png', 'NOK', 1, 0.5, 1, 1, 1, 3, 0, 20, NULL),
                    (2, '2026-01-01', 2, 'x.png', 'OK', 0, 0.5, 1, 1, 1, 3, 0, 1, NULL);
            """)
        QualityLogger(self.db, self.root / "rejects")
        QualityLogger(self.db, self.root / "rejects")
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM inspections").fetchone()[0], 2)
            self.assertEqual(self.store.runs(db), [])

    def test_report_and_export_use_same_selected_rows(self):
        from datetime import date

        run = self.store.start({"threshold": 0.5})
        self.store.generated(run, 1, "=example.png", generated_at="2026-01-01T00:00:00+00:00")
        self.store.generated(run, 2, "outside.png", generated_at="2026-01-02T00:00:00+00:00")
        self.store.finish(run, "completed")
        day = date(2026, 1, 1)
        with patch.object(api, "get_store", return_value=self.store):
            response = api.report([run, run], day, day)
            output = api.export([run], day, day)
        self.assertEqual(len(response["runs"]), 1)
        self.assertEqual(response["runs"][0]["records"][0]["state"], "missing")
        rows = list(csv.DictReader(io.StringIO(output.body.decode())))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["piece_id"], "1")
        self.assertEqual(rows[0]["source_name"], "'=example.png")
        self.assertEqual(rows[0]["state"], "missing")

    def test_ingest_persists_missing_image(self):
        logger = QualityLogger(self.db, self.root / "rejects")
        payload = hmi.InspectionEventPayload(
            piece_id=1, source_name="sample.png", decision="NOK", score=0.7,
            threshold=0.5, preproc_ms=1, infer_ms=2, postproc_ms=0, total_ms=3,
            queue_depth=0, dropped_count=0, image_path="artifacts/absent.png",
        )
        with patch.object(hmi, "quality_logger", logger):
            self.assertEqual(hmi.ingest_event(payload), {"status": "ok", "reject_image_path": None})
        with self.store.connect() as db:
            self.assertEqual(tuple(db.execute(
                "SELECT decision, score, reject_image_path FROM inspections"
            ).fetchone()), ("NOK", 0.7, None))

    def test_percentiles_and_actual_eviction(self):
        self.assertEqual(percentile([], 95), None)
        self.assertAlmostEqual(percentile([10, 20, 30], 95), 29)
        frames = queue.Queue(maxsize=1)
        self.assertIsNone(offer_frame(frames, "first"))
        self.assertEqual(offer_frame(frames, "second"), "first")
        self.assertEqual(frames.get_nowait(), "second")


if __name__ == "__main__":
    unittest.main()
