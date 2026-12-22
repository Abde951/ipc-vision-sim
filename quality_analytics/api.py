"""Read-only local analytics routes backed by the simulator's telemetry database."""

import csv
import io
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from quality_analytics.metrics import make_report, run_status
from quality_analytics.store import Telemetry

router = APIRouter()
PAGE = Path(__file__).resolve().parents[1] / "hmi_log" / "static" / "analytics.html"
RunIDs = Annotated[list[str] | None, Query(max_length=8)]


@lru_cache(maxsize=1)
def get_store():
    return Telemetry()


def selection(store, ids, start, end):
    if start and end and start > end:
        raise HTTPException(422, "Start date must be on or before end date")
    if end == date.max:
        raise HTTPException(422, "End date is outside the supported range")
    start_filter = start.isoformat() if start else None
    end_filter = (end + timedelta(days=1)).isoformat() if end else None
    with store.connect() as db:
        db.execute("BEGIN")
        runs = store.runs(db)
        by_id = {run["run_id"]: run for run in runs}
        selected = list(dict.fromkeys(ids)) if ids else [run["run_id"] for run in runs[:1]]
        if any(run_id not in by_id for run_id in selected):
            raise HTTPException(404, "Run not found")
        return [(by_id[run_id], store.pieces(db, run_id, start_filter, end_filter))
                for run_id in selected]


@router.get("/analytics", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@router.get("/api/analytics/runs")
def runs():
    store = get_store()
    with store.connect() as db:
        catalog = store.runs(db)
    return {"runs": [{**run, "status": run_status(run)} for run in catalog]}


@router.get("/api/analytics/report")
def report(run_id: RunIDs = None, start: date | None = None, end: date | None = None):
    return {"runs": [make_report(run, records)
                     for run, records in selection(get_store(), run_id, start, end)]}


CSV_FIELDS = (
    "run_id", "mode", "run_status", "model_id", "threshold", "pieces_per_sec",
    "jitter_brightness", "seed", "piece_id", "generated_at", "resolved_at",
    "source_name", "brightness_factor", "state", "ground_truth", "decision", "score",
    "preproc_ms", "infer_ms", "postproc_ms", "total_ms", "queue_depth", "reject_image_path",
)


def csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


@router.get("/api/analytics/export")
def export(run_id: RunIDs = None, start: date | None = None, end: date | None = None):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for run, records in selection(get_store(), run_id, start, end):
        status = run_status(run)
        for record in records:
            row = {**run["config"], **record, "mode": run["mode"], "run_status": status}
            if status != "running" and row["state"] == "pending":
                row["state"] = "missing"
            writer.writerow({key: csv_cell(value) for key, value in row.items()})
    return Response(
        output.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="quality-inspections.csv"'},
    )
