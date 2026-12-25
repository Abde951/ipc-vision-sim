"""Run metrics and transparent diagnostic rules."""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import ceil, floor
from statistics import median


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def percentile(values, percent):
    if not values:
        return None
    values = sorted(values)
    rank = (len(values) - 1) * percent / 100
    lower = floor(rank)
    upper = ceil(rank)
    return values[lower] + (values[upper] - values[lower]) * (rank - lower)


def calculate(records, elapsed):
    inspected = [row for row in records if row["state"] == "inspected"]
    times = [row["total_ms"] for row in inspected if row["total_ms"] is not None]
    nok = sum(row["decision"] == "NOK" for row in inspected)
    dropped = sum(row["state"] == "dropped" for row in records)
    missing = sum(row["state"] == "missing" for row in records)
    pending = len(records) - len(inspected) - dropped - missing
    queue = [row["queue_depth"] for row in inspected if row["queue_depth"] is not None]
    labeled = [row for row in inspected if row["ground_truth"] is not None]
    actual_nok = sum(row["ground_truth"] == "NOK" for row in labeled)
    actual_ok = len(labeled) - actual_nok
    missed = sum(row["ground_truth"] == "NOK" and row["decision"] == "OK" for row in labeled)
    falsely_rejected = sum(row["ground_truth"] == "OK" and row["decision"] == "NOK" for row in labeled)
    return {
        "generated": len(records), "inspected": len(inspected), "uninspected": len(records) - len(inspected),
        "dropped": dropped, "missing": missing, "pending": pending,
        "coverage": ratio(len(inspected), len(records)), "nok": nok,
        "nok_rate": ratio(nok, len(inspected)), "throughput": ratio(len(inspected), elapsed),
        "labeled_inspected": len(labeled), "actual_ok_inspected": actual_ok,
        "actual_nok_inspected": actual_nok, "false_rejects": falsely_rejected,
        "missed_defects": missed, "false_reject_rate": ratio(falsely_rejected, actual_ok),
        "false_accept_rate": ratio(missed, actual_nok),
        "queue_max": max(queue, default=None), "p50": percentile(times, 50),
        "p95": percentile(times, 95), "p99": percentile(times, 99),
    }


def elapsed_seconds(timestamps):
    if len(timestamps) < 2:
        return 0
    return (max(timestamps) - min(timestamps)).total_seconds()


def make_series(records, completed):
    if not records:
        return []
    timestamps = [datetime.fromisoformat(row["generated_at"]) for row in records]
    resolutions = [datetime.fromisoformat(row["resolved_at"]) if row["resolved_at"] else None
                   for row in records]
    anchor = min(timestamps)
    span = elapsed_seconds(timestamps + [stamp for stamp in resolutions if stamp is not None])
    width = max(5, ceil(span / 159))
    last_index = max(0, ceil(span / width) - 1)

    def bucket(timestamp):
        return min(last_index, int((timestamp - anchor).total_seconds() // width))

    buckets = defaultdict(list)
    completions = defaultdict(int)
    for timestamp, resolved, row in zip(timestamps, resolutions, records, strict=True):
        buckets[bucket(timestamp)].append(row)
        if resolved is not None and row["state"] == "inspected":
            completions[bucket(resolved)] += 1
    result = []
    for index in range(last_index + 1):
        window = buckets[index]
        duration = min(width, max(0, span - index * width))
        metrics = calculate(window, duration)
        scores = [row["score"] for row in window if row["score"] is not None]
        result.append({
            "time": (anchor + timedelta(seconds=index * width)).isoformat(),
            "score": median(scores) if scores else None, "throughput": ratio(completions[index], duration),
            "nok_rate": metrics["nok_rate"], "latency": metrics["p95"],
            "queue_depth": metrics["queue_max"], "dropped": metrics["dropped"],
            "coverage": metrics["coverage"], "inspected": metrics["inspected"],
            "completed": completions[index], "generated": metrics["generated"],
            "complete": completed or duration == width,
        })
    return result


def diagnostics(records, metrics, status, config):
    findings = []

    def add(title, detail, level="info"):
        findings.append(dict(title=title, detail=detail, level=level))

    total, inspected, drops, missing = (metrics[name] for name in
                                        ("generated", "inspected", "dropped", "missing"))
    if status in ("stale", "failed", "interrupted") or missing:
        add("Incomplete telemetry", f"{missing} of {total} generated pieces have no outcome. "
            f"Run status is {status}. Missing outcomes have unknown quality.", "warning")
    if drops:
        queue = metrics["queue_max"]
        add("Queue overload", f"{drops} of {total} generated pieces were explicitly evicted; "
            f"peak sampled queue depth was {queue if queue is not None else 'unavailable'}.", "warning")
    stage_values = {name: [r[name] for r in records if r[name] is not None]
                    for name in ("preproc_ms", "infer_ms", "postproc_ms")}
    if all(len(values) >= 5 for values in stage_values.values()):
        stage = max(stage_values, key=lambda name: median(stage_values[name]))
        values = stage_values[stage]
        cadence = config.get("pieces_per_sec")
        budget = 1000 / cadence if cadence else None
        context = f" Target trigger interval is {budget:.0f} ms." if budget else ""
        add("Processing bottleneck", f"{stage.removesuffix('_ms')} had the largest stage median "
            f"({median(values):.1f} ms, n={len(values)}).{context} "
            "Stage timings exclude time waiting in the queue and PLC delivery.")
    if total >= 20:
        midpoint = total // 2
        first, second = records[:midpoint], records[midpoint:]
        first_coverage = ratio(sum(r["state"] == "inspected" for r in first), len(first))
        second_coverage = ratio(sum(r["state"] == "inspected" for r in second), len(second))
        if status != "running" and first_coverage - second_coverage >= 0.1:
            add("Coverage declined", f"Coverage fell from {first_coverage:.0%} (n={len(first)}) "
                f"to {second_coverage:.0%} (n={len(second)}) between the two halves.", "warning")
        threshold = config.get("threshold")
        score_groups = defaultdict(lambda: [[], []])
        for group, half in enumerate((first, second)):
            for row in half:
                if row["score"] is not None:
                    score_groups[row["source_name"]][group].append(row["score"])
        for source, (before, after) in score_groups.items():
            if threshold is not None and min(len(before), len(after)) >= 5:
                change = median(after) - median(before)
                if abs(change) >= max(0.01, abs(threshold) * 0.1):
                    add("Score distribution changed", f"{source} median changed by {change:+.3f} "
                        f"(n={len(before)} then {len(after)}). Source mix is controlled within "
                        "this comparison. A changed score does not establish a cause.", "warning")
    pairs = defaultdict(list)
    for row in records:
        if row.get("brightness_factor") is not None and row["score"] is not None:
            pairs[row["source_name"]].append((row["brightness_factor"], row["score"]))
    for source, values in pairs.items():
        low = [score for brightness, score in values if brightness < 1]
        high = [score for brightness, score in values if brightness > 1]
        if min(len(low), len(high)) >= 5:
            delta = median(high) - median(low)
            if abs(delta) >= max(0.01, abs(config.get("threshold", 0.5)) * 0.05):
                add("Possible lighting sensitivity", f"{source} score medians were {median(low):.3f} "
                    f"below baseline brightness (n={len(low)}) and {median(high):.3f} above "
                    f"baseline (n={len(high)}). This association uses repeated images. "
                    "Confirm on held-out images under controlled lighting.", "warning")
    if not findings:
        add("Limited diagnostic evidence", f"{inspected} inspected pieces of {total} generated. "
            "Score and coverage comparisons require sufficient observations in both windows.")
    return findings


def run_status(run, now=None):
    if run["status"] != "running":
        return run["status"]
    now = now or datetime.now(timezone.utc)
    cadence = run["config"].get("pieces_per_sec") or 1
    deadline = max(60, 3 / cadence)
    age = (now - datetime.fromisoformat(run["heartbeat_at"])).total_seconds()
    return "stale" if age > deadline else "running"


def make_report(run, records):
    status = run_status(run)
    records = [
        {**row, "state": "missing" if row["state"] == "pending" and status != "running" else row["state"]}
        for row in records
    ]
    elapsed = elapsed_seconds([
        datetime.fromisoformat(row[field]) for row in records
        for field in ("generated_at", "resolved_at") if row[field] is not None
    ])
    metrics = calculate(records, elapsed)
    return {
        **run, "status": status, "metrics": metrics,
        "series": make_series(records, status != "running"),
        "diagnostics": diagnostics(records, metrics, status, run["config"]),
        "records": records,
    }
