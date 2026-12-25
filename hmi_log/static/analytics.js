"use strict";

const byId = id => document.getElementById(id);
const unavailable = "—";
const configNames = {
    model_id: "Model", threshold: "Decision threshold",
    pieces_per_sec: "Line rate (pieces/s)", jitter_brightness: "Brightness jitter", seed: "Random seed"
};
const configFilters = ["model_id", "threshold", "pieces_per_sec", "jitter_brightness"];
const metricNames = {
    generated: "Generated pieces", inspected: "Inspected pieces", uninspected: "Uninspected pieces",
    dropped: "Dropped pieces", missing: "Missing outcomes", pending: "Pending outcomes",
    coverage: "Inspection coverage", nok: "NOK decisions", nok_rate: "NOK rate",
    throughput: "Inspected throughput", queue_max: "Peak queue depth",
    p50: "P50 latency", p95: "P95 processing time", p99: "P99 latency",
    labeled_inspected: "Inspected with ground truth", actual_ok_inspected: "Known good among inspected",
    actual_nok_inspected: "Known defects among inspected", false_rejects: "False rejects",
    missed_defects: "Missed defects", false_reject_rate: "False rejects / known good",
    false_accept_rate: "Missed defects / known defects"
};
const trends = {
    throughput: "Inspected throughput (pieces/s)", nok_rate: "NOK among inspected (%)",
    score: "Median anomaly score", latency: "P95 inspection latency (ms)",
    queue_depth: "Peak sampled queue depth", dropped: "Dropped pieces per window"
};
let catalog = [], report = [], recordRows = [], trendRows = [];
let recordPage = 0, trendPage = 0, reportRequest, catalogRequest;
const pageSize = 12;

function el(tag, value, className) {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    if (className) node.className = className;
    return node;
}

function shown(value) {
    if (value == null || value === "") return unavailable;
    if (typeof value === "object") return JSON.stringify(value);
    return String(value);
}

function number(value, digits = 1) {
    if (!Number.isFinite(value)) return unavailable;
    return value.toLocaleString("en-US", {maximumFractionDigits: digits});
}

function format(key, value) {
    if (!Number.isFinite(value)) return unavailable;
    if (["coverage", "nok_rate", "false_reject_rate", "false_accept_rate"].includes(key)) return number(100 * value, 2) + "%";
    if (key === "throughput") return number(value, 2) + " pcs/s";
    if (["p50", "p95", "p99", "latency"].includes(key) || key.endsWith("_ms")) return number(value, 2) + " ms";
    return number(value, key === "score" ? 4 : 2);
}

function utc(value) {
    const ms = Date.parse(value);
    if (!Number.isFinite(ms)) return unavailable;
    return new Date(ms).toISOString().slice(0, 19).replace("T", " ");
}

function runName(run) {
    const {pieces_per_sec: rate, jitter_brightness: jitter} = run.config || {};
    const speed = rate === 1 ? "1 piece/s" : number(rate, 2) + " pieces/s";
    if (rate === 1 && jitter === 0.05) return "Baseline · " + speed;
    if (rate === 12 && jitter === 0.05) return "Overload · " + speed;
    if (!Number.isFinite(rate)) return "Run";
    return Number.isFinite(jitter)
        ? speed + " · " + number(jitter * 100, 2) + "% jitter"
        : speed;
}

function runLabel(run) {
    return runName(run) + " · " + utc(run.started_at) + " UTC · " + run.status;
}

function coverageCounts(metrics) {
    return number(metrics.inspected, 0) + "/" + number(metrics.generated, 0)
        + " inspected · " + number(metrics.dropped, 0) + " dropped";
}

function setOptions(select, items, selected) {
    const options = items.map(([value, label]) => {
        const option = el("option", label);
        option.value = value;
        return option;
    });
    select.replaceChildren(...options);
    if (options.some(option => option.value === selected)) select.value = selected;
}

function setStatus(message = "", error = false) {
    byId("status").textContent = message;
    byId("status").toggleAttribute("data-error", error);
}

function clearReport() {
    reportRequest?.abort();
    report = [];
    byId("report").hidden = true;
    if (byId("piece-dialog").open) byId("piece-dialog").close();
    byId("export").removeAttribute("href");
    byId("export").setAttribute("aria-disabled", "true");
}

async function fetchRuns(url, signal) {
    const response = await fetch(url, {signal, cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const payload = await response.json();
    if (!Array.isArray(payload.runs)) throw new Error("Unexpected report format");
    return payload.runs;
}

async function refresh() {
    catalogRequest?.abort();
    const request = new AbortController();
    catalogRequest = request;
    clearReport();
    setStatus("Loading runs…");
    try {
        const runs = await fetchRuns("/api/analytics/runs", request.signal);
        if (request.signal.aborted) return;
        catalog = runs;
        for (const key of configFilters) {
            const values = [...new Set(catalog.map(run => run.config?.[key]).filter(v => v != null).map(String))];
            values.sort((a, b) => a.localeCompare(b, "en", {numeric: true}));
            setOptions(byId(key), [["", "Any"], ...values.map(value => [value, value])], byId(key).value);
        }
        selectRuns();
    } catch (error) {
        if (!request.signal.aborted) setStatus("Could not load the run catalog (" + error.message + "). Use Refresh to retry.", true);
    }
}

function selectRuns() {
    const filters = configFilters.filter(key => byId(key).value);
    byId("active-filters").textContent = filters.length ? " · " + filters.length + " active" : "";
    const matches = catalog.filter(run => filters.every(key => String(run.config?.[key]) === byId(key).value));
    const choices = matches.map(run => [run.run_id, runLabel(run)]);
    const primary = byId("primary"), compare = byId("comparison");
    setOptions(primary, choices.length ? choices : [["", "No matching runs"]], primary.value);
    setOptions(compare, [["", "No comparison"], ...choices.filter(([id]) => id !== primary.value)], compare.value);
    primary.disabled = !choices.length;
    compare.disabled = choices.length < 2;
    loadReport();
}

async function loadReport() {
    clearReport();
    if (!catalog.length) {
        setStatus("No recorded runs yet. Start the vision line to collect inspection telemetry.");
        return;
    }
    if (!byId("primary").value) {
        setStatus("No runs match these configuration filters. Reset the filters to see all runs.");
        return;
    }
    const start = byId("start").value, end = byId("end").value;
    if (start && end && start > end) {
        setStatus("The start date must be on or before the end date.", true);
        return;
    }
    const params = new URLSearchParams();
    params.append("run_id", byId("primary").value);
    if (byId("comparison").value) params.append("run_id", byId("comparison").value);
    if (start) params.set("start", start);
    if (end) params.set("end", end);
    const request = new AbortController();
    reportRequest = request;
    setStatus("Loading inspection data…");
    try {
        const runs = await fetchRuns("/api/analytics/report?" + params, request.signal);
        if (request.signal.aborted) return;
        if (!runs.length) { setStatus("No runs in this selection."); return; }
        report = runs;
        const hasRecords = runs.some(run => run.records.length);
        setStatus(hasRecords ? "" : "No generated pieces in this date range for the selected runs.");
        byId("report").hidden = false;
        byId("export").href = "/api/analytics/export?" + params;
        byId("export").removeAttribute("aria-disabled");
        renderReport();
    } catch (error) {
        if (!request.signal.aborted) {
            clearReport();
            setStatus("Could not load the report (" + error.message + "). Use Refresh to retry.", true);
        }
    }
}

function buildTable(headers, rows, rowHead = false) {
    const table = el("table"), head = table.createTHead().insertRow(), body = table.createTBody();
    for (const label of headers) head.append(el("th", label));
    for (const values of rows) {
        const row = body.insertRow();
        values.forEach((value, i) => row.append(el(rowHead && i === 0 ? "th" : "td", shown(value))));
    }
    return table;
}

function renderReport() {
    const [main, comparison] = report, metrics = main.metrics;
    byId("run-context").textContent = runName(main) + " · " + main.status + " · "
        + shown(main.mode).replaceAll("_", " ");
    const definitions = {
        coverage: "Inspected pieces as a share of generated pieces",
        nok_rate: "Model rejects among inspected pieces",
        throughput: "Over the run window including queue drain",
        p95: "95th percentile of inspection processing time, excluding queue wait"
    };
    const cards = Object.entries(definitions).map(([key, definition]) => {
        const card = el("article", undefined, "kpi");
        card.append(el("h3", metricNames[key]), el("small", definition, "metric-definition"));
        for (const run of [main, comparison].filter(Boolean)) {
            const group = el("div", undefined, run === main ? "metric-run" : "metric-run comparison-run");
            if (comparison) group.append(el("span", runName(run), "metric-run-label"));
            group.append(el("strong", format(key, run.metrics[key])));
            if (key === "coverage") group.append(el("small", coverageCounts(run.metrics)));
            card.append(group);
        }
        return card;
    });
    byId("kpis").replaceChildren(...cards);
    const rows = Object.entries(metricNames).map(([key, title]) => [title, ...report.map(run => format(key, run.metrics[key]))]);
    for (const key of ["run_id", "started_at", "ended_at", "status", "mode"]) {
        const titles = {run_id: "Run ID", started_at: "Started (UTC)", ended_at: "Ended (UTC)", status: "Status", mode: "Run mode"};
        rows.push([titles[key], ...report.map(run => key.endsWith("_at") ? utc(run[key]) : shown(run[key]))]);
    }
    const configKeys = new Set(report.flatMap(run => Object.keys(run.config || {})));
    for (const key of configKeys) {
        rows.push([configNames[key] || key.replaceAll("_", " "), ...report.map(run => shown(run.config?.[key]))]);
    }
    byId("metrics-table").replaceChildren(buildTable(["Measure", ...report.map(runName)], rows, true));
    byId("legend").replaceChildren(...report.map(run => el("span", runName(run))));
    byId("diagnostics").replaceChildren(...report.map(run => {
        const group = el("div", undefined, "diagnostic-group");
        group.append(el("h3", runName(run)));
        for (const finding of run.diagnostics) {
            const level = finding.level === "warning" ? "warn" : finding.level === "error" ? "alert" : "";
            const item = el("div", undefined, "finding " + level);
            item.append(el("strong", finding.title), el("p", finding.detail));
            group.append(item);
        }
        if (!run.diagnostics.length) group.append(el("p", "No findings for this selection.", "empty"));
        return group;
    }));
    setOptions(byId("record-run"), [["", "All selected runs"], ...report.map(run => [run.run_id, runLabel(run)])], byId("record-run").value);
    recordRows = report.flatMap(run => run.records.map(piece => ({run, piece})))
        .sort((a, b) => String(b.piece.generated_at).localeCompare(String(a.piece.generated_at)) || b.piece.piece_id - a.piece.piece_id);
    recordPage = 0;
    renderRecords();
    trendPage = 0;
    renderChart();
}

function pageBounds(rows, page, previous, next, label) {
    const start = page * pageSize;
    const end = Math.min(start + pageSize, rows.length);
    byId(previous).disabled = start === 0;
    byId(next).disabled = end >= rows.length;
    byId(label).textContent = rows.length ? (start + 1) + "–" + end + " of " + rows.length : "No results";
    return rows.slice(start, end);
}

function showPiece(run, piece) {
    byId("piece-title").textContent = "Piece #" + piece.piece_id;
    const fields = {
        "Run": run.run_id, "Source": piece.source_name, "Generated (UTC)": utc(piece.generated_at),
        "Resolved (UTC)": utc(piece.resolved_at), "State": piece.state, "Decision": piece.decision,
        "Ground truth": piece.ground_truth, "Anomaly score": format("score", piece.score),
        "Threshold": run.config.threshold, "Brightness factor": number(piece.brightness_factor, 3),
        "Preprocessing": format("preproc_ms", piece.preproc_ms), "Inference": format("infer_ms", piece.infer_ms),
        "Postprocessing": format("postproc_ms", piece.postproc_ms), "Total": format("total_ms", piece.total_ms),
        "Queue depth": piece.queue_depth
    };
    byId("piece-fields").replaceChildren(...Object.entries(fields)
        .flatMap(([name, value]) => [el("dt", name), el("dd", shown(value))]));
    const snapshot = byId("snapshot");
    snapshot.replaceChildren(el("p", "No reject snapshot available.", "muted"));
    const path = piece.reject_image_path || "";
    if (/^rejects\/[a-zA-Z0-9._-]+\.png$/.test(path)) {
        const image = el("img");
        image.src = "/" + path;
        image.alt = "Rejected piece " + piece.piece_id;
        image.addEventListener("error", () => snapshot.replaceChildren(el("p", "Snapshot file is unavailable.", "muted")));
        snapshot.replaceChildren(image);
    }
    byId("piece-dialog").showModal();
}

function renderRecords() {
    const query = byId("search").value.trim().toLowerCase();
    const outcome = byId("outcome").value;
    const runId = byId("record-run").value;
    const filtered = recordRows.filter(({run, piece}) =>
        (!runId || run.run_id === runId) &&
        (!outcome || (piece.decision || piece.state) === outcome) &&
        (!query || String(piece.piece_id).includes(query) || piece.source_name.toLowerCase().includes(query)));
    byId("record-count").textContent = number(filtered.length, 0) + " records";
    const rows = pageBounds(filtered, recordPage, "prev", "next", "record-range").map(({run, piece}) => {
        const row = el("tr");
        const button = el("button", "#" + piece.piece_id, "piece-link");
        button.type = "button";
        button.addEventListener("click", () => showPiece(run, piece));
        row.insertCell().append(button);
        [runName(run), piece.source_name, utc(piece.generated_at)].forEach(value => row.append(el("td", value)));
        const state = piece.decision || piece.state;
        row.insertCell().append(el("span", state, "badge " + state.toLowerCase()));
        row.append(el("td", format("score", piece.score)), el("td", format("total_ms", piece.total_ms)));
        return row;
    });
    byId("record-body").replaceChildren(...rows);
}

function renderTrendTable() {
    const points = pageBounds(trendRows, trendPage, "prev-point", "next-point", "point-range");
    byId("trend-table").replaceChildren(buildTable(
        ["Run", "Window start (UTC)", "Elapsed (s)", "Value", "Completed", "Generated"],
        points.map(({run, point, seconds, value}) =>
            [runName(run), utc(point.time), number(seconds), value, point.completed, point.generated])
    ));
}

function renderChart() {
    const key = byId("metric").value;
    byId("chart-caption").textContent = trends[key] + " by elapsed time from the first selected piece";
    const formatPoint = value => format(key, value);
    const runs = report.map(run => {
        const start = Date.parse(run.series[0]?.time);
        return run.series.map(point => {
            const seconds = (Date.parse(point.time) - start) / 1000;
            return {run, point, seconds, raw: point[key], value: formatPoint(point[key])};
        }).filter(point => Number.isFinite(point.seconds));
    });
    trendRows = runs.flat().sort((a, b) => a.seconds - b.seconds);
    renderTrendTable();
    const plot = byId("plot");
    const values = trendRows.map(point => point.raw).filter(Number.isFinite);
    if (!values.length) {
        plot.replaceChildren(el("p", "This metric is unavailable for the selected time range.", "empty"));
        return;
    }
    const canvas = el("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", trends[key] + ". Exact values are in the chart data table.");
    plot.replaceChildren(canvas);
    const width = Math.max(240, plot.clientWidth);
    const height = 220;
    const scale = window.devicePixelRatio || 1;
    canvas.width = width * scale;
    canvas.height = height * scale;
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    const left = 57, right = width - 18, top = 14, bottom = height - 31;
    const maxX = Math.max(1, ...trendRows.map(point => point.seconds));
    const maxY = key === "nok_rate" ? 1 : Math.max(...values, 0);
    const minY = Math.min(...values, 0);
    const range = maxY - minY || 1;
    const x = seconds => left + (right - left) * seconds / maxX;
    const y = value => bottom - (bottom - top) * (value - minY) / range;
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#52645c";
    for (let i = 0; i <= 4; i++) {
        const value = minY + range * i / 4;
        const lineY = y(value);
        ctx.strokeStyle = "#dce6df";
        ctx.beginPath();
        ctx.moveTo(left, lineY);
        ctx.lineTo(right, lineY);
        ctx.stroke();
        ctx.textAlign = "right";
        const label = key === "nok_rate" ? number(value * 100, 0) + "%" : number(value, 2);
        ctx.fillText(label, left - 8, lineY + 4);
        ctx.textAlign = "center";
        ctx.fillText(number(maxX * i / 4, 1) + "s", x(maxX * i / 4), bottom + 19);
    }
    runs.forEach((points, index) => {
        ctx.strokeStyle = ctx.fillStyle = index ? "#a65730" : "#216b51";
        ctx.lineWidth = 2;
        ctx.setLineDash(index ? [5, 4] : []);
        let previous = null;
        for (const point of points) {
            if (!Number.isFinite(point.raw)) {
                previous = null;
                continue;
            }
            const px = x(point.seconds), py = y(point.raw);
            if (previous) {
                ctx.beginPath();
                ctx.moveTo(previous[0], previous[1]);
                ctx.lineTo(px, py);
                ctx.stroke();
            }
            ctx.beginPath();
            ctx.arc(px, py, 2.8, 0, 2 * Math.PI);
            ctx.fill();
            previous = [px, py];
        }
    });
}

for (const id of ["start", "end", "comparison"]) byId(id).addEventListener("change", loadReport);
for (const id of [...configFilters, "primary"]) byId(id).addEventListener("change", selectRuns);
byId("refresh").addEventListener("click", refresh);
byId("reset").addEventListener("click", () => {
    for (const id of ["start", "end", "comparison", ...configFilters]) byId(id).value = "";
    selectRuns();
});
for (const id of ["search", "outcome", "record-run"]) byId(id).addEventListener("input", () => {
    recordPage = 0;
    renderRecords();
});
byId("prev").addEventListener("click", () => { recordPage--; renderRecords(); });
byId("next").addEventListener("click", () => { recordPage++; renderRecords(); });
byId("prev-point").addEventListener("click", () => { trendPage--; renderTrendTable(); });
byId("next-point").addEventListener("click", () => { trendPage++; renderTrendTable(); });
byId("metric").addEventListener("change", () => { trendPage = 0; renderChart(); });
let resizeTimer;
window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (report.length) renderChart(); }, 120);
});
setInterval(() => {
    if (document.visibilityState !== "visible" || byId("piece-dialog").open) return;
    if (!catalog.length || report.some(run => run.status === "running")) {
        refresh();
        return;
    }
    fetchRuns("/api/analytics/runs").then(runs => {
        if (runs[0]?.run_id !== catalog[0]?.run_id) refresh();
    }).catch(() => {
        setStatus("Latest data could not be checked. Use Refresh to retry.", true);
    });
}, 8000);
refresh();
