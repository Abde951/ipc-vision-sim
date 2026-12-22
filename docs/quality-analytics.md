# Industrial quality analytics

The analytics page complements Abderrahmane Zentout's simulator. The original
conveyor, CPU ONNX inference, Modbus register map and simulated ejector remain in use.
The line writes to a local SQLite database. The FastAPI HMI reads it and serves
the existing live page, analytics, and CSV export. The dashboard uses standard
browser APIs and has no frontend or external service dependencies.

## Run locally on Windows

Run these commands from the existing repository. Install the same requirements
as the original simulator. Python 3.14 was exercised on Windows for this change.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Open three PowerShell terminals in the repository root and start the PLC, HMI
and line in that order. This example uses port 8001 so it can coexist with an
earlier demo on port 8000.

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m plc_sim.modbus_plc
# Terminal 2
.\.venv\Scripts\python.exe -m uvicorn hmi_log.app:app --host 127.0.0.1 --port 8001
# Terminal 3, labeled only after confirming the two image labels
.\.venv\Scripts\python.exe -m vision_engine.run_line --pieces 24 --rate 1 --brightness-jitter 0.05 --seed 42 --label-samples
```

Open [live supervision](http://127.0.0.1:8001/) and [inspection analytics](http://127.0.0.1:8001/analytics).
The line makes one run and exits. Refresh Analytics or wait for its periodic
update. Compare two runs, change the chart metric, filter the record table to
NOK, and open a piece to see its stage timings and saved image. CSV export
uses the selected runs and UTC date range. The table's local search and outcome
filters are for browsing. Shut down the HMI and PLC with Ctrl+C in their
respective terminals.

The line expects a model in `artifacts/model.onnx` and at least one of
`sample_good.png` and `sample_defect.png` beside it. Files in that directory
are local. For the adapted public bottle export used in this checkout, see the
local `artifacts/SOURCES.md` for model details and attribution. MVTec AD is
licensed CC BY-NC-SA 4.0. The sample names supply ground truth only when
`--label-samples` is set. Default runs preserve unknown ground truth.

## Run and piece data

- `analytics_runs` stores a UUID, UTC start/end/heartbeat, run status, planned
  configuration, model and image hashes, target rate, RNG seed, and runtime.
- `analytics_pieces` records triggers before image decoding, keyed by run and
  piece. It stores source, optional ground truth, measured brightness factor,
  nullable stage timings and results, and optional snapshot path.
- **Generated** counts distinct recorded triggers. **Inspected** has a saved
  OK/NOK decision. **Dropped** identifies a specific queue eviction.
  **Pending** awaits an outcome in a current run. **Missing** indicates an
  unresolved trigger in a failed, interrupted, ended or stale run. An
  uninspected piece has no decision. The planned count is never used to infer
  triggers. A running session becomes stale after at least 60 seconds without
  a heartbeat, with extra time allowed at slow cadences.
- **Coverage** uses inspected / generated. **NOK rate** uses NOK / inspected.
  Ground truth is independent, and the dashboard's NOK rate measures the
  model's decisions. Labeled counts and error rates cover only inspected
  pieces with known labels. **Throughput** divides inspected records by the
  span from the first selected trigger through the last trigger or outcome,
  whichever is later. This includes queue drain. Per-window throughput counts
  completions by outcome timestamp. The other charts group pieces by trigger
  timestamp. A final short window can be noisy.
- **P50/P95/P99** are linearly interpolated percentiles of
  preprocessing + inference + score extraction time. They exclude queue,
  acquisition, logging, PLC, and browser delivery. Queue depth is sampled
  after dequeue. Chart score is the median and chart latency is P95.
  Empty denominators and missing measurements are shown as unavailable.
- The existing `inspections` table continues to serve live history. The
  additive migration preserves its rows, with unknown run IDs for legacy
  records. Analytics excludes those rows because their generated counts,
  run boundaries and cumulative-counter resets are unknown. Analytics totals
  use piece states and never derive drops by summing cumulative counters.

The runner persists outcomes before Modbus delivery or image storage. The
historical HMI endpoint remains available and persists metadata when an image
is missing, inaccessible, or outside `artifacts/`. Snapshot and live
history writes are secondary. A crash between an analytics outcome and live
history can leave an analytics record without a live row or snapshot. The
heartbeat exposes interrupted telemetry after the stale interval. Each new
process receives a new run ID. Multiple line processes can write independently,
but run PLC-connected experiments serially because the simulated PLC exposes
one shared register set. Local HMI and PLC bindings use loopback.

## Controlled experiments and evaluation

For cadence, hold the model, threshold, seed, piece count, and brightness
jitter fixed. Compare the baseline against `--rate 12`. For lighting, hold
cadence fixed and change only `--brightness-jitter` from `0.05` to `0.40`.
To compare identical sequences across all three runs, use `--pieces 24` in
every command. Use `--no-plc` for an analytics-only run. The decision quality
of inspected frames and coverage loss due to congestion answer different
questions.

The diagnostics report direct evictions, incomplete telemetry, the largest
median stage, coverage changes across two windows, and score shifts within
the same source image. Lighting associations compare scores for below- and
above-baseline brightness on repeat observations of a source. The panel
reports sample sizes and minimum-evidence rules. Timing and coverage vary
with the machine, and observed score changes do not diagnose a physical
lighting fault. No diagnostic changes a threshold or PLC setting.

For a real offline evaluation, supply a CSV with
`sample_id,path,label,split` and optional `group_id`. Paths are relative to
the manifest. Labels are `OK` and `NOK`, and splits are `calibration` and
`evaluation`. Declare physical part IDs as group IDs when parts have multiple
views. The evaluator checks identities and decoded image content across
splits. Choose a fixed threshold or use `--calibrate` to select one only from
baseline-brightness calibration data. Keep evaluation images separate from
the model's training set and document their provenance.

```powershell
# Smoke test using the two locally supplied, verified bottle samples
.\.venv\Scripts\python.exe -m quality_analytics.evaluate --model artifacts/model.onnx --manifest tests/bottle_demo_manifest.csv --output artifacts/bottle-evaluation.json --brightness 0.85 1.0 1.15
```

The report saves per-image predictions, exact model and manifest hashes,
runtime, conditions, timing summaries, confusion matrices and threshold
curves. NOK is the positive class. Precision is TP/(TP+FP), recall is
TP/(TP+FN), false accept is FN/(TP+FN), and false reject is FP/(FP+TN).
Undefined ratios are null. Brightness transforms are deterministic and
reuse the same physical examples. Runtime timing repeats can differ. The
two-image manifest demonstrates behavior at the configured threshold. It
provides no independent accuracy or generalization estimate.

## Local validation

The original clone omitted its Colab export and sample images. Local verification
used the adapted public bottle model identified in the artifacts provenance notes.
The original standalone inspector classified the two supplied samples as expected.
Before this change, the legacy ingest endpoint acknowledged metadata without
inserting a row if its image file did not exist. The queue could also increment
its cumulative drop counter without having evicted a frame during a producer and
consumer race.

On the Windows verification machine, the seeded baseline at 1 piece/s and 5%
brightness jitter inspected all 24 pieces. At 12 pieces/s with that same seed,
jitter and generated count, 11 were inspected and 13 were explicitly dropped.
The separate 32-piece run at 1 piece/s and 40% jitter inspected all pieces and
falsely rejected four observations of the one known-good sample. The offline
smoke evaluator classified both source images correctly at each of the 0.85,
1.0, and 1.15 brightness factors. These observations use repeated images and
describe this machine, scenario and model export.

## Verification and review

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Optional developer-only browser check using installed Edge and seeded runs
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe tests/browser_smoke.py --screenshots artifacts/screenshots
```

Review checklist

- [x] Additive SQLite schema, explicit terminal states and separate live history.
- [x] Coverage, model decisions, latency, diagnostics, and run-scoped CSV.
- [x] Deterministic evaluator with independent calibration and evaluation inputs.
- [x] Unit coverage for migration, missing telemetry, state replay, queue eviction,
  evaluation denominators, split leakage, and threshold boundaries.
- [ ] Larger independent labeled benchmark and hardware-specific performance
  qualification. These are outside this two-image simulator demonstration.
