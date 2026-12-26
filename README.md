# Simulated Industrial PC Vision System (Anomaly Detection)

A simulated real-time industrial PC (IPC) quality-inspection pipeline built around unsupervised anomaly detection (**PatchCore** on **MVTec AD** `bottle`), decoupled into four local services: conveyor simulation, ONNX inference engine, simulated Modbus TCP PLC, and live supervision / NOK traceability HMI.

> **Dataset & Licensing Note:** This project uses **MVTec AD** (`bottle`), which is released under a **non-commercial license (CC BY-NC-SA 4.0)**. Keep this repository and dataset strictly for research, learning, and portfolio demonstration.

---

## Architecture Overview

```text
[sim_line/conveyor_sim.py]
  └─ Simulated conveyor trigger & frame stream (with light brightness jitter)
          │
          ▼ (bounded queue: maxsize=4, drop-oldest on overload)
[vision_engine/run_line.py]
  ├─ Preprocess (resize to 256x256, NCHW float32)
  ├─ ONNX Runtime batch-1 inference + stage timing (preproc / infer / postproc)
  ├─ Decision (OK / NOK via threshold) + P50 / P99 latency tracking
  ├─ Modbus TCP client ──► [plc_sim/modbus_plc.py] (127.0.0.1:5020, registers + ejector loop)
  └─ Local SQLite + NOK snapshots ──► [hmi_log/app.py] (live HMI + analytics)

```

### Project Structure

```text
ipc_vision_sim/
├── artifacts/
│   ├── model.onnx
│   ├── sample_good.png
│   └── sample_defect.png
├── hmi_log/
│   ├── app.py
│   ├── logger.py
│   ├── inspections.db      # generated at runtime
│   ├── rejects/            # saved NOK images (generated at runtime)
│   └── static/
│       └── index.html
├── plc_sim/
│   └── modbus_plc.py
├── sim_line/
│   └── conveyor_sim.py
├── vision_engine/
│   ├── inspect_image.py
│   └── run_line.py
├── requirements.txt
└── README.md

```

---

## Training & Export (Google Colab)

Model training and ONNX export were performed on Google Colab using **Anomalib** (`Patchcore` trained on `good` samples and evaluated on `test` + ground-truth masks), then exported to ONNX (`input` tensor of shape `[batch_size, 3, 256, 256]`, `float32`) and downloaded to `artifacts/model.onnx`.

---

## Local Setup & Running the Demo

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

```

Place your exported `model.onnx` and sample `good` / `defect` test images inside `artifacts/`.

### 2. Run the Services (3 Terminals)

**Terminal 1 — Simulated Modbus TCP PLC (`127.0.0.1:5020`):**

```bash
source .venv/bin/activate
python plc_sim/modbus_plc.py

```

**Terminal 2 — Live HMI & NOK Logger (`127.0.0.1:8000`):**

```bash
source .venv/bin/activate
uvicorn hmi_log.app:app --host 127.0.0.1 --port 8000

```

Open `http://127.0.0.1:8000` in your browser to view live `OK`/`NOK` counters, cycle times, queue/drop counts, and saved `NOK` snapshots.

**Terminal 3 — Conveyor Simulator & Vision Engine:**

```bash
source .venv/bin/activate
python -m vision_engine.run_line

```

Optional single-image check:

```bash
python vision_engine/inspect_image.py

```

---

## Industrial Engineering Notes & Limitations

* **Cadence, P99 Latency & Backpressure:** Batch-1 CPU inference on `PatchCore` takes roughly ~700–750 ms per image, capping sustained throughput around ~1.3–1.4 pieces/s on this hardware. Using a bounded queue (`maxsize=4`) prevents unbounded memory growth when arrival rate exceeds inference rate, tracking `queue_depth` and `dropped_count`. On a real production line, uninspected or late pieces require **fail-safe rejection** or conveyor speed/stop coordination via the PLC rather than silent software drops.
* **Simulated Hardware vs. Factory IPC:** Physical triggers (photoelectric sensors / encoders), synchronized industrial lighting, GenICam (`GigE Vision` / `USB3 Vision`) frame acquisition, and deterministic fieldbus/PLC interlocks are simulated in software for local demonstration.


## Quality analytics

Quality analytics and dashboard contributed by [MOULAYID](https://github.com/MOULAYID) in [PR #1](https://github.com/Abde951/ipc-vision-sim/pull/1).

The local dashboard at [`/analytics`](http://127.0.0.1:8000/analytics) compares
simulated inspection runs, shows coverage and evidence-based diagnostics, and exports
individual piece records. Live supervision remains at [`/`](http://127.0.0.1:8000/).
See the [analytics and experiment guide](docs/quality-analytics.md) for Windows
commands, metric definitions, evaluation, and browser verification.
