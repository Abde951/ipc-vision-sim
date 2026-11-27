import json
import queue
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from pymodbus.client import ModbusTcpClient

from sim_line.conveyor_sim import ConveyorLineSimulator, FrameEvent


def notify_hmi(payload: dict) -> None:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/ingest",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.5):
            pass
    except Exception:
        # Don't block or crash the vision loop if HMI isn't started yet
        pass


def preprocess_pil(
    img: Image.Image, target_hw: tuple[int, int] = (256, 256)
) -> np.ndarray:
    resized = img.resize((target_hw[1], target_hw[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def write_plc_status(
    client: ModbusTcpClient,
    decision: str,
    score: float,
    total_ms: float,
    ok_count: int,
    nok_count: int,
    queue_depth: int,
    dropped_count: int,
) -> None:
    if not client.connected:
        client.connect()
    if not client.connected:
        return

    decision_code = 1 if decision == "OK" else 2
    eject_trigger = 1 if decision == "NOK" else 0
    score_x1000 = max(0, min(65535, int(round(score * 1000))))
    total_ms_int = max(0, min(65535, int(round(total_ms))))

    # Registers HR 0..7 matching modbus_plc.py map:
    # 0: last_decision, 1: eject_trigger, 2: ok_count, 3: nok_count,
    # 4: last_score_x1000, 5: last_total_ms, 6: queue_depth, 7: dropped_count
    payload = [
        decision_code,
        eject_trigger,
        ok_count & 0xFFFF,
        nok_count & 0xFFFF,
        score_x1000,
        total_ms_int,
        queue_depth & 0xFFFF,
        dropped_count & 0xFFFF,
    ]
    client.write_registers(address=0, values=payload)


def main() -> None:
    model_path = Path("artifacts/model.onnx")
    images = [
        p
        for p in [
            Path("artifacts/sample_good.png"),
            Path("artifacts/sample_defect.png"),
        ]
        if p.exists()
    ]
    if not images:
        raise FileNotFoundError(
            "Put sample_good.png and/or sample_defect.png in artifacts/"
        )

    threshold = 0.5
    pieces_per_sec = 1.0  # Try 1.0 first (matches ~0.75s CPU cycle); test 2.5 to trigger backpressure!
    max_pieces = 50

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    input_meta = session.get_inputs()[0]
    h = input_meta.shape[2] if isinstance(input_meta.shape[2], int) else 256
    w = input_meta.shape[3] if isinstance(input_meta.shape[3], int) else 256

    # Warmup
    dummy = np.zeros((1, 3, h, w), dtype=np.float32)
    for _ in range(3):
        session.run(None, {input_meta.name: dummy})

    frame_queue: queue.Queue[FrameEvent] = queue.Queue(maxsize=4)
    stop_event = threading.Event()
    stats_lock = threading.Lock()
    dropped_count = 0

    def producer() -> None:
        nonlocal dropped_count
        sim = ConveyorLineSimulator(image_paths=images, pieces_per_sec=pieces_per_sec)
        for event in sim.stream(max_pieces=max_pieces):
            try:
                frame_queue.put_nowait(event)
            except queue.Full:
                # Drop oldest frame to keep processing freshest piece on belt
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frame_queue.put_nowait(event)
                except queue.Full:
                    pass
                with stats_lock:
                    dropped_count += 1
        stop_event.set()

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    plc_client = ModbusTcpClient("127.0.0.1", port=5020)
    plc_client.connect()

    ok_count = 0
    nok_count = 0
    latencies: deque[float] = deque(maxlen=200)

    try:
        while not (stop_event.is_set() and frame_queue.empty()):
            try:
                event = frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            x = preprocess_pil(event.image, target_hw=(h, w))
            t1 = time.perf_counter()

            outputs = session.run(None, {input_meta.name: x})
            t2 = time.perf_counter()

            score = float(np.squeeze(outputs[0]))
            decision = "NOK" if score >= threshold else "OK"
            t3 = time.perf_counter()

            total_ms = (t3 - t0) * 1000.0
            latencies.append(total_ms)

            if decision == "OK":
                ok_count += 1
            else:
                nok_count += 1

            with stats_lock:
                q_depth = frame_queue.qsize()
                curr_dropped = dropped_count

            write_plc_status(
                client=plc_client,
                decision=decision,
                score=score,
                total_ms=total_ms,
                ok_count=ok_count,
                nok_count=nok_count,
                queue_depth=q_depth,
                dropped_count=curr_dropped,
            )

            notify_hmi(
                {
                    "piece_id": event.piece_id,
                    "source_name": event.source_name,
                    "decision": decision,
                    "score": score,
                    "threshold": threshold,
                    "preproc_ms": (t1 - t0) * 1000.0,
                    "infer_ms": (t2 - t1) * 1000.0,
                    "postproc_ms": (t3 - t2) * 1000.0,
                    "total_ms": total_ms,
                    "queue_depth": q_depth,
                    "dropped_count": curr_dropped,
                    "image_path": str(event.image_path),
                }
            )

            p50 = float(np.percentile(latencies, 50))
            p99 = float(np.percentile(latencies, 99))
            print(
                f"Piece #{event.piece_id:02d} ({event.source_name}) -> {decision:3s} | "
                f"score={score:.3f} | total={total_ms:.1f}ms (p50={p50:.1f}ms, p99={p99:.1f}ms) | "
                f"q={q_depth} drop={curr_dropped}"
            )
            frame_queue.task_done()
    finally:
        prod_thread.join(timeout=2.0)
        plc_client.close()


if __name__ == "__main__":
    main()
