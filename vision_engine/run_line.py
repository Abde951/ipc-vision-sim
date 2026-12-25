import argparse
import hashlib
import logging
import math
import queue
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

from hmi_log.logger import QualityLogger
from quality_analytics.store import DB_PATH, Telemetry
from sim_line.conveyor_sim import ConveyorLineSimulator, FrameEvent

LOG = logging.getLogger(__name__)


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

    # Holding register map is unchanged.
    payload = [
        decision_code, eject_trigger, ok_count & 0xFFFF, nok_count & 0xFFFF,
        score_x1000, total_ms_int, queue_depth & 0xFFFF, dropped_count & 0xFFFF,
    ]
    reply = client.write_registers(address=0, values=payload)
    if reply.isError():
        LOG.warning("PLC returned a Modbus error: %s", reply)


def arguments():
    parser = argparse.ArgumentParser(description="Run the local bottle inspection simulator.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.onnx"))
    parser.add_argument("--pieces", type=int, default=50)
    parser.add_argument("--rate", type=float, default=1.0, help="Generated pieces per second")
    parser.add_argument("--brightness-jitter", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-samples", action="store_true",
                        help="Use OK/NOK labels after verifying the named sample files")
    parser.add_argument("--no-plc", action="store_true", help="Run without Modbus delivery")
    args = parser.parse_args()
    if args.pieces < 1 or not math.isfinite(args.rate) or args.rate < 0.1:
        parser.error("--pieces must be positive and --rate at least 0.1 and finite")
    if not 0 <= args.brightness_jitter <= 1 or not math.isfinite(args.threshold):
        parser.error("Use a brightness jitter in [0, 1] and a finite threshold")
    return args


def offer_frame(frame_queue, event):
    """Offer one frame from the sole producer and return the actual eviction."""
    try:
        frame_queue.put_nowait(event)
        return None
    except queue.Full:
        try:
            dropped = frame_queue.get_nowait()
        except queue.Empty:
            dropped = None
        frame_queue.put_nowait(event)
        return dropped


def main():
    args = arguments()
    labels = {"sample_good.png": "OK", "sample_defect.png": "NOK"}
    images = [Path("artifacts") / name for name in labels if (Path("artifacts") / name).is_file()]
    if not images:
        raise FileNotFoundError("Put sample_good.png and/or sample_defect.png in artifacts/")
    with args.model.open("rb") as model:
        model_id = "sha256:" + hashlib.file_digest(model, "sha256").hexdigest()
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    h = input_meta.shape[2] if isinstance(input_meta.shape[2], int) else 256
    w = input_meta.shape[3] if isinstance(input_meta.shape[3], int) else 256
    dummy = np.zeros((1, 3, h, w), dtype=np.float32)
    for _ in range(3):
        session.run(None, {input_meta.name: dummy})

    store = Telemetry()
    logger = QualityLogger(DB_PATH, DB_PATH.parent / "rejects")
    source_hashes = {}
    for image_path in images:
        with image_path.open("rb") as image_file:
            source_hashes[image_path.name] = hashlib.file_digest(image_file, "sha256").hexdigest()
    run_id = store.start({
        "model_id": model_id, "model_name": args.model.name, "threshold": args.threshold,
        "pieces_per_sec": args.rate, "jitter_brightness": args.brightness_jitter,
        "seed": args.seed, "planned_pieces": args.pieces, "queue_capacity": 4,
        "source_hashes": source_hashes, "labels_confirmed": args.label_samples,
        "runtime": ort.__version__, "provider": "CPUExecutionProvider",
        "plc_enabled": not args.no_plc,
    })
    print(f"Run {run_id}", flush=True)

    frame_queue: queue.Queue[FrameEvent] = queue.Queue(maxsize=4)
    stopped = threading.Event()
    cancelled = threading.Event()
    stats_lock = threading.Lock()
    dropped_count = 0
    producer_errors = []

    def on_trigger(piece_id, path, factor):
        if not cancelled.is_set():
            store.generated(run_id, piece_id, path.name,
                            labels[path.name] if args.label_samples else None,
                            brightness_factor=factor)

    def producer():
        nonlocal dropped_count
        try:
            simulator = ConveyorLineSimulator(images, args.rate, args.brightness_jitter, args.seed)
            for event in simulator.stream(args.pieces, on_trigger=on_trigger):
                if cancelled.is_set():
                    break
                dropped = offer_frame(frame_queue, event)
                if dropped is not None:
                    store.resolve(run_id, dropped.piece_id, "dropped")
                    with stats_lock:
                        dropped_count += 1
        except Exception as exc:
            producer_errors.append(exc)
        finally:
            stopped.set()

    client = None if args.no_plc else ModbusTcpClient("127.0.0.1", port=5020, timeout=0.25, retries=0)
    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()
    ok_count = nok_count = 0
    latencies: deque[float] = deque(maxlen=200)
    status = "failed"
    try:
        while not (stopped.is_set() and frame_queue.empty()):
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
            decision = "NOK" if score >= args.threshold else "OK"
            t3 = time.perf_counter()
            total_ms = (t3 - t0) * 1000.0
            latencies.append(total_ms)
            ok_count += decision == "OK"
            nok_count += decision == "NOK"
            with stats_lock:
                curr_dropped = dropped_count
            depth = frame_queue.qsize()
            result = {
                "decision": decision, "score": score, "preproc_ms": (t1 - t0) * 1000,
                "infer_ms": (t2 - t1) * 1000, "postproc_ms": (t3 - t2) * 1000,
                "total_ms": total_ms, "queue_depth": depth,
            }
            store.resolve(run_id, event.piece_id, "inspected", **result)
            if client is not None:
                try:
                    write_plc_status(client, decision, score, total_ms, ok_count, nok_count,
                                     depth, curr_dropped)
                except (ModbusException, OSError):
                    LOG.warning("Could not send piece %s to the PLC", event.piece_id, exc_info=True)
            try:
                path = logger.record(piece_id=event.piece_id, source_name=event.source_name,
                                     threshold=args.threshold, dropped_count=curr_dropped,
                                     image=event.image, run_id=run_id, **result)
                if path:
                    store.attach_snapshot(run_id, event.piece_id, path)
            except sqlite3.Error:
                LOG.warning("Live HMI logging failed for piece %s", event.piece_id, exc_info=True)
            p50, p99 = np.percentile(latencies, [50, 99])
            print(f"Piece #{event.piece_id:02d} ({event.source_name}) -> {decision:3s} | "
                  f"score={score:.3f} | total={total_ms:.1f}ms (p50={p50:.1f}ms, p99={p99:.1f}ms) | "
                  f"q={depth} drop={curr_dropped}", flush=True)
            frame_queue.task_done()
        if producer_errors:
            raise producer_errors[0]
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        cancelled.set()
        prod_thread.join(timeout=2)
        store.finish(run_id, status)
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
