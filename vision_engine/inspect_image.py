import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def preprocess_image(
    image_path: Path, target_hw: tuple[int, int] = (256, 256)
) -> tuple[np.ndarray, Image.Image]:
    """Load RGB image, resize to (W, H), and convert to NCHW float32 in [0.0, 1.0]."""
    img = Image.open(image_path).convert("RGB")
    resized = img.resize((target_hw[1], target_hw[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # (H, W, C)
    chw = np.transpose(arr, (2, 0, 1))  # (C, H, W)
    nchw = np.expand_dims(chw, axis=0).astype(np.float32)  # (1, C, H, W)
    return nchw, resized


def run_single_inspection(
    session: ort.InferenceSession, image_path: Path, threshold: float = 0.5
) -> dict:
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    h = input_shape[2] if isinstance(input_shape[2], int) else 256
    w = input_shape[3] if isinstance(input_shape[3], int) else 256

    t0 = time.perf_counter()
    x, _ = preprocess_image(image_path, target_hw=(h, w))
    t1 = time.perf_counter()

    outputs = session.run(None, {input_name: x})
    t2 = time.perf_counter()

    # Inspect candidate outputs:
    # Usually 1D/scalar-like tensors are scores/labels, and 4D (1, 1, H, W) are maps/masks.
    scalars_or_1d = [np.squeeze(out) for out in outputs if out.ndim <= 2]
    maps_4d = [np.squeeze(out) for out in outputs if out.ndim == 4]

    # Heuristic: take first scalar/1D float as candidate anomaly score
    raw_score = float(scalars_or_1d[0]) if scalars_or_1d else float(np.max(maps_4d[0]))
    decision = "NOK" if raw_score >= threshold else "OK"

    t3 = time.perf_counter()

    return {
        "image": image_path.name,
        "decision": decision,
        "candidate_score": raw_score,
        "threshold": threshold,
        "preproc_ms": (t1 - t0) * 1000.0,
        "infer_ms": (t2 - t1) * 1000.0,
        "postproc_ms": (t3 - t2) * 1000.0,
        "total_ms": (t3 - t0) * 1000.0,
        "raw_1d_outputs": [v.tolist() for v in scalars_or_1d],
        "map_shapes": [m.shape for m in maps_4d],
    }


def main() -> None:
    model_path = Path("artifacts/model.onnx")
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    # Warmup
    dummy = np.zeros((1, 3, 256, 256), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    for _ in range(3):
        session.run(None, {input_name: dummy})

    for sample in [
        Path("artifacts/sample_good.png"),
        Path("artifacts/sample_defect.png"),
    ]:
        if sample.exists():
            res = run_single_inspection(session, sample, threshold=0.5)
            print(res)
        else:
            print(f"Missing {sample}—place a test image there to inspect.")


if __name__ == "__main__":
    main()
