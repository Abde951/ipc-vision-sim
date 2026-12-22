"""Evaluate a batch-one ONNX anomaly scorer on a labeled CSV image manifest."""

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image, ImageEnhance

from vision_engine.run_line import preprocess_pil


@dataclass(frozen=True)
class Sample:
    sample_id: str
    group_id: str
    path: Path
    manifest_path: str
    label: str
    split: str
    pixel_sha256: str


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rgb_hash(image):
    digest = hashlib.sha256(f"RGB {image.width} {image.height}\n".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def read_manifest(path):
    samples = []
    seen_ids, seen_images, group_splits = {}, {}, {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "path", "label", "split"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires CSV columns {', '.join(sorted(required))}")
        for row in reader:
            data = {field: (row[field] or "").strip() for field in required}
            location = f"{path}, row {reader.line_num}"
            if not all(data.values()):
                raise ValueError(f"{location}: missing required value")
            sample_id, split = data["sample_id"], data["split"].lower()
            label = data["label"].upper()
            if split not in {"calibration", "evaluation"} or label not in {"OK", "NOK"}:
                raise ValueError(f"{location}: expected calibration/evaluation and OK/NOK")
            if sample_id in seen_ids:
                raise ValueError(f"{location}: repeated sample_id {sample_id!r} in "
                                 f"{seen_ids[sample_id]} and {split}")
            group_id = (row.get("group_id") or "").strip() or sample_id
            if group_splits.setdefault(group_id, split) != split:
                raise ValueError(f"{location}: group_id {group_id!r} spans both splits")
            image_path = path.parent / data["path"]
            with Image.open(image_path) as image:
                digest = rgb_hash(image.convert("RGB"))
            if digest in seen_images:
                previous = seen_images[digest]
                raise ValueError(f"{location}: repeated RGB pixels for {previous.sample_id!r} "
                                 f"({previous.split}) and {sample_id!r} ({split})")
            sample = Sample(sample_id, group_id, image_path, data["path"], label, split, digest)
            samples.append(sample)
            seen_ids[sample_id] = split
            seen_images[digest] = sample
    if not any(s.split == "evaluation" for s in samples):
        raise ValueError("manifest must include at least one evaluation image")
    return samples


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def operating_point(tp, fp, tn, fn):
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_accept_rate": ratio(fn, fn + tp),
        "false_reject_rate": ratio(fp, fp + tn),
    }


def threshold_curve(rows):
    """Include the reject-none endpoint and enter tied scores as one group."""
    ranked = sorted(rows, key=lambda row: row["score"], reverse=True)
    positives = sum(row["label"] == "NOK" for row in ranked)
    negatives = len(ranked) - positives
    tp, fp = 0, 0
    points = [{"threshold": None, **operating_point(tp, fp, negatives, positives)}]
    for score, tied in groupby(ranked, key=lambda row: row["score"]):
        for row in tied:
            if row["label"] == "NOK":
                tp += 1
            else:
                fp += 1
        points.append({"threshold": score, **operating_point(tp, fp, negatives - fp, positives - tp)})
    return points


def metrics(rows, threshold):
    counts = Counter((row["label"], row["score"] >= threshold) for row in rows)
    point = operating_point(counts["NOK", True], counts["OK", True],
                            counts["OK", False], counts["NOK", False])
    curve = threshold_curve(rows)
    roc_auc = average_precision = None
    unavailable = {}
    if point["tp"] + point["fn"] and point["tn"] + point["fp"]:
        roc_auc = average_precision = 0.0
        for left, right in zip(curve, curve[1:]):
            recall_gain = right["recall"] - left["recall"]
            fpr_gain = right["false_reject_rate"] - left["false_reject_rate"]
            roc_auc += fpr_gain * (left["recall"] + right["recall"]) / 2
            average_precision += recall_gain * right["precision"]
    else:
        unavailable.update(dict.fromkeys(("roc_auc", "average_precision"),
                                         "both OK and NOK reference labels are required"))
    for name, value in point.items():
        if value is None:
            unavailable[name] = "zero denominator at the selected threshold"
    return {
        "count": len(rows),
        "at_threshold": point,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "threshold_curve": curve,
        "unavailable": unavailable,
    }


def latency_summary(rows):
    result = {}
    for key in ("preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"):
        values = [row[key] for row in rows]
        result[key] = {f"p{q}": float(np.percentile(values, q)) for q in (50, 95, 99)}
    return result


def score_images(samples, session, brightness, warmup):
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)":
        raise ValueError("expected one float32 NCHW image input")
    input_meta = inputs[0]
    shape = input_meta.shape
    if len(shape) != 4 or any(isinstance(v, int) and v != n for v, n in zip(shape, (1, 3))):
        raise ValueError(f"expected batch-one RGB NCHW input, got {shape}")
    height, width = (v if isinstance(v, int) else 256 for v in shape[2:])
    output_name = session.get_outputs()[0].name
    dummy = np.zeros((1, 3, height, width), dtype=np.float32)
    for _ in range(warmup):
        session.run([output_name], {input_meta.name: dummy})
    rows = []
    for sample in samples:
        with Image.open(sample.path) as source:
            image = source.convert("RGB")
        if rgb_hash(image) != sample.pixel_sha256:
            raise ValueError(f"image changed since manifest validation: {sample.path}")
        for factor in brightness:
            variant = image if factor == 1.0 else ImageEnhance.Brightness(image).enhance(factor)
            start = time.perf_counter_ns()
            tensor = preprocess_pil(variant, target_hw=(height, width))
            ready = time.perf_counter_ns()
            raw, = session.run([output_name], {input_meta.name: tensor})
            inferred = time.perf_counter_ns()
            if raw.size != 1 or not np.issubdtype(raw.dtype, np.floating):
                raise ValueError(f"first output {output_name!r} must contain one floating-point score")
            score = float(raw.item())
            if not math.isfinite(score):
                raise ValueError(f"non-finite model score for {sample.sample_id}")
            end = time.perf_counter_ns()
            rows.append({
                "sample_id": sample.sample_id, "group_id": sample.group_id, "path": sample.manifest_path,
                "pixel_sha256": sample.pixel_sha256, "label": sample.label, "split": sample.split,
                "brightness": factor, "score": score,
                "preprocess_ms": (ready - start) / 1e6, "inference_ms": (inferred - ready) / 1e6,
                "postprocess_ms": (end - inferred) / 1e6, "total_ms": (end - start) / 1e6,
            })
    return rows, {"input": input_meta.name, "input_nchw": [1, 3, height, width], "output": output_name}


def select_threshold(rows):
    baseline = [r for r in rows if r["split"] == "calibration" and r["brightness"] == 1.0]
    if {r["label"] for r in baseline} != {"OK", "NOK"}:
        raise ValueError("--calibrate requires independent OK and NOK calibration samples at brightness 1.0")
    curve = threshold_curve(baseline)
    best = max(curve[1:], key=lambda point: (point["f1"], point["threshold"]))
    return best["threshold"]


def evaluate(model, manifest, threshold=0.5, calibrate=False, brightness=(0.85, 1.0, 1.15),
             warmup=3, threads=1):
    if not brightness or any(not math.isfinite(f) or f <= 0 for f in brightness):
        raise ValueError("brightness factors must be finite and positive")
    if len(set(brightness)) != len(brightness):
        raise ValueError("brightness factors must be distinct")
    if calibrate and 1.0 not in brightness:
        raise ValueError("--calibrate requires a baseline brightness of 1.0")
    if not math.isfinite(threshold) or warmup < 0 or threads < 1:
        raise ValueError("require a finite threshold, nonnegative warmup, and positive thread count")
    samples = read_manifest(manifest)
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    rows, model_io = score_images(samples, session, brightness, warmup)
    if calibrate:
        threshold = select_threshold(rows)
    for row in rows:
        row["decision"] = "NOK" if row["score"] >= threshold else "OK"
    splits = {}
    for split in ("calibration", "evaluation"):
        sources = [s for s in samples if s.split == split]
        if not sources:
            splits[split] = {"unique_images": 0, "conditions": {}, "unavailable": "no labeled samples"}
            continue
        conditions = {}
        for factor in brightness:
            group = [r for r in rows if r["split"] == split and r["brightness"] == factor]
            conditions[str(factor)] = {**metrics(group, threshold), "latency": latency_summary(group)}
        splits[split] = {
            "unique_images": len(sources), "unique_groups": len({s.group_id for s in sources}),
            "labels": dict(Counter(s.label for s in sources)), "conditions": conditions,
        }
    return {
        "schema_version": 1,
        "model": {"filename": model.name, "sha256": file_hash(model), **model_io},
        "dataset": {"manifest": manifest.name, "manifest_sha256": file_hash(manifest),
                    "unique_images": len(samples), "unique_groups": len({s.group_id for s in samples})},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    "machine": platform.machine(), "numpy": np.__version__, "pillow": PIL.__version__,
                    "onnxruntime": ort.__version__, "providers": session.get_providers(),
                    "intra_op_threads": threads, "inter_op_threads": 1,
                    "execution_mode": "sequential", "graph_optimization": "all", "warmup_runs": warmup},
        "config": {"seed": None, "randomness": "none", "brightness_factors": list(brightness),
                   "brightness_transform": "PIL ImageEnhance.Brightness on decoded RGB before resize",
                   "preprocessing": "bilinear RGB resize, float32 / 255, NCHW",
                   "threshold": threshold, "decision_rule": "score >= threshold predicts NOK",
                   "threshold_source": ("maximum F1 on baseline calibration images, highest threshold on ties"
                                        if calibrate else "fixed before evaluation")},
        "metric_definitions": {
            "positive_class": "NOK (defect)",
            "false_accept_rate": "FN / actual NOK", "false_reject_rate": "FP / actual OK",
            "threshold_curve": "NOK when score >= cutoff; null cutoff predicts all OK. "
                               "ROC uses false_reject_rate and recall; PR uses recall and precision.",
            "roc_auc": "trapezoidal area under the ROC curve",
            "average_precision": "sum of recall increments times precision at each distinct score",
            "null": "unavailable, including ratios with zero denominator",
            "latency": "batch-one wall time after warmup, from preprocessing through score extraction, "
                       "excluding decode, brightness, threshold analysis and line I/O",
        },
        "limitations": [
            "Every brightness condition reuses the same source images. Variants are paired synthetic "
            "perturbations and do not increase the number of independent labeled examples.",
            "Results describe this manifest, its class mix and these simulated lighting factors. "
            "A small set or repeated views cannot establish factory accuracy or robustness.",
            "Split checks use declared identities and exact decoded RGB content. Physical part identity, "
            "near-duplicates and overlap with original model training depend on dataset provenance.",
            "Offline timings describe this runtime and hardware. Line transport, queuing and actuation are excluded.",
        ],
        "splits": splits, "predictions": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV columns sample_id,path,label,split and optional group_id")
    parser.add_argument("--output", type=Path, required=True, help="output JSON report")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--threshold", type=float, default=0.5)
    choice.add_argument("--calibrate", action="store_true")
    parser.add_argument("--brightness", type=float, nargs="+", default=[0.85, 1.0, 1.15])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in (args.manifest.resolve(), args.model.resolve()):
            raise ValueError("choose a report path different from the manifest and model")
        report = evaluate(args.model, args.manifest, args.threshold, args.calibrate, args.brightness,
                          args.warmup, args.threads)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Wrote {len(report['predictions'])} predictions to {args.output}")


if __name__ == "__main__":
    main()
