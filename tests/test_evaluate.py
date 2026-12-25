import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

from quality_analytics import evaluate as ev


class MeanSession:
    """A predictable batch-one scorer for the report integration test."""

    def get_inputs(self):
        return [SimpleNamespace(name="image", type="tensor(float)", shape=[1, 3, 8, 8])]

    def get_outputs(self):
        return [SimpleNamespace(name="score")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feed):
        array = feed["image"]
        if names != ["score"] or array.dtype != np.float32 or array.shape != (1, 3, 8, 8):
            raise AssertionError("incorrect inference contract")
        return [np.mean(array)]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "manifest.csv"

    def write_manifest(self, rows):
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "path", "label", "split", "group_id"])
            writer.writerows(rows)

    def test_tied_roc_pr_and_threshold_equality(self):
        rows = [dict(label=label, score=score) for label, score in
                [("NOK", 0.9), ("OK", 0.7), ("NOK", 0.7), ("OK", 0.1)]]
        result = ev.metrics(rows, threshold=0.7)
        self.assertAlmostEqual(result["roc_auc"], 0.875)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)
        self.assertEqual(len(result["threshold_curve"]), 4)
        metrics = result["at_threshold"]
        self.assertEqual([metrics[k] for k in ("tp", "fp", "tn", "fn")], [2, 1, 1, 0])
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["f1"], 0.8)
        self.assertEqual(metrics["recall"], 1)
        self.assertEqual(metrics["false_accept_rate"], 0)
        self.assertEqual(metrics["false_reject_rate"], 0.5)

    def test_missing_class_and_no_predicted_defects(self):
        result = ev.metrics([{"label": "OK", "score": 0.1}], threshold=1)
        for key in ("roc_auc", "average_precision"):
            self.assertIsNone(result[key])
            self.assertIn(key, result["unavailable"])
        for key in ("precision", "recall", "f1", "false_accept_rate"):
            self.assertIsNone(result["at_threshold"][key])
        self.assertEqual(result["at_threshold"]["false_reject_rate"], 0)
        json.dumps(result, allow_nan=False)

    def test_sample_group_and_decoded_pixel_overlap(self):
        original = Image.new("RGB", (4, 4), "red")
        original.save(self.root / "one.png")
        Image.new("RGB", (4, 4), "blue").save(self.root / "two.png")
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("comment", "same decoded image in another file")
        original.save(self.root / "copy.png", pnginfo=metadata)
        calibration = ("id1", "one.png", "OK", "calibration", "part1")
        cases = [
            (("id1", "two.png", "NOK", "evaluation", "part2"), "repeated sample_id"),
            (("id2", "two.png", "NOK", "evaluation", "part1"), "spans both splits"),
            (("id2", "copy.png", "OK", "evaluation", "part2"), "repeated RGB pixels"),
        ]
        for second, message in cases:
            with self.subTest(message=message):
                self.write_manifest([calibration, second])
                with self.assertRaisesRegex(ValueError, message):
                    ev.read_manifest(self.manifest)

    def test_calibration_only_uses_baseline_calibration_rows(self):
        rows = [dict(label=label, score=score, split=split, brightness=brightness)
                for label, score, split, brightness in [
                    ("OK", 0.2, "calibration", 1.0), ("NOK", 0.9, "calibration", 1.0),
                    ("NOK", 0.1, "evaluation", 1.0), ("NOK", 0.1, "calibration", 0.5)]]
        self.assertEqual(ev.select_threshold(rows), 0.9)
        with self.assertRaisesRegex(ValueError, "requires independent"):
            ev.select_threshold(rows[1:])

    @patch.object(ev.ort, "InferenceSession", return_value=MeanSession())
    def test_labeled_evaluation_report(self, session_factory):
        self.write_manifest([
            ("cal-ok", "a.png", "OK", "calibration", ""),
            ("cal-nok", "b.png", "NOK", "calibration", ""),
            ("eval-ok", "c.png", "OK", "evaluation", ""),
            ("eval-nok", "d.png", "NOK", "evaluation", ""),
        ])
        for name, value in zip("abcd", (10, 125, 20, 200)):
            Image.new("RGB", (6, 9), (value,) * 3).save(self.root / f"{name}.png")
        model = self.root / "fixture.onnx"
        model.write_bytes(b"fixture")
        report = ev.evaluate(model, self.manifest, calibrate=True, brightness=[0.5, 1.0])
        session_factory.assert_called_once()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["model"]["sha256"], hashlib.sha256(b"fixture").hexdigest())
        self.assertEqual(report["dataset"]["unique_images"], 4)
        self.assertEqual(len(report["predictions"]), 8)
        self.assertAlmostEqual(report["config"]["threshold"], 125 / 255, places=6)
        evaluation = report["splits"]["evaluation"]
        self.assertEqual(evaluation["unique_images"], 2)
        self.assertEqual(evaluation["conditions"]["1.0"]["at_threshold"]["tp"], 1)
        self.assertEqual(evaluation["conditions"]["0.5"]["at_threshold"]["fn"], 1)
        self.assertGreaterEqual(evaluation["conditions"]["1.0"]["latency"]["inference_ms"]["p99"], 0)


if __name__ == "__main__":
    unittest.main()
