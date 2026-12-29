from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from scripts import calibrate_depth

ROOT = Path(__file__).resolve().parents[1]
VISION_SRC = ROOT / "services" / "vision-service"
if str(VISION_SRC) not in sys.path:
    sys.path.insert(0, str(VISION_SRC))

from src import depth  # noqa: E402


def make_samples(count: int = 40) -> dict[str, list[float]]:
    return {
        "far": list(np.linspace(0.95, 1.05, count)),
        "mid": list(np.linspace(1.95, 2.05, count)),
        "near": list(np.linspace(2.95, 3.05, count)),
    }


class DepthCalibrationTests(unittest.TestCase):
    def test_compute_anchors_and_boundaries(self) -> None:
        result = depth.compute_anchors(make_samples(31), min_samples=30)
        self.assertAlmostEqual(result["anchors"]["far"], 1.0, places=6)
        self.assertAlmostEqual(result["anchors"]["mid"], 2.0, places=6)
        self.assertAlmostEqual(result["anchors"]["near"], 3.0, places=6)
        self.assertEqual(result["sample_counts"], {"far": 31, "mid": 31, "near": 31})

        with self.assertRaises(ValueError):
            depth.compute_anchors(
                {"far": [1.0] * 29, "mid": [2.0] * 30, "near": [3.0] * 30}
            )

        with self.assertRaises(ValueError):
            depth.compute_anchors(
                {"far": [3.0] * 30, "mid": [2.0] * 30, "near": [1.0] * 30}
            )

        overlap = {
            "far": list(np.linspace(0.0, 2.0, 40)),
            "mid": list(np.linspace(1.0, 3.0, 40)),
            "near": list(np.linspace(4.0, 5.0, 40)),
        }
        with self.assertRaises(ValueError):
            depth.compute_anchors(overlap)

    def test_depth_score_endpoints_and_clamping(self) -> None:
        anchors = {"far": 1.0, "mid": 2.0, "near": 3.0}
        self.assertAlmostEqual(depth.depth_score(1.0, anchors), 0.0)
        self.assertAlmostEqual(depth.depth_score(2.0, anchors), 0.5)
        self.assertAlmostEqual(depth.depth_score(3.0, anchors), 1.0)
        self.assertAlmostEqual(depth.depth_score(1.5, anchors), 0.25)
        self.assertAlmostEqual(depth.depth_score(2.5, anchors), 0.75)
        self.assertAlmostEqual(depth.depth_score(0.0, anchors), 0.0)
        self.assertAlmostEqual(depth.depth_score(9.0, anchors), 1.0)
        with self.assertRaises(ValueError):
            depth.depth_score(1.5, {"far": 3.0, "mid": 2.0, "near": 1.0})
        with self.assertRaises(ValueError):
            depth.depth_score(1.5, {"far": 1.0})

    def test_calibration_roundtrip_and_validation(self) -> None:
        anchors_result = depth.compute_anchors(make_samples())
        calibration = depth.make_calibration(
            anchors_result,
            version="cam01-20261229",
            device_id="cam01",
            created_at=datetime(2026, 12, 29, tzinfo=timezone.utc),
        )
        self.assertEqual(depth.validate_calibration(calibration), calibration)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            depth.save_calibration(path, calibration)
            loaded = depth.load_calibration(path)
            self.assertEqual(loaded, calibration)
            self.assertEqual(loaded["anchors"], calibration["anchors"])

        bad = dict(calibration)
        bad["anchors"] = {"far": 3.0, "mid": 2.0, "near": 1.0}
        with self.assertRaises(ValueError):
            depth.validate_calibration(bad)
        with self.assertRaises(ValueError):
            depth.validate_calibration({"schema_version": "1.0"})

    def test_calibrate_from_samples_writes_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cal.json"
            calibration = calibrate_depth.calibrate_from_samples(
                make_samples(), version="cam01-20261229", output_path=path
            )
            self.assertTrue(path.is_file())
            self.assertEqual(calibration["version"], "cam01-20261229")
            self.assertEqual(calibration["device_id"], "cam01")
            self.assertEqual(depth.load_calibration(path), calibration)
            with self.assertRaises(ValueError):
                calibrate_depth.calibrate_from_samples(
                    {"far": [1.0], "mid": [2.0], "near": [3.0]}, version="bad"
                )

    def test_cli_builds_calibration_from_samples_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples_path = root / "samples.json"
            output_path = root / "calibration.json"
            samples_path.write_text(json.dumps(make_samples()), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                code = calibrate_depth.main(
                    [
                        "--samples-json",
                        str(samples_path),
                        "--version",
                        "cam01-20261229",
                        "--output",
                        str(output_path),
                    ]
                )
            self.assertEqual(code, 0)
            loaded = depth.load_calibration(output_path)
            self.assertEqual(loaded["version"], "cam01-20261229")

            bad_path = root / "bad_samples.json"
            bad_path.write_text(
                json.dumps({"far": [1.0], "mid": [2.0], "near": [3.0]}),
                encoding="utf-8",
            )
            bad_output = root / "bad_cal.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = calibrate_depth.main(
                    [
                        "--samples-json",
                        str(bad_path),
                        "--version",
                        "cam01-20261229",
                        "--output",
                        str(bad_output),
                    ]
                )
            self.assertNotEqual(code, 0)
            self.assertFalse(bad_output.exists())

    def test_measure_samples_with_tiny_depth_onnx(self) -> None:
        import torch
        from torch import nn

        class TinyDepth(nn.Module):
            def forward(self, image: torch.Tensor) -> torch.Tensor:
                return image.mean(dim=1, keepdim=True)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "depth.onnx"
            torch.onnx.export(
                TinyDepth().eval(),
                torch.zeros(1, 3, 252, 448),
                str(model_path),
                input_names=["image"],
                output_names=["depth"],
                opset_version=17,
                dynamo=False,
            )
            image_path = root / "frame.png"
            image = np.zeros((120, 160, 3), dtype=np.uint8)
            image[:, :] = (40, 120, 200)
            self.assertTrue(cv2.imwrite(str(image_path), image))
            items = {"far": [{"image": str(image_path), "bbox": [10, 10, 140, 100]}]}
            measured = calibrate_depth.measure_samples(model_path, items)
            self.assertEqual(list(measured), ["far"])
            self.assertEqual(len(measured["far"]), 1)
            self.assertTrue(np.isfinite(measured["far"][0]))

            missing = {
                "far": [{"image": str(root / "missing.png"), "bbox": [1, 1, 5, 5]}]
            }
            with self.assertRaises(FileNotFoundError):
                calibrate_depth.measure_samples(model_path, missing)
            with self.assertRaises(FileNotFoundError):
                calibrate_depth.measure_samples(root / "missing.onnx", items)


if __name__ == "__main__":
    unittest.main()
