# ruff: noqa: E402
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src.depth import (  # noqa: E402
    compute_anchors,
    depth_score,
    load_calibration,
    make_calibration,
    preprocess_depth,
    restore_depth_map,
    roi_score,
    save_calibration,
    validate_calibration,
)


class DepthPreprocessTests(unittest.TestCase):
    def test_preprocess_shape_normalization_and_restore(self) -> None:
        image = np.full((100, 200, 3), 128, dtype=np.uint8)
        tensor, transform = preprocess_depth(image, target_hw=(28, 56))
        self.assertEqual(tensor.shape, (1, 3, 28, 56))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(transform["original_hw"], (100, 200))
        self.assertEqual(transform["target_hw"], (28, 56))
        self.assertEqual(transform["resized_hw"], (28, 56))
        self.assertEqual(transform["pad_left"], 0)
        self.assertEqual(transform["pad_top"], 0)
        expected = (128 / 255.0 - 0.485) / 0.229
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), expected, places=4)

        depth = np.full((28, 56), 2.5, dtype=np.float32)
        restored = restore_depth_map(depth, transform)
        self.assertEqual(restored.shape, (100, 200))
        np.testing.assert_allclose(restored, 2.5, atol=1e-5)

    def test_preprocess_pads_square_image(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        tensor, transform = preprocess_depth(image, target_hw=(28, 56))
        self.assertEqual(transform["resized_hw"], (28, 28))
        self.assertEqual(transform["pad_left"], 14)
        self.assertEqual(transform["pad_top"], 0)
        np.testing.assert_array_equal(tensor[0, :, :, :14], 0.0)
        np.testing.assert_array_equal(tensor[0, :, :, 42:], 0.0)

        depth = np.ones((28, 56), dtype=np.float32)
        restored = restore_depth_map(depth[None, :, :], transform)
        self.assertEqual(restored.shape, (100, 100))
        self.assertAlmostEqual(float(restored[50, 50]), 1.0, places=5)

    def test_preprocess_rejects_non_multiple_of_14(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_depth(np.zeros((10, 10, 3), dtype=np.uint8), target_hw=(30, 28))


class RoiScoreTests(unittest.TestCase):
    def test_roi_inset_and_quantile(self) -> None:
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[15:85, 15:85] = 10.0
        self.assertAlmostEqual(roi_score(depth, (0, 0, 100, 100)), 10.0)
        values = np.arange(100, dtype=np.float32).reshape(10, 10)
        self.assertAlmostEqual(
            roi_score(values, (0, 0, 10, 10), inset=0.0, quantile=0.75),
            float(np.quantile(values, 0.75)),
        )

    def test_roi_requires_half_valid_pixels(self) -> None:
        depth = np.ones((10, 10), dtype=np.float32)
        depth.flat[:49] = np.nan
        self.assertIsNotNone(roi_score(depth, (0, 0, 10, 10), inset=0.0))
        depth = np.ones((10, 10), dtype=np.float32)
        depth.flat[:51] = np.nan
        self.assertIsNone(roi_score(depth, (0, 0, 10, 10), inset=0.0))

    def test_roi_rejects_degenerate_or_outside_bbox(self) -> None:
        depth = np.ones((10, 10), dtype=np.float32)
        self.assertIsNone(roi_score(depth, (5, 5, 5, 9)))
        self.assertIsNone(roi_score(depth, (20, 20, 30, 30)))


class AnchorTests(unittest.TestCase):
    def _samples(self) -> dict[str, list[float]]:
        return {
            "far": [1.0 + 0.001 * i for i in range(30)],
            "mid": [2.0 + 0.001 * i for i in range(30)],
            "near": [3.0 + 0.001 * i for i in range(30)],
        }

    def test_compute_anchors_and_iqr(self) -> None:
        result = compute_anchors(self._samples())
        self.assertEqual(result["sample_counts"], {"far": 30, "mid": 30, "near": 30})
        self.assertAlmostEqual(
            result["anchors"]["far"], np.median(self._samples()["far"])
        )
        self.assertLess(result["iqr"]["far"][1], result["iqr"]["mid"][0])
        self.assertLess(result["iqr"]["mid"][1], result["iqr"]["near"][0])

    def test_compute_anchors_rejects_bad_samples(self) -> None:
        samples = self._samples()
        samples["far"] = samples["far"][:29]
        with self.assertRaises(ValueError):
            compute_anchors(samples)

        samples = self._samples()
        samples["far"] = [4.0] * 30
        with self.assertRaises(ValueError):
            compute_anchors(samples)

        overlap = {
            "far": [1.0] * 15 + [1.9] * 15,
            "mid": [1.8] * 15 + [2.5] * 15,
            "near": [3.0] * 30,
        }
        with self.assertRaises(ValueError):
            compute_anchors(overlap)

    def test_depth_score_mapping_and_validation(self) -> None:
        anchors = {"far": 1.0, "mid": 2.0, "near": 3.0}
        self.assertAlmostEqual(depth_score(1.0, anchors), 0.0)
        self.assertAlmostEqual(depth_score(1.5, anchors), 0.25)
        self.assertAlmostEqual(depth_score(2.0, anchors), 0.5)
        self.assertAlmostEqual(depth_score(2.5, anchors), 0.75)
        self.assertAlmostEqual(depth_score(3.0, anchors), 1.0)
        self.assertAlmostEqual(depth_score(0.0, anchors), 0.0)
        self.assertAlmostEqual(depth_score(4.0, anchors), 1.0)
        with self.assertRaises(ValueError):
            depth_score(1.0, {"far": 2.0, "mid": 1.0, "near": 3.0})
        with self.assertRaises(ValueError):
            depth_score(float("nan"), anchors)
        with self.assertRaises(ValueError):
            depth_score(1.0, {"far": 1.0, "mid": 2.0})

    def test_calibration_roundtrip_and_validation(self) -> None:
        anchors = compute_anchors(self._samples())
        calibration = make_calibration(
            anchors,
            version="cam01-20261228",
            created_at=datetime(2026, 12, 28, tzinfo=timezone.utc),
        )
        self.assertEqual(calibration["schema_version"], "1.0")
        self.assertEqual(calibration["created_at"], "2026-12-28T00:00:00Z")
        self.assertEqual(validate_calibration(calibration), calibration)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            save_calibration(path, calibration)
            loaded = load_calibration(path)
            self.assertEqual(loaded, calibration)

        broken = dict(calibration)
        del broken["anchors"]
        with self.assertRaises(ValueError):
            validate_calibration(broken)
        bad_order = {**calibration, "anchors": {"far": 3.0, "mid": 2.0, "near": 1.0}}
        with self.assertRaises(ValueError):
            validate_calibration(bad_order)


if __name__ == "__main__":
    unittest.main()
