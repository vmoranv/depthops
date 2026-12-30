# ruff: noqa: E402
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src import inference, main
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

from scripts.calibrate_depth import calibrate_from_samples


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
            created_at=datetime(2026, 12, 28, tzinfo=UTC),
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

    def test_rejects_bad_sample_counts_and_overlapping_iqr(self) -> None:
        calibration = make_calibration(compute_anchors(self._samples()), version="v1")
        for field, value in (
            ("sample_counts", {**calibration["sample_counts"], "far": 29}),
            ("iqr", {**calibration["iqr"], "mid": [1.0, 2.5]}),
            ("iqr", {**calibration["iqr"], "mid": [float("nan"), 2.5]}),
            ("aggregation", "p99"),
            ("target_hw", [256, 384]),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_calibration({**calibration, field: value})

    def test_pose_pipeline_starts_without_valid_depth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            settings = main.load_settings()
            settings.update(
                device_id="cam01",
                calibration_path=str(path),
                depth_model=str(path.with_suffix(".onnx")),
                pose_landmarker_model=__file__,
                pose_head_model=__file__,
            )
            with patch.object(main, "_REQUIRED_DEPS", ()):
                self.assertEqual(main.check_readiness(settings), (True, None))
            self.assertEqual(main._load_depth(settings), (None, "calibration_missing"))
            path.write_text("{", encoding="utf-8")
            self.assertIn("calibration_invalid", main._load_depth(settings)[1])
            calibrate_from_samples(
                self._samples(), version="v1", device_id="cam02", output_path=path
            )
            self.assertEqual(
                main._load_depth(settings), (None, "calibration_device_mismatch")
            )
            settings["device_id"] = "cam02"
            with (
                patch.object(inference, "PoseLandmarker"),
                patch.object(inference, "PoseClassifier"),
                patch.object(main, "MqttPublisher"),
                patch.object(main, "RtspSource"),
                patch.object(main, "VisionRuntime"),
                patch.object(main, "_mode"),
                patch.object(main, "_ready"),
                patch.object(main, "_model_loaded"),
                patch.object(main, "_degraded_reason"),
            ):
                try:
                    self.assertTrue(main._start_pipeline(settings))
                    stats = main._stats()
                    self.assertEqual(stats["mode"], "inference")
                    self.assertIn("depth_model_unavailable", stats["degraded_reason"])
                    self.assertIsNone(stats["calibration_version"])
                finally:
                    main._stop_pipeline()

    def test_model_binding_and_late_depth_result(self) -> None:
        calibration = calibrate_from_samples(
            {"near": [1.0] * 30, "mid": [2.0] * 30, "far": [3.0] * 30},
            version="v1",
            direction="decreasing",
            aggregation="p75",
            model_path=__file__,
            target_hw=(28, 28),
        )
        session = Mock()
        session.get_inputs.return_value = [Mock()]
        with patch.object(
            inference, "_create_session", return_value=(session, "CPUExecutionProvider")
        ):
            with self.assertRaisesRegex(ValueError, "target_hw"):
                inference.DepthEstimator(__file__, calibration)
            with self.assertRaisesRegex(ValueError, "model mismatch"):
                inference.DepthEstimator(
                    __file__, {**calibration, "model_sha256": "0" * 64}
                )
            estimator = inference.DepthEstimator(
                __file__, calibration, target_hw=(28, 28), timeout_sec=0.1
            )
        image = np.zeros((28, 28, 3), dtype=np.uint8)
        bbox = (0, 0, 28, 28)
        release = threading.Event()
        session.run.side_effect = lambda *_: release.wait(5)
        try:
            self.assertEqual(estimator.predict(image, bbox)["reason"], "depth_timeout")
            self.assertIsNone(estimator.predict(image, bbox)["depth_score"])
            self.assertEqual(session.run.call_count, 1)
        finally:
            release.set()
        self.assertTrue(estimator._running.acquire(timeout=1))
        estimator._running.release()
        session.run.side_effect = None
        values = np.ones((28, 28), dtype=np.float32)
        values[:, 16:] = 2.0
        session.run.return_value = [values]
        self.assertEqual(estimator.predict(image, bbox)["depth_score"], 0.5)
        self.assertIsNone(estimator.last_error)


if __name__ == "__main__":
    unittest.main()
