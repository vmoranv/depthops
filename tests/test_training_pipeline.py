from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from scripts import extract_features, model_benchmark, train_pose


def fake_landmarks() -> np.ndarray:
    points = np.zeros((33, 3), dtype=np.float32)
    points[:, 0] = 0.5
    points[:, 1] = 0.5
    points[:, 2] = 0.9
    points[11, 1] = 0.3
    points[12, 1] = 0.3
    points[23, 1] = 0.6
    points[24, 1] = 0.6
    points[27, 1] = 0.9
    points[28, 1] = 0.9
    return points


class FeatureExtractionTests(unittest.TestCase):
    def test_extract_windows_skips_invalid_frames(self) -> None:
        frames = [fake_landmarks() for _ in range(16)]
        frames[3] = None
        invalid = fake_landmarks()
        invalid[:, 2] = 0.0
        frames[7] = invalid
        result = extract_features.extract_windows(frames, 640, 480, stride=4, window=16)
        self.assertEqual(result["features"].shape, (14, 102))
        self.assertEqual(result["features"].dtype, np.float32)
        self.assertEqual(result["windows"].shape, (0, 16, 102))
        self.assertEqual(len(result["frame_indices"]), 14)
        self.assertNotIn(3, result["frame_indices"])
        self.assertNotIn(7, result["frame_indices"])

        clean = extract_features.extract_windows(
            [fake_landmarks() for _ in range(24)], 640, 480, stride=4, window=16
        )
        self.assertEqual(clean["windows"].shape, (3, 16, 102))
        self.assertEqual(clean["frame_indices"][:3], [0, 1, 2])

    def test_extract_video_missing_model_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            video.write_bytes(b"not-a-real-video")
            with self.assertRaises(FileNotFoundError):
                extract_features.extract_video(video, root / "missing.task")


class PoseTrainingTests(unittest.TestCase):
    def test_models_forward_shape(self) -> None:
        inputs = torch.zeros(2, 102, 16)
        self.assertEqual(tuple(train_pose.PoseCNN()(inputs).shape), (2, 4))
        self.assertEqual(tuple(train_pose.PoseMLP()(inputs).shape), (2, 4))

    def test_compute_metrics_handles_zero_denominators(self) -> None:
        metrics = train_pose.compute_metrics([0, 0, 1, 2], [0, 1, 1, 1])
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertEqual(
            metrics["confusion_matrix"],
            [[1, 1, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
        )
        per_class = metrics["per_class"]
        self.assertEqual(len(per_class), 4)
        self.assertEqual(per_class[0]["support"], 2)
        self.assertIsNone(per_class[3]["precision"])
        self.assertIsNone(per_class[3]["recall"])
        self.assertIsNone(per_class[3]["f1"])
        self.assertIsNotNone(metrics["macro_f1"])
        empty = train_pose.compute_metrics([], [])
        self.assertIsNone(empty["accuracy"])
        self.assertIsNone(empty["macro_f1"])

    def test_train_cnn_and_mlp_on_synthetic_data(self) -> None:
        data = train_pose.synthetic_smoke_data(seed=1)
        for model_name in ("cnn", "mlp"):
            with tempfile.TemporaryDirectory() as directory:
                result = train_pose.train_model(
                    data,
                    model=model_name,
                    seed=42,
                    epochs=2,
                    batch_size=8,
                    output_dir=directory,
                )
                self.assertEqual(result["model"], model_name)
                self.assertGreaterEqual(result["best_epoch"], 1)
                self.assertEqual(len(result["history"]), result["epochs_run"])
                for key in (
                    "train_loss",
                    "train_acc",
                    "val_loss",
                    "val_acc",
                    "val_macro_f1",
                ):
                    self.assertIn(key, result["history"][0])
                for split in ("val", "test"):
                    metrics = result["metrics"][split]
                    self.assertEqual(len(metrics["confusion_matrix"]), 4)
                    self.assertEqual(len(metrics["per_class"]), 4)
                    self.assertIn("macro_f1", metrics)
                output = Path(directory)
                for name in ("best.pt", "metrics.json", "history.json"):
                    self.assertTrue((output / name).is_file())
                saved = json.loads(
                    (output / "metrics.json").read_text(encoding="utf-8")
                )
                self.assertIn("val", saved)

    def test_early_stopping_with_constant_validation_score(self) -> None:
        data = train_pose.synthetic_smoke_data(seed=2)
        flat_metrics = {
            "accuracy": 0.25,
            "macro_f1": 0.25,
            "per_class": [],
            "confusion_matrix": [[0] * 4 for _ in range(4)],
        }
        with mock.patch.object(
            train_pose, "compute_metrics", return_value=flat_metrics
        ):
            result = train_pose.train_model(data, epochs=10, patience=2, batch_size=8)
        self.assertEqual(result["epochs_run"], 3)
        self.assertEqual(result["best_epoch"], 1)

    def test_export_onnx_matches_ort(self) -> None:
        torch.manual_seed(0)
        network = train_pose.PoseCNN().eval()
        data = train_pose.synthetic_smoke_data(seed=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.onnx"
            result = train_pose.export_onnx(
                network, path, val_x=data["val_x"], val_y=data["val_y"]
            )
            self.assertEqual(result["opset"], 17)
            self.assertLessEqual(result["max_abs_error"], 1e-4)
            self.assertEqual(result["label_agreement"], 1.0)
            self.assertTrue(result["passed"])
            self.assertTrue(path.is_file())

            bench = model_benchmark.benchmark_model(
                path, kind="pose", runs=3, target_p95_ms=1000.0
            )
            self.assertEqual(bench["denominator"], 3)
            self.assertEqual(bench["status"], "PASS")
            self.assertEqual(bench["input_shape"], [1, 102, 16])
            self.assertIn("provider", bench)
            self.assertIsNotNone(bench["measured"]["p50_ms"])
            self.assertIsNotNone(bench["measured"]["p95_ms"])
            self.assertIn("p95_ms", bench["target"])

            out_path = Path(directory) / "bench.json"
            self.assertEqual(
                model_benchmark.main(
                    [
                        "--model",
                        str(path),
                        "--kind",
                        "pose",
                        "--runs",
                        "2",
                        "--output",
                        str(out_path),
                        "--target-p95-ms",
                        "1000",
                    ]
                ),
                0,
            )
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["denominator"], 2)

    def test_benchmark_missing_model_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out_path = Path(directory) / "bench.json"
            code = model_benchmark.main(
                [
                    "--model",
                    str(Path(directory) / "missing.onnx"),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertNotEqual(code, 0)
            self.assertFalse(out_path.exists())


if __name__ == "__main__":
    unittest.main()
