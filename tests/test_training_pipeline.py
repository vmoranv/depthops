from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from scripts import (
    ablate_pose,
    build_dataset,
    extract_features,
    model_benchmark,
    prepare_four,
    prepare_omnifall,
    train_pose,
)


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


class FourClassTests(unittest.TestCase):
    def setUp(self):
        frames = np.arange(16)
        self.features = np.zeros((16, 102), np.float32)
        self.features[5:, 99:] = [0.5, 0.8, 1]
        self.pose = {
            "features": self.features,
            "times_sec": frames / 5,
            "frame_indices": frames,
        }
        self.polygon = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]

    def sample(self, label, visits):
        return next(
            prepare_four.window_targets(
                self.pose, [(0, 4, label)], [], self.polygon, visits
            )
        )[1:4]

    def test_manual_truth_is_independent_of_ankles_and_fall_has_priority(self):
        visits = [(1, 4)]
        self.assertEqual(self.sample(12, visits), (3, 1, True))
        self.assertEqual(self.sample(2, visits), (2, 2, True))
        self.assertEqual(self.sample(13, [(1.01, 4)]), (1, 1, True))
        self.assertEqual(self.sample(8, [(0, 3)]), (0, 0, True))
        self.features[8, 101] = 0
        self.assertEqual(self.sample(8, visits), (3, 0, False))
        self.pose["frame_indices"][7:] += 1
        self.assertEqual(
            list(
                prepare_four.window_targets(
                    self.pose, [(0, 4, 1)], [], self.polygon, visits
                )
            ),
            [],
        )

    def test_ablation_counts_rejections_as_misses(self):
        logits = np.array([[8.0, 0, 0], [0, 0, 8], [0, 0, 0]])
        raw, gated = ablate_pose.classify(logits, np.ones(3, bool), actions_only=True)
        self.assertEqual(raw.tolist(), [3, 2, 3])
        self.assertEqual(gated.tolist(), [3, 2, 4])
        metrics = train_pose.compute_metrics([3, 2, 3], gated, include_unknown=True)
        self.assertEqual(metrics["confusion_matrix"][3], [0, 0, 0, 1, 1])
        self.assertEqual(metrics["per_class"][3]["recall"], 0.5)
        with self.assertRaises(ValueError):
            train_pose.compute_metrics([3], [-1])


class OmniFallTests(unittest.TestCase):
    def test_end_frame_target_and_pose_gaps(self):
        frames = np.arange(32)
        cache = {
            "features": frames[:, None],
            "times_sec": frames / 5,
            "frame_indices": frames,
        }
        segments = [(0, 3, 5), (3, 3.8, 1), (3.8, 4.6, 2), (4.6, 5.4, 6), (5.4, 7, 9)]
        windows = list(prepare_omnifall.labeled_windows(cache, segments))
        self.assertEqual([(y, t) for _, y, t in windows], [(1, 3), (1, 3.8), (0, 4.6)])
        cache["frame_indices"] = np.where(frames >= 12, frames + 1, frames)
        self.assertEqual(list(prepare_omnifall.labeled_windows(cache, segments)), [])

    def test_zero_duration_and_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / "splits/syn/random"
            splits.mkdir(parents=True)
            (root / "labels").mkdir()
            for name in ("train", "val", "test"):
                (splits / f"{name}.csv").write_text(f"path\n{name}\n")
            (root / "labels/of-syn.csv").write_text(
                "path,label,start,end\ntrain,5,0,5\ntrain,1,5,5\nval,2,0,5\ntest,0,0,5\n"
            )
            _, segments = prepare_omnifall.load_annotations(root)
            self.assertEqual(segments["train"], [(0, 5, 5)])
            (splits / "test.csv").write_text("path\ntrain\n")
            with self.assertRaisesRegex(ValueError, "duplicate recording"):
                prepare_omnifall.load_annotations(root)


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

    def test_window_restarts_after_invalid_pose(self) -> None:
        frame = fake_landmarks()
        frames = [frame] * 8 + [None] * 10 + [frame] * 8
        result = extract_features.extract_windows(frames, 640, 480)
        self.assertEqual(len(result["windows"]), 0)
        result = extract_features.extract_windows(frames + [frame] * 8, 640, 480)
        self.assertEqual(len(result["windows"]), 1)

    def test_build_training_npz_from_labeled_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for i, split in enumerate(("train", "val", "test")):
                for j, action in enumerate(train_pose.CLASS_NAMES):
                    records.append(
                        dict(
                            source="self_recorded",
                            license="test",
                            consent_ref="test",
                            participant_group=split,
                            recording_id=split,
                            scene="room",
                            camera="cam",
                            start_sec=4 * j,
                            end_sec=4 * (j + 1),
                            action=action,
                            region="zone",
                            near=False,
                            expected_alarm_level="NONE",
                            split=split,
                            delete_by="2099-01-01",
                        )
                    )
                cache = extract_features.extract_windows(
                    [fake_landmarks()] * 80, 640, 480
                )
                cache["features"][:, 0] = np.arange(80)
                cache.update(
                    video_sha256=str(i) * 64,
                    model_sha256="f" * 64,
                    fps=5,
                    window=16,
                    stride=4,
                )
                extract_features.save_npz(cache, root / f"{split}.npz")
            index = root / "index.json"
            index.write_text(json.dumps(records), encoding="utf-8")
            output = root / "dataset.npz"
            args = [
                "--index",
                str(index),
                "--features-dir",
                str(root),
                "--output",
                str(output),
            ]
            self.assertEqual(build_dataset.main(args), 0)
            data = train_pose.load_dataset(output)
            for split in ("train", "val", "test"):
                x, y = data[f"{split}_x"], data[f"{split}_y"]
                self.assertEqual(x.shape, (8, 16, 102))
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual(y.dtype, np.int64)
                self.assertEqual(y.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
                self.assertEqual(x[:, 0, 0].tolist(), [0, 4, 20, 24, 40, 44, 60, 64])
            records[0]["delete_by"] = "2000-01-01"
            with self.assertRaisesRegex(ValueError, "expired"):
                build_dataset.build_dataset(records, root)
            records[0]["delete_by"] = "2099-01-01"
            # Recompute windows even if an old cache contains a cross-gap window.
            cache["frame_indices"] = [*range(8), *range(9, 81)]
            extract_features.save_npz(cache, root / "test.npz")
            rebuilt = build_dataset.build_dataset(records, root)
            self.assertNotIn(0, rebuilt["test_y"])
            extract_features.save_npz(cache, root / "train.npz")
            with self.assertRaisesRegex(ValueError, "duplicate video"):
                build_dataset.build_dataset(records, root)

    def test_extract_video_missing_model_raises(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            video.write_bytes(b"not-a-real-video")
            with self.assertRaises(FileNotFoundError):
                extract_features.extract_video(video, root / "missing.task")


class PoseTrainingTests(unittest.TestCase):
    def test_binary_baseline_uses_separate_labels_and_head(self) -> None:
        data = train_pose.synthetic_smoke_data(seed=42)
        for split in ("train", "val", "test"):
            data[f"{split}_y"] %= 2
        result = train_pose.train_model(
            data, epochs=1, class_names=train_pose.FALL_CLASSES, balanced=True
        )
        classes = result["test"]["per_class"]
        self.assertEqual([row["name"] for row in classes], ["non_fall", "fall"])
        self.assertEqual(len(result["test"]["confusion_matrix"]), 2)
        data["train_y"][0] = 2
        with self.assertRaisesRegex(ValueError, "label outside"):
            train_pose.train_model(data, epochs=1, class_names=train_pose.FALL_CLASSES)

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
