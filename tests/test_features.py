# ruff: noqa: E402
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src.features import (  # noqa: E402
    DEFAULT_VISIBILITY,
    FEATURE_DIM,
    LANDMARKS,
    WINDOW_SIZE,
    frame_features,
    stack_windows,
)


def make_landmarks() -> np.ndarray:
    points = np.zeros((LANDMARKS, 3), dtype=np.float64)
    points[:, 0] = 0.5
    points[:, 1] = 0.5
    points[:, 2] = 0.9
    points[11, 1] = 0.4
    points[12, 1] = 0.4
    points[23, 1] = 0.6
    points[24, 1] = 0.6
    points[27] = (0.4, 0.9, 0.9)
    points[28] = (0.6, 0.9, 0.9)
    return points


class FeatureTests(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual((LANDMARKS, FEATURE_DIM, WINDOW_SIZE), (33, 102, 16))
        self.assertEqual(DEFAULT_VISIBILITY, 0.5)

    def test_frame_features_normalizes_around_hip(self) -> None:
        feats = frame_features(make_landmarks(), 640, 480)
        self.assertIsNotNone(feats)
        assert feats is not None
        self.assertEqual(feats.shape, (FEATURE_DIM,))
        self.assertEqual(feats.dtype, np.float32)
        np.testing.assert_allclose(
            feats[23 * 3 : 23 * 3 + 3], [0.0, 0.0, 0.9], atol=1e-5
        )
        np.testing.assert_allclose(
            feats[11 * 3 : 11 * 3 + 3], [0.0, -1.0, 0.9], atol=1e-5
        )
        np.testing.assert_allclose(feats[99:102], [0.5, 0.9, 1.0], atol=1e-5)

    def test_low_visibility_landmark_zeroed(self) -> None:
        points = make_landmarks()
        points[0] = (0.9, 0.9, 0.1)
        feats = frame_features(points, 640, 480)
        assert feats is not None
        np.testing.assert_array_equal(feats[0:3], [0.0, 0.0, 0.0])

    def test_invalid_scale_frames_return_none(self) -> None:
        points = make_landmarks()
        points[23, 2] = 0.1
        self.assertIsNone(frame_features(points, 640, 480))

        points = make_landmarks()
        points[11, 0] = np.nan
        self.assertIsNone(frame_features(points, 640, 480))

        points = make_landmarks()
        points[11, 1] = points[23, 1]
        points[12, 1] = points[24, 1]
        self.assertIsNone(frame_features(points, 640, 480))

        points = make_landmarks()
        points[11, 0] = points[23, 0]
        points[12, 0] = points[24, 0]
        points[11, 1] = points[23, 1]
        points[12, 1] = points[24, 1]
        self.assertIsNone(frame_features(points, 640, 480))

    def test_foot_point_missing_and_single_ankle(self) -> None:
        points = make_landmarks()
        points[27, 2] = 0.1
        points[28, 2] = 0.1
        feats = frame_features(points, 640, 480)
        assert feats is not None
        np.testing.assert_array_equal(feats[99:102], [0.0, 0.0, 0.0])

        points = make_landmarks()
        points[27] = (0.3, 0.8, 0.9)
        points[28, 2] = 0.1
        feats = frame_features(points, 640, 480)
        assert feats is not None
        np.testing.assert_allclose(feats[99:102], [0.3, 0.8, 1.0], atol=1e-5)

    def test_stack_windows(self) -> None:
        seq = np.arange(20 * FEATURE_DIM, dtype=np.float32).reshape(20, FEATURE_DIM)
        windows = stack_windows(seq, window=16, stride=4)
        self.assertEqual(windows.shape, (2, 16, FEATURE_DIM))
        self.assertEqual(windows.dtype, np.float32)
        np.testing.assert_array_equal(windows[0], seq[0:16])
        np.testing.assert_array_equal(windows[1], seq[4:20])

        short = stack_windows(seq[:15], window=16, stride=4)
        self.assertEqual(short.shape, (0, 16, FEATURE_DIM))


if __name__ == "__main__":
    unittest.main()
