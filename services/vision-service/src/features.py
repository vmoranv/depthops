from __future__ import annotations

import numpy as np

LANDMARKS = 33
FEATURE_DIM = 102
WINDOW_SIZE = 16
DEFAULT_VISIBILITY = 0.5

_HIP_INDICES = (23, 24)
_SHOULDER_INDICES = (11, 12)
_ANKLE_INDICES = (27, 28)


def frame_features(
    landmarks: np.ndarray,
    width: float,
    height: float,
    visibility_threshold: float = DEFAULT_VISIBILITY,
) -> np.ndarray | None:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != LANDMARKS or points.shape[1] < 3:
        return None
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        return None

    vis = points[:, 2]
    visible = np.isfinite(vis) & (vis >= visibility_threshold)
    xs = points[:, 0] * width
    ys = points[:, 1] * height
    coords_finite = np.isfinite(xs) & np.isfinite(ys)

    hip_ids = list(_HIP_INDICES)
    shoulder_ids = list(_SHOULDER_INDICES)
    if not all(visible[i] and coords_finite[i] for i in hip_ids + shoulder_ids):
        return None

    hip_x = 0.5 * (xs[23] + xs[24])
    hip_y = 0.5 * (ys[23] + ys[24])
    shoulder_x = 0.5 * (xs[11] + xs[12])
    shoulder_y = 0.5 * (ys[11] + ys[12])
    scale = float(np.hypot(shoulder_x - hip_x, shoulder_y - hip_y))
    if not np.isfinite(scale) or scale <= 1e-6:
        return None

    features = np.zeros(FEATURE_DIM, dtype=np.float32)
    for i in range(LANDMARKS):
        if visible[i] and coords_finite[i]:
            base = i * 3
            features[base] = (xs[i] - hip_x) / scale
            features[base + 1] = (ys[i] - hip_y) / scale
            features[base + 2] = vis[i]

    ankle_ids = [i for i in _ANKLE_INDICES if visible[i] and coords_finite[i]]
    if ankle_ids:
        foot_x = float(np.mean(xs[ankle_ids]))
        foot_y = float(np.mean(ys[ankle_ids]))
        features[99] = foot_x / width
        features[100] = foot_y / height
        features[101] = 1.0

    return features


def stack_windows(
    sequence: np.ndarray,
    window: int = WINDOW_SIZE,
    stride: int = 4,
) -> np.ndarray:
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError("sequence must be 2-D")
    if seq.shape[1] != FEATURE_DIM:
        raise ValueError(f"sequence must have {FEATURE_DIM} features")

    frames = seq.shape[0]
    if frames < window:
        return np.zeros((0, window, FEATURE_DIM), dtype=np.float32)
    count = (frames - window) // stride + 1
    starts = [i * stride for i in range(count)]
    return np.stack([seq[start : start + window] for start in starts]).astype(
        np.float32, copy=False
    )
