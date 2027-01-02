"""Extract MediaPipe pose landmarks into cached 102-d feature windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VISION_SRC = ROOT / "services" / "vision-service"
for _path in (VISION_SRC, ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from src.features import (  # noqa: E402
    FEATURE_DIM,
    WINDOW_SIZE,
    frame_features,
    stack_windows,
)

from scripts.dataset import sha256_file  # noqa: E402


def continuous_windows(
    features: np.ndarray, indices: np.ndarray, window: int, stride: int
) -> np.ndarray:
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    if indices.shape != (len(features),) or indices.dtype.kind not in "iu":
        raise ValueError("expected one integer frame index per feature")
    if len(indices) and (indices[0] < 0 or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("frame indices must be nonnegative and strictly increasing")
    if features.shape != (len(indices), FEATURE_DIM) or not np.isfinite(features).all():
        raise ValueError(f"expected finite features with shape (N,{FEATURE_DIM})")
    gaps = np.flatnonzero(np.diff(indices) != 1) + 1
    batches = [
        stack_windows(run, window=window, stride=stride)
        for run in np.split(features, gaps)
        if len(run) >= window
    ]
    if not batches:
        return np.zeros((0, window, FEATURE_DIM), dtype=np.float32)
    return np.concatenate(batches)


def extract_windows(
    landmark_frames: list[Any],
    width: int,
    height: int,
    stride: int = 4,
    window: int = WINDOW_SIZE,
) -> dict:
    features: list[np.ndarray] = []
    frame_indices: list[int] = []
    for index, frame in enumerate(landmark_frames):
        if frame is None:
            continue
        vector = frame_features(frame, width, height)
        if vector is None:
            continue
        array = np.asarray(vector, dtype=np.float32).reshape(-1)
        if array.size != FEATURE_DIM:
            raise ValueError(f"expected {FEATURE_DIM} features, got {array.size}")
        features.append(array)
        frame_indices.append(index)
    feature_array = np.asarray(features, dtype=np.float32).reshape(-1, FEATURE_DIM)
    windows = continuous_windows(
        feature_array, np.asarray(frame_indices, dtype=np.int64), window, stride
    )
    return {
        "features": feature_array,
        "windows": windows,
        "frame_indices": frame_indices,
    }


def extract_video(
    video_path: str | Path,
    model_path: str | Path,
    *,
    fps: float = 5,
    stride: int = 4,
    window: int = WINDOW_SIZE,
) -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    video_path = Path(video_path)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"pose model not found: {model_path}")
    if not video_path.is_file():
        raise FileNotFoundError(f"video not found: {video_path}")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open video: {video_path}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    if not np.isfinite(source_fps) or source_fps <= 0 or source_fps < fps:
        capture.release()
        raise ValueError(f"invalid source FPS {source_fps} for requested FPS {fps}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = source_fps / fps
    landmark_frames: list[Any] = []
    sample_times: list[float] = []
    next_sample = 0.0
    frame_index = 0
    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                if frame_index + 1e-9 >= next_sample:
                    sample_times.append(frame_index / source_fps)
                    next_sample += step
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = int(round(frame_index * 1000.0 / source_fps))
                    result = landmarker.detect_for_video(image, timestamp_ms)
                    if result.pose_landmarks:
                        landmarks = [
                            [lm.x, lm.y, lm.visibility]
                            for lm in result.pose_landmarks[0]
                        ]
                        landmark_frames.append(landmarks)
                    else:
                        landmark_frames.append(None)
                frame_index += 1
    finally:
        capture.release()

    result = extract_windows(
        landmark_frames, width, height, stride=stride, window=window
    )
    valid = result["frame_indices"]
    result["times_sec"] = np.asarray([sample_times[i] for i in valid], dtype=np.float64)
    points = np.asarray([landmark_frames[i] for i in valid], dtype=np.float32)
    result["landmarks_px"] = points.reshape(-1, 33, 3) * np.asarray(
        [width, height, 1], dtype=np.float32
    )
    result.update(
        {
            "video_sha256": sha256_file(video_path),
            "model_sha256": sha256_file(model_path),
            "fps": float(fps),
            "stride": int(stride),
            "window": int(window),
            "width": width,
            "height": height,
        }
    )
    return result


def save_npz(result: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "features": np.asarray(result["features"], dtype=np.float32),
        "windows": np.asarray(result["windows"], dtype=np.float32),
        "frame_indices": np.asarray(result["frame_indices"], dtype=np.int64),
    }
    metadata = {key: value for key, value in result.items() if key not in arrays}
    for key, value in metadata.items():
        arrays[f"meta_{key}"] = np.asarray(value)
    np.savez(output, **arrays)


def load_npz(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        result: dict[str, Any] = {key: data[key] for key in data.files}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract pose feature windows")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--window", type=int, default=WINDOW_SIZE)
    args = parser.parse_args(argv)
    result = extract_video(
        args.video, args.model, fps=args.fps, stride=args.stride, window=args.window
    )
    save_npz(result, args.output)
    summary = {
        "frames": int(result["features"].shape[0]),
        "windows": int(result["windows"].shape[0]),
        "video_sha256": result["video_sha256"],
        "model_sha256": result["model_sha256"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
