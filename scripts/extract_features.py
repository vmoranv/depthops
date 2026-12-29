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
    if features:
        feature_array = np.stack(features).astype(np.float32)
        windows = stack_windows(feature_array, window=window, stride=stride)
        windows = np.asarray(windows, dtype=np.float32)
    else:
        feature_array = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        windows = np.zeros((0, window, FEATURE_DIM), dtype=np.float32)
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
    if fps <= 0:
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
    if source_fps <= 0:
        source_fps = 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = source_fps / fps
    landmark_frames: list[Any] = []
    next_sample = 0.0
    frame_index = 0
    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                if frame_index + 1e-9 >= next_sample:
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
