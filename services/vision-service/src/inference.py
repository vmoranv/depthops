from __future__ import annotations

import logging
import threading
import weakref
from concurrent.futures import Future
from pathlib import Path
from queue import SimpleQueue
from typing import Any

import numpy as np

from .depth import (
    DEPTH_QUANTILES,
    depth_score,
    model_sha256,
    preprocess_depth,
    restore_depth_map,
    roi_score,
    validate_calibration,
)

CLASS_NAMES = ("normal", "bend", "fall", "intrusion")
logger = logging.getLogger(__name__)


def _require_file(model_path: str | Path, label: str) -> Path:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _create_session(model_path: Path):
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in available:
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                logger.warning("Could not preload CUDA libraries", exc_info=True)
        try:
            session = ort.InferenceSession(
                str(model_path),
                providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ],
            )
            providers = session.get_providers()
            if providers and providers[0] == "CUDAExecutionProvider":
                return session, providers[0]
            logger.warning(
                "CUDA provider unavailable for %s: %s", model_path, providers
            )
        except Exception:
            logger.warning(
                "CUDA session failed for %s, using CPU", model_path, exc_info=True
            )
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    providers = session.get_providers()
    return session, providers[0] if providers else "CPUExecutionProvider"


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    total = np.sum(exp)
    if total <= 0 or not np.isfinite(total):
        return np.full_like(values, 1.0 / len(values), dtype=np.float64)
    return exp / total


class PoseLandmarker:
    def __init__(self, model_path: str | Path) -> None:
        self.model_path = _require_file(model_path, "pose landmarker model")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._last_timestamp_ms = -1
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict[str, Any]:
        import cv2

        frame = np.asarray(frame_bgr)
        if (
            frame.ndim != 3
            or frame.shape[2] < 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
        ):
            return {"landmarks": None, "bbox": None}
        height, width = int(frame.shape[0]), int(frame.shape[1])
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts = int(timestamp_ms)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        poses = getattr(result, "pose_landmarks", None)
        if not poses:
            return {"landmarks": None, "bbox": None}
        pose = poses[0]
        if len(pose) != 33:
            return {"landmarks": None, "bbox": None}
        points = np.array(
            [
                [
                    float(getattr(lm, "x", 0.0)),
                    float(getattr(lm, "y", 0.0)),
                    float(getattr(lm, "visibility", 0.0) or 0.0),
                ]
                for lm in pose
            ],
            dtype=np.float32,
        )
        visible = np.isfinite(points[:, 2]) & (points[:, 2] >= 0.5)
        xs = points[:, 0] * width
        ys = points[:, 1] * height
        valid = visible & np.isfinite(xs) & np.isfinite(ys)
        if not np.any(valid):
            return {"landmarks": points, "bbox": None}
        x1 = float(np.clip(np.min(xs[valid]), 0.0, float(width)))
        y1 = float(np.clip(np.min(ys[valid]), 0.0, float(height)))
        x2 = float(np.clip(np.max(xs[valid]), 0.0, float(width)))
        y2 = float(np.clip(np.max(ys[valid]), 0.0, float(height)))
        bbox = (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None
        return {"landmarks": points, "bbox": bbox}

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            try:
                landmarker.close()
            finally:
                self._landmarker = None


class PoseClassifier:
    def __init__(
        self,
        model_path: str | Path,
        *,
        model_version: str | None = None,
        head_mode: str = "pose",
    ) -> None:
        if head_mode not in ("pose", "actions_rule"):
            raise ValueError(f"unsupported pose head mode: {head_mode}")
        self.actions_only = head_mode == "actions_rule"
        path = _require_file(model_path, "pose classifier model")
        self.model_path = path
        self.model_version = model_version or path.stem
        self._session, self.provider = _create_session(path)
        model_input = self._session.get_inputs()[0]
        model_output = self._session.get_outputs()[0]
        count = 3 if self.actions_only else len(CLASS_NAMES)
        if model_input.shape != [1, 102, 16] or model_output.shape != [1, count]:
            raise ValueError(
                f"{head_mode} requires [1, 102, 16] -> [1, {count}], "
                f"got {model_input.shape} -> {model_output.shape}"
            )
        self._input_name = model_input.name

    def predict(self, window: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(window, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3:
            raise ValueError(f"expected a 2-D or 3-D window, got shape {arr.shape}")
        if arr.shape[1:] == (16, 102):
            arr = np.transpose(arr, (0, 2, 1))
        elif arr.shape[1:] != (102, 16):
            raise ValueError(
                f"expected window shaped (16,102) or (102,16), got {arr.shape[1:]}"
            )
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        logits = np.asarray(
            self._session.run(None, {self._input_name: arr})[0], dtype=np.float32
        )
        if logits.ndim == 2:
            logits = logits[0]
        probs = _softmax(logits)
        index = int(np.argmax(probs))
        return {
            "label": CLASS_NAMES[index],
            "conf": float(probs[index]),
            "logits": [float(v) for v in logits],
        }


class DepthEstimator:
    def __init__(
        self,
        model_path: str | Path,
        calibration: dict[str, Any] | None,
        *,
        target_hw: tuple[int, int] = (252, 448),
        model_version: str | None = None,
        timeout_sec: float = 0.5,
    ) -> None:
        path = _require_file(model_path, "depth model")
        self.model_path = path
        self.model_version = model_version or path.stem
        self.target_hw = target_hw
        if not np.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("depth timeout must be positive and finite")
        self.timeout_sec = timeout_sec
        self._running = threading.Lock()
        self.last_error: str | None = None
        self._session, self.provider = _create_session(path)
        self._input_name = self._session.get_inputs()[0].name
        self.calibration: dict[str, Any] | None = None
        self._calibration_error: str | None = None
        if calibration is None:
            self._calibration_error = "calibration_missing"
        else:
            try:
                self.calibration = validate_calibration(calibration)
            except ValueError:
                self._calibration_error = "calibration_invalid"
        if self.calibration is not None:
            expected_hash = self.calibration.get("model_sha256")
            if expected_hash and model_sha256(path) != expected_hash:
                raise ValueError("calibration model mismatch")
            if tuple(self.calibration.get("target_hw", target_hw)) != target_hw:
                raise ValueError("calibration target_hw mismatch")
            # ORT CUDA retains per-thread resources. Keep one thread per session.
            self._requests = SimpleQueue()
            worker = threading.Thread(
                target=self._infer,
                args=(self._requests, self._running, self._session, self._input_name),
                name="depth-inference",
                daemon=True,
            )
            worker.start()
            weakref.finalize(self, self._requests.put, None)

    @property
    def calibration_version(self) -> str | None:
        if self.calibration is None:
            return None
        return str(self.calibration.get("version"))

    @staticmethod
    def _empty(reason: str) -> dict[str, Any]:
        return {"depth_score": None, "raw_score": None, "reason": reason}

    @staticmethod
    def _infer(requests, running, session, input_name):
        while (request := requests.get()) is not None:
            tensor, result = request
            try:
                outputs = session.run(None, {input_name: tensor})
            except Exception as exc:
                result.set_exception(exc)
            else:
                result.set_result(outputs)
            finally:
                running.release()
                del tensor, result, request

    def predict(self, image_rgb: np.ndarray, bbox: Any) -> dict[str, Any]:
        if bbox is None:
            return self._empty("no_bbox")
        try:
            coords = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return self._empty("invalid_bbox")
        if (
            len(coords) != 4
            or not all(np.isfinite(v) for v in coords)
            or coords[2] <= coords[0]
            or coords[3] <= coords[1]
        ):
            return self._empty("invalid_bbox")
        if self.calibration is None:
            return self._empty(self._calibration_error or "calibration_missing")
        try:
            tensor, transform = preprocess_depth(image_rgb, target_hw=self.target_hw)
            # Never enqueue more work behind a stalled model or reuse a late frame.
            result = Future()
            if not self._running.acquire(blocking=False):
                self.last_error = "depth_timeout"
                return self._empty(self.last_error)
            self._requests.put((tensor, result))
            outputs = result.result(timeout=self.timeout_sec)
            self.last_error = None
            depth = np.asarray(outputs[0], dtype=np.float32)
            while depth.ndim > 2:
                depth = depth[0]
            depth_map = restore_depth_map(depth, transform)
            quantile = DEPTH_QUANTILES[self.calibration["aggregation"]]
            raw = roi_score(depth_map, tuple(coords), quantile=quantile)
            if raw is None:
                return self._empty("insufficient_depth_pixels")
            directed = (
                -raw if self.calibration.get("direction") == "decreasing" else raw
            )
            score = depth_score(directed, self.calibration["anchors"])
            return {
                "depth_score": float(score),
                "raw_score": float(raw),
                "reason": None,
            }
        except TimeoutError:
            self.last_error = "depth_timeout"
        except Exception as exc:
            self.last_error = f"depth_error: {exc}"
        return self._empty(self.last_error)
