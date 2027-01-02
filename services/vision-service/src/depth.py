from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_DEFAULT_MEAN = (0.485, 0.456, 0.406)
_DEFAULT_STD = (0.229, 0.224, 0.225)
DEPTH_PREPROCESS_VERSION = "rgb-imagenet-letterbox-roi15-v1"
DEPTH_QUANTILES = {"p50": 0.5, "p75": 0.75}
_REQUIRED_CALIBRATION_KEYS = (
    "schema_version",
    "version",
    "device_id",
    "aggregation",
    "anchors",
    "iqr",
    "sample_counts",
    "created_at",
)


def preprocess_depth(
    image_rgb: np.ndarray,
    target_hw: tuple[int, int] = (252, 448),
    mean: tuple[float, float, float] = _DEFAULT_MEAN,
    std: tuple[float, float, float] = _DEFAULT_STD,
) -> tuple[np.ndarray, dict[str, Any]]:
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target_hw must be positive")
    if target_h % 14 != 0 or target_w % 14 != 0:
        raise ValueError("target height and width must be multiples of 14")

    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (H, W, 3)")
    orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("image_rgb must be non-empty")

    scale = min(target_h / orig_h, target_w / orig_w)
    resized_h = max(1, min(target_h, int(round(orig_h * scale))))
    resized_w = max(1, min(target_w, int(round(orig_w * scale))))
    resized = cv2.resize(
        image.astype(np.float32),
        (resized_w, resized_h),
        interpolation=cv2.INTER_LINEAR,
    )
    if resized.ndim == 2:
        resized = resized[:, :, None]

    resized = resized.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    if np.any(std_arr == 0):
        raise ValueError("std must be non-zero")
    normalized = (resized - mean_arr) / std_arr

    pad_top = (target_h - resized_h) // 2
    pad_left = (target_w - resized_w) // 2
    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    canvas[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w] = normalized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)

    transform = {
        "original_hw": (orig_h, orig_w),
        "target_hw": (target_h, target_w),
        "scale": float(scale),
        "resized_hw": (resized_h, resized_w),
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
    }
    return tensor, transform


def restore_depth_map(
    depth: np.ndarray,
    transform: dict[str, Any],
) -> np.ndarray:
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError("depth must be (H, W) or (1, H, W)")

    orig_h, orig_w = (int(v) for v in transform["original_hw"])
    resized_h, resized_w = (int(v) for v in transform["resized_hw"])
    pad_left = int(transform["pad_left"])
    pad_top = int(transform["pad_top"])

    crop = arr[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]
    if crop.size == 0:
        raise ValueError("invalid transform for depth map")
    restored = cv2.resize(
        np.ascontiguousarray(crop, dtype=np.float32),
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR,
    )
    return restored.astype(np.float32, copy=False)


def roi_score(
    depth_map: np.ndarray,
    bbox: tuple[float, float, float, float],
    inset: float = 0.15,
    quantile: float = 0.5,
) -> float | None:
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return None
    if not np.isfinite(quantile) or not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    if not 0.0 <= inset < 0.5:
        raise ValueError("inset must be in [0, 0.5)")

    height, width = arr.shape
    coords = np.asarray(bbox, dtype=np.float64)
    if coords.shape != (4,) or not np.all(np.isfinite(coords)):
        return None
    x1, y1, x2, y2 = coords
    x1 = min(max(x1, 0.0), float(width))
    x2 = min(max(x2, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None

    dx = (x2 - x1) * inset
    dy = (y2 - y1) * inset
    left = max(0, int(np.floor(x1 + dx)))
    right = min(width, int(np.ceil(x2 - dx)))
    top = max(0, int(np.floor(y1 + dy)))
    bottom = min(height, int(np.ceil(y2 - dy)))
    if right <= left or bottom <= top:
        return None

    roi = arr[top:bottom, left:right]
    finite = roi[np.isfinite(roi)]
    if finite.size < 0.5 * roi.size:
        return None
    return float(np.quantile(finite, quantile))


def compute_anchors(
    samples: dict[str, list[float]], min_samples: int = 30
) -> dict[str, Any]:
    anchors: dict[str, float] = {}
    iqr: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    for name in ("far", "mid", "near"):
        values = np.asarray(samples.get(name, []), dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size < min_samples:
            raise ValueError(f"need at least {min_samples} finite samples for {name}")
        counts[name] = int(values.size)
        anchors[name] = float(np.median(values))
        q1, q3 = np.percentile(values, [25.0, 75.0])
        iqr[name] = [float(q1), float(q3)]

    far, mid, near = anchors["far"], anchors["mid"], anchors["near"]
    if not far < mid < near:
        raise ValueError("anchor order must satisfy far < mid < near")
    if iqr["far"][1] >= iqr["mid"][0] or iqr["mid"][1] >= iqr["near"][0]:
        raise ValueError("adjacent anchor IQR ranges overlap")

    return {"anchors": anchors, "iqr": iqr, "sample_counts": counts}


def depth_score(raw: float, anchors: dict[str, float]) -> float:
    if not isinstance(anchors, dict) or not all(
        name in anchors for name in ("far", "mid", "near")
    ):
        raise ValueError("invalid anchors")
    try:
        far = float(anchors["far"])
        mid = float(anchors["mid"])
        near = float(anchors["near"])
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid anchors or raw score") from exc
    if not all(np.isfinite(v) for v in (far, mid, near, value)):
        raise ValueError("invalid anchors or raw score")
    if not far < mid < near:
        raise ValueError("anchor order must satisfy far < mid < near")

    if value <= mid:
        score = 0.5 * (value - far) / (mid - far)
    else:
        score = 0.5 + 0.5 * (value - mid) / (near - mid)
    return float(min(1.0, max(0.0, score)))


def make_calibration(
    anchors_result: dict[str, Any],
    *,
    version: str,
    device_id: str = "cam01",
    aggregation: str = "p50",
    created_at: datetime | str | None = None,
) -> dict[str, Any]:
    if created_at is None:
        stamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    elif isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        stamp = created_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
    else:
        stamp = str(created_at)

    return {
        "schema_version": "1.0",
        "version": version,
        "device_id": device_id,
        "aggregation": aggregation,
        "anchors": dict(anchors_result["anchors"]),
        "iqr": {k: list(v) for k, v in anchors_result["iqr"].items()},
        "sample_counts": dict(anchors_result["sample_counts"]),
        "created_at": stamp,
    }


def model_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _finite_number(value: Any) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be a dict")
    missing = [key for key in _REQUIRED_CALIBRATION_KEYS if key not in calibration]
    if missing:
        raise ValueError(f"missing calibration fields: {', '.join(missing)}")
    if calibration["schema_version"] != "1.0":
        raise ValueError("unsupported calibration schema_version")
    for key in ("version", "device_id", "created_at"):
        if not isinstance(calibration[key], str) or not calibration[key].strip():
            raise ValueError(f"invalid {key}")
    datetime.fromisoformat(calibration["created_at"])
    if calibration["aggregation"] not in ("p50", "p75"):
        raise ValueError("unsupported depth aggregation")
    if calibration.get("direction", "increasing") not in ("increasing", "decreasing"):
        raise ValueError("invalid depth direction")
    if "model_sha256" in calibration and (
        not isinstance(calibration["model_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", calibration["model_sha256"])
    ):
        raise ValueError("invalid depth model hash")
    if (
        calibration.get("preprocess_version", DEPTH_PREPROCESS_VERSION)
        != DEPTH_PREPROCESS_VERSION
    ):
        raise ValueError("incompatible depth preprocessing")
    if "target_hw" in calibration:
        dims = calibration["target_hw"]
        if (
            not isinstance(dims, list)
            or len(dims) != 2
            or any(type(v) is not int or v <= 0 or v % 14 for v in dims)
        ):
            raise ValueError("invalid target_hw")
    for key in ("anchors", "sample_counts", "iqr"):
        if not isinstance(calibration[key], dict):
            raise ValueError(f"invalid {key}")
    previous_high = None
    for name in ("far", "mid", "near"):
        count = calibration["sample_counts"].get(name)
        if type(count) is not int or count < 30:
            raise ValueError(f"need at least 30 finite samples for {name}")
        anchor = calibration["anchors"].get(name)
        bounds = calibration["iqr"].get(name)
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(_finite_number(v) for v in (anchor, *bounds))
            or not bounds[0] <= anchor <= bounds[1]
        ):
            raise ValueError(f"invalid anchor or IQR for {name}")
        if previous_high is not None and bounds[0] <= previous_high:
            raise ValueError("adjacent anchor IQR ranges overlap or are out of order")
        previous_high = bounds[1]
    return calibration


def load_calibration(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_calibration(data)


def save_calibration(path: str | Path, calibration: dict[str, Any]) -> None:
    validate_calibration(calibration)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
