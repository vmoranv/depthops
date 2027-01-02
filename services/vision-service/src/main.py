from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .capture import RtspSource
from .config_client import ConfigCache
from .depth import load_calibration
from .pipeline import VisionPipeline, VisionRuntime
from .publisher import MqttPublisher
from .state_machine import AlarmStateMachine, VisionConfig

_REQUIRED_DEPS = ("cv2", "numpy", "onnxruntime", "mediapipe")
_REQUIRED_MODEL_KEYS = (
    "pose_landmarker_model",
    "pose_head_model",
)


def load_settings() -> dict[str, Any]:
    return {
        "device_id": os.getenv("DEVICE_ID", "cam01"),
        "input_mode": os.getenv("INPUT_MODE", "file"),
        "target_fps": float(os.getenv("TARGET_FPS", "5")),
        "rtsp_url": os.getenv("RTSP_URL", "rtsp://media-server:8554/live"),
        "config_url": os.getenv("CONFIG_URL", "http://control-api:8000/api/config"),
        "snapshot_root": os.getenv("SNAPSHOT_ROOT", "/data/snapshots"),
        "mqtt_host": os.getenv("MQTT_HOST", "mqtt-broker"),
        "mqtt_port": int(os.getenv("MQTT_PORT", "1883")),
        "mqtt_topic_prefix": os.getenv("MQTT_EVENT_TOPIC_PREFIX", "guard"),
        "pose_landmarker_model": os.getenv(
            "POSE_LANDMARKER_MODEL", "/models/pose_landmarker_lite.task"
        ),
        "pose_head_model": os.getenv(
            "POSE_HEAD_MODEL", "/models/pose_temporal_head.onnx"
        ),
        "pose_head_mode": os.getenv("POSE_HEAD_MODE", "pose"),
        "depth_model": os.getenv(
            "DEPTH_MODEL", "/models/depth_anything_v2_vits_dynamic.onnx"
        ),
        "calibration_path": os.getenv("CALIBRATION_PATH", "/models/calibration.json"),
        "pose_threshold": float(os.getenv("POSE_THRESHOLD", "0.70")),
        "region_polygon": os.getenv("REGION_POLYGON", ""),
        "model_version": os.getenv("MODEL_VERSION", "pose-head-0.1.0"),
    }


def check_readiness(settings: dict[str, Any]) -> tuple[bool, str | None]:
    missing_models = [
        f"{key}={settings.get(key)}"
        for key in _REQUIRED_MODEL_KEYS
        if not settings.get(key) or not Path(str(settings[key])).is_file()
    ]
    missing_deps = [
        name for name in _REQUIRED_DEPS if importlib.util.find_spec(name) is None
    ]
    parts: list[str] = []
    if missing_models:
        parts.append("models_missing: " + ", ".join(missing_models))
    if missing_deps:
        parts.append("dependencies_missing: " + ", ".join(missing_deps))
    if parts:
        return False, "; ".join(parts)
    return True, None


SETTINGS = load_settings()
DEVICE_ID = SETTINGS["device_id"]
INPUT_MODE = SETTINGS["input_mode"]
TARGET_FPS = SETTINGS["target_fps"]
STARTED_AT = time.monotonic()

_state_lock = threading.Lock()
_pipeline: VisionPipeline | None = None
_runtime: VisionRuntime | None = None
_source: RtspSource | None = None
_publisher: MqttPublisher | None = None
_ready = False
_mode = "bootstrap-stub"
_model_loaded = False
_degraded_reason: str | None = None


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _set_stub(reason: str | None) -> None:
    global _ready, _mode, _model_loaded, _degraded_reason
    _ready = False
    _mode = "bootstrap-stub"
    _model_loaded = False
    _degraded_reason = reason


def _parse_polygon(raw: str) -> Any:
    if not raw or not raw.strip():
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, list) else None


def _load_depth(settings: dict[str, Any]):
    from .inference import DepthEstimator

    try:
        calibration = load_calibration(settings["calibration_path"])
    except FileNotFoundError:
        return None, "calibration_missing"
    except (OSError, ValueError, RecursionError) as exc:
        return None, f"calibration_invalid: {exc}"
    if calibration["device_id"] != settings["device_id"]:
        return None, "calibration_device_mismatch"
    try:
        target_hw = tuple(calibration.get("target_hw", (252, 448)))
        estimator = DepthEstimator(
            settings["depth_model"], calibration, target_hw=target_hw
        )
    except Exception as exc:
        return None, f"depth_model_unavailable: {exc}"
    return estimator, None


def _start_pipeline(settings: dict[str, Any]) -> bool:
    global _pipeline, _runtime, _source, _publisher
    global _ready, _mode, _model_loaded, _degraded_reason

    from .inference import PoseClassifier, PoseLandmarker

    landmarker = None
    publisher = None
    source = None
    try:
        landmarker = PoseLandmarker(settings["pose_landmarker_model"])
        classifier = PoseClassifier(
            settings["pose_head_model"],
            model_version=settings["model_version"],
            head_mode=settings["pose_head_mode"],
        )
        depth_estimator, depth_error = _load_depth(settings)
        calibration_version = (
            depth_estimator.calibration_version if depth_estimator else None
        )
        config_cache = ConfigCache(poll_interval=2.0, stale_after=6.0)
        state_machine = AlarmStateMachine(
            VisionConfig(is_armed=True, enter_thresh=0.78, exit_thresh=0.68),
            pose_threshold=settings["pose_threshold"],
            calibration_version=calibration_version,
        )
        publisher = MqttPublisher(
            settings["mqtt_host"],
            settings["mqtt_port"],
            settings["mqtt_topic_prefix"],
            settings["device_id"],
        )
        publisher.start()
        pipeline = VisionPipeline(
            device_id=settings["device_id"],
            target_fps=settings["target_fps"],
            pose_threshold=settings["pose_threshold"],
            snapshot_root=settings["snapshot_root"],
            region_polygon=_parse_polygon(settings["region_polygon"]),
            pose_landmarker=landmarker,
            classifier=classifier,
            depth_estimator=depth_estimator,
            state_machine=state_machine,
            config_cache=config_cache,
            config_url=settings["config_url"],
            publisher=publisher,
            model_version=settings["model_version"],
            calibration_version=calibration_version,
        )
        source = RtspSource(
            settings["rtsp_url"],
            input_mode=settings["input_mode"],
            target_fps=settings["target_fps"],
        )
        runtime = VisionRuntime(pipeline, source.frames())
        runtime.start()
        with _state_lock:
            _pipeline = pipeline
            _runtime = runtime
            _source = source
            _publisher = publisher
            _ready = True
            _mode = "inference"
            _model_loaded = True
            _degraded_reason = depth_error
        return True
    except Exception as exc:
        if publisher is not None:
            publisher.stop()
        if source is not None:
            source.close()
        if landmarker is not None:
            landmarker.close()
        _set_stub(f"init_failed: {exc}")
        return False


def _stop_pipeline() -> None:
    global _pipeline, _runtime, _source, _publisher
    with _state_lock:
        runtime = _runtime
        source = _source
        publisher = _publisher
        pipeline = _pipeline
        _runtime = None
        _source = None
        _publisher = None
        _pipeline = None
    if source is not None:
        # Release VideoCapture before joining the runtime.  A blocked RTSP
        # read cannot observe the stop event until the capture is closed.
        source.stop()
    if runtime is not None:
        runtime.stop()
    if publisher is not None:
        publisher.stop()
    if pipeline is not None and pipeline.pose_landmarker is not None:
        close = getattr(pipeline.pose_landmarker, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


def _stats() -> dict[str, Any]:
    with _state_lock:
        pipeline = _pipeline
        ready = _ready
        mode = _mode
        model_loaded = _model_loaded
        degraded = _degraded_reason
    uptime = round(time.monotonic() - STARTED_AT, 2)
    if pipeline is not None:
        return {
            "ready": ready,
            "mode": mode,
            "model_loaded": model_loaded,
            "provider": pipeline.provider,
            "pose_provider": pipeline.classifier.provider,
            "depth_provider": getattr(pipeline.depth_estimator, "provider", None),
            "degraded_reason": ", ".join(
                filter(None, (pipeline.degraded_reason, degraded))
            )
            or None,
            "pending_events": pipeline.pending_events,
            "dropped_events": pipeline.dropped_events,
            "publish_failures": pipeline.publish_failures,
            "last_publish_error": pipeline.last_publish_error,
            "actual_fps": round(pipeline.actual_fps, 2),
            "processed_frames": pipeline.processed_frames,
            "last_latency_ms": (
                None
                if pipeline.last_latency_ms is None
                else round(pipeline.last_latency_ms, 2)
            ),
            "p50_latency_ms": pipeline.p50_latency_ms,
            "p95_latency_ms": pipeline.p95_latency_ms,
            "config_version": pipeline.config_version,
            "calibration_version": pipeline.calibration_version,
            "uptime_sec": uptime,
        }
    return {
        "ready": ready,
        "mode": mode,
        "model_loaded": model_loaded,
        "provider": None,
        "pose_provider": None,
        "depth_provider": None,
        "pending_events": 0,
        "dropped_events": 0,
        "publish_failures": 0,
        "last_publish_error": None,
        "degraded_reason": degraded,
        "actual_fps": 0.0,
        "processed_frames": 0,
        "last_latency_ms": None,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "config_version": None,
        "calibration_version": None,
        "uptime_sec": uptime,
    }


def _init_readiness() -> None:
    settings = load_settings()
    ok, reason = check_readiness(settings)
    if not ok:
        _set_stub(reason)


_init_readiness()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    ok, reason = check_readiness(settings)
    if ok:
        _start_pipeline(settings)
    else:
        _set_stub(reason)
    try:
        yield
    finally:
        _stop_pipeline()


app = FastAPI(title="Guard Vision Service", version="0.1.0", lifespan=lifespan)


@app.get("/health")
@app.get("/healthz")
async def health() -> dict[str, Any]:
    stats = _stats()
    return {
        "status": "ok",
        "device_id": DEVICE_ID,
        "input_mode": INPUT_MODE,
        "target_fps": TARGET_FPS,
        **stats,
        "timestamp": utc_now(),
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    stats = _stats()
    return {
        "device_id": DEVICE_ID,
        "target_fps": TARGET_FPS,
        **stats,
        "timestamp": utc_now(),
    }


@app.get("/api/state")
async def state() -> dict[str, Any]:
    with _state_lock:
        pipeline = _pipeline
    last = pipeline.last_event if pipeline is not None else None
    if last is not None:
        return {
            "device_id": DEVICE_ID,
            "pose_label": last.get("pose_label", "unknown"),
            "pose_conf": last.get("pose_conf", 0),
            "depth_score": last.get("depth_score"),
            "is_near": last.get("is_near", False),
            "alarm_level": last.get("alarm_level", "NONE"),
            "transition_reason": last.get("transition_reason"),
            "event_id": last.get("event_id"),
            "armed": last.get("armed"),
            "config_version": last.get("config_version"),
            "calibration_version": last.get("calibration_version"),
            "timestamp": last.get("timestamp", utc_now()),
        }
    return {
        "device_id": DEVICE_ID,
        "pose_label": "unknown",
        "pose_conf": 0,
        "depth_score": None,
        "is_near": False,
        "alarm_level": "NONE",
        "timestamp": utc_now(),
    }
