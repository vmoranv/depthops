from __future__ import annotations

import logging
import math
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import is_invalid_frame
from .config_client import ConfigCache, poll_config, poll_with_fetcher
from .features import WINDOW_SIZE, frame_features
from .snapshot import snapshot_key, write_snapshot
from .state_machine import AlarmStateMachine, VisionConfig

_VALID_LABELS = frozenset({"normal", "bend", "fall", "intrusion"})
_ALARM_LEVELS = frozenset({"WARN", "HIGH"})
_PENDING_LIMIT = 100
logger = logging.getLogger(__name__)


def _iso_utc(value: Any = None) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        stamp = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return stamp.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _as_utc_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return datetime.now(UTC)


def point_in_polygon(x: float, y: float, polygon: Any) -> bool:
    try:
        points = [(float(p[0]), float(p[1])) for p in polygon]
    except (TypeError, ValueError, IndexError):
        return False
    if len(points) < 3:
        return False
    px = float(x)
    py = float(y)
    inside = False
    eps = 1e-9
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
        if (
            abs(cross) <= eps
            and min(x1, x2) - eps <= px <= max(x1, x2) + eps
            and min(y1, y2) - eps <= py <= max(y1, y2) + eps
        ):
            return True
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside
    return inside


def _normalize_polygon(polygon: Any) -> list[tuple[float, float]] | None:
    if polygon is None:
        return None
    try:
        points = [(float(p[0]), float(p[1])) for p in polygon]
    except (TypeError, ValueError, IndexError):
        return None
    if len(points) < 3:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        return None
    return points


class VisionPipeline:
    def __init__(
        self,
        *,
        device_id: str = "cam01",
        target_fps: float = 5.0,
        pose_threshold: float = 0.70,
        snapshot_root: str | Path | None = None,
        region_polygon: Any = None,
        pose_landmarker: Any = None,
        classifier: Any = None,
        depth_estimator: Any = None,
        state_machine: AlarmStateMachine | None = None,
        config_cache: ConfigCache | None = None,
        config_url: str | None = None,
        config_fetcher: Callable[[], dict[str, Any]] | None = None,
        config_timeout: float = 1.0,
        publisher: Any = None,
        model_version: str | None = None,
        calibration_version: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        perf_counter: Callable[[], float] = time.perf_counter,
        utcnow: Callable[[], datetime] | None = None,
        dwell_sec: float = 2.0,
        heartbeat_interval: float = 5.0,
        window_size: int = WINDOW_SIZE,
    ) -> None:
        self.device_id = device_id
        self.run_id = os.getenv("RUN_ID") or str(uuid.uuid4())
        self.target_fps = float(target_fps)
        self.pose_threshold = float(pose_threshold)
        self.snapshot_root = Path(snapshot_root) if snapshot_root is not None else None
        self.region_polygon = _normalize_polygon(region_polygon)
        self.pose_landmarker = pose_landmarker
        self.classifier = classifier
        self.depth_estimator = depth_estimator
        self.config_cache = config_cache
        self.config_url = config_url
        self.config_fetcher = config_fetcher
        self.config_timeout = float(config_timeout)
        self.publisher = publisher
        self._clock = clock
        self._perf_counter = perf_counter
        self._utcnow = utcnow or (lambda: datetime.now(UTC))
        self._dwell_sec = float(dwell_sec)
        self._heartbeat_interval = float(heartbeat_interval)
        self._window_size = int(window_size)

        if calibration_version is None and depth_estimator is not None:
            calibration_version = getattr(depth_estimator, "calibration_version", None)
        if state_machine is None:
            state_machine = AlarmStateMachine(
                VisionConfig(is_armed=True, enter_thresh=0.78, exit_thresh=0.68),
                pose_threshold=self.pose_threshold,
                calibration_version=calibration_version,
            )
        elif (
            calibration_version is not None
            and state_machine.calibration_version is None
        ):
            state_machine.calibration_version = calibration_version
        self.state_machine = state_machine
        self._calibration_version = (
            calibration_version
            if calibration_version is not None
            else state_machine.calibration_version
        )
        self.model_version = (
            model_version or getattr(classifier, "model_version", None) or "pose-head"
        )

        self._features: deque[np.ndarray] = deque(maxlen=self._window_size)
        self._foot_dwell_start: float | None = None
        self._last_media_time: float | None = None
        self._last_bbox: tuple[float, float, float, float] | None = None
        self._last_poll: float | None = None
        self._applied_config: VisionConfig | None = None
        self._start_monotonic = float(clock())
        self._heartbeat_lock = threading.Lock()
        self._last_heartbeat: float | None = None
        self._metrics_lock = threading.Lock()
        self._latencies_ms: deque[float] = deque(maxlen=100)
        self._frame_times: deque[float] = deque(maxlen=30)
        self._input_ok = False
        self._input_reason = "no_input"
        self.processed_frames = 0
        self.last_event: dict[str, Any] | None = None
        self.last_quality_reason: str | None = None
        self.last_raw_score: float | None = None
        self.last_publish_error: str | None = None
        self._pending: deque[dict[str, Any]] = deque()
        self._retry_after_refresh = False
        self.dropped_events = 0
        self.publish_failures = 0
        self.last_runtime_error: str | None = None

    @property
    def pending_events(self) -> int:
        return len(self._pending)

    @property
    def feature_window(self) -> deque[np.ndarray]:
        return self._features

    @property
    def provider(self) -> str | None:
        for component in (self.depth_estimator, self.classifier):
            provider = getattr(component, "provider", None)
            if provider:
                return str(provider)
        return None

    @property
    def calibration_version(self) -> str | None:
        if self._calibration_version is not None:
            return self._calibration_version
        return self.state_machine.calibration_version

    @property
    def config_version(self) -> int | None:
        if self.config_cache is not None:
            return self.config_cache.adopted_version
        return self.state_machine.config.config_version

    @property
    def actual_fps(self) -> float:
        with self._metrics_lock:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            count = len(self._frame_times)
        if span <= 0:
            return 0.0
        return float((count - 1) / span)

    @property
    def last_latency_ms(self) -> float | None:
        with self._metrics_lock:
            return self._latencies_ms[-1] if self._latencies_ms else None

    @property
    def p50_latency_ms(self) -> float | None:
        with self._metrics_lock:
            if not self._latencies_ms:
                return None
            values = list(self._latencies_ms)
        return round(float(np.percentile(values, 50)), 2)

    @property
    def p95_latency_ms(self) -> float | None:
        with self._metrics_lock:
            if not self._latencies_ms:
                return None
            values = list(self._latencies_ms)
        return round(float(np.percentile(values, 95)), 2)

    def _degraded_reasons(self, now: float, config_fresh: bool) -> list[str]:
        reasons: list[str] = []
        if self.pose_landmarker is None or self.classifier is None:
            reasons.append("models_missing")
        if self.depth_estimator is None:
            reasons.append("depth_unavailable")
        elif error := getattr(self.depth_estimator, "last_error", None):
            reasons.append(str(error))
        if self._pending:
            reasons.append("mqtt_pending")
        if not self._input_ok:
            reasons.append(self._input_reason or "no_input")
        elif self._frame_times and now - self._frame_times[-1] >= 2.0:
            reasons.append("input_timeout")
        if not config_fresh:
            reasons.append("config_stale")
        return reasons

    def _config_fresh(self, now: float) -> bool:
        if self.config_cache is None:
            return True
        return self.config_cache.is_fresh(now)

    @property
    def degraded_reason(self) -> str | None:
        now = float(self._clock())
        reasons = self._degraded_reasons(now, self._config_fresh(now))
        return ", ".join(reasons) if reasons else None

    @property
    def status(self) -> str:
        return "DEGRADED" if self.degraded_reason else "ONLINE"

    def _clear_tracking(self, *, clear_media_time: bool = False) -> None:
        self._features.clear()
        self._foot_dwell_start = None
        self._last_bbox = None
        self.state_machine.reset_tracking()
        if clear_media_time:
            self._last_media_time = None

    def reset(self, reason: str = "stream_reset") -> None:
        self._clear_tracking(clear_media_time=True)
        self.last_quality_reason = reason

    def _apply_cache_config(self, config: VisionConfig) -> None:
        version_changed = self.state_machine.apply_config(config)
        self._applied_config = config
        if version_changed:
            self._features.clear()
            self._foot_dwell_start = None
            self._last_bbox = None

    def _prepare_config(self, now: float) -> bool:
        cache = self.config_cache
        if cache is None:
            return True
        # A long input gap can hide expiry until a same-version poll succeeds.
        if cache.last_ok is not None and not cache.is_fresh(now):
            self._clear_tracking()
            self.state_machine.reset()
        should_poll = (
            self._last_poll is None or (now - self._last_poll) >= cache.poll_interval
        )
        if should_poll and (
            self.config_fetcher is not None or self.config_url is not None
        ):
            self._last_poll = now
            if self.config_fetcher is not None:
                config, _ = poll_with_fetcher(cache, self.config_fetcher, now)
            else:
                config, _ = poll_config(
                    cache, self.config_url, now, timeout=self.config_timeout
                )
            if config is not None:
                self._apply_cache_config(config)
                self._retry_after_refresh = False
        config = cache.config
        if config is not None and config != self._applied_config:
            self._apply_cache_config(config)
        return cache.is_fresh(now)

    @staticmethod
    def _is_target_jump(
        previous: tuple[float, float, float, float],
        current: tuple[float, float, float, float],
    ) -> bool:
        px1, py1, px2, py2 = previous
        cx1, cy1, cx2, cy2 = current
        pw, ph = px2 - px1, py2 - py1
        cw, ch = cx2 - cx1, cy2 - cy1
        if pw <= 0 or ph <= 0 or cw <= 0 or ch <= 0:
            return True
        distance = math.hypot(
            (cx1 + cx2) / 2 - (px1 + px2) / 2,
            (cy1 + cy2) / 2 - (py1 + py2) / 2,
        )
        size = max(pw, ph)
        ratio = max(cw / pw, ch / ph, pw / cw, ph / ch)
        return distance > 0.5 * size or ratio > 2.0

    def _write_snapshot(
        self, frame: np.ndarray, event_id: str
    ) -> tuple[str | None, str | None]:
        if self.snapshot_root is None:
            return None, "snapshot_root_missing"
        try:
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                return None, "snapshot_encode_failed"
            stamp = _as_utc_datetime(self._utcnow())
            key = snapshot_key(self.device_id, stamp, event_id)
            write_snapshot(self.snapshot_root, key, encoded.tobytes())
            return key, None
        except Exception as exc:
            return None, f"snapshot_failed: {exc}"

    def _enrich_event(
        self,
        event: dict[str, Any],
        *,
        frame_info: dict[str, Any],
        quality_reason: str | None,
    ) -> dict[str, Any]:
        enriched = dict(event)
        enriched["run_id"] = self.run_id
        enriched["frame_id"] = frame_info.get("frame_id")
        enriched["media_time"] = frame_info.get("media_time")
        enriched["config_version"] = self.config_version
        enriched["inference_at"] = _iso_utc(self._utcnow())
        capture_utc = frame_info.get("capture_utc")
        enriched["device_id"] = self.device_id
        enriched["timestamp"] = (
            _iso_utc(capture_utc)
            if capture_utc is not None
            else _iso_utc(self._utcnow())
        )
        enriched["model_version"] = self.model_version
        if enriched.get("calibration_version") is None:
            enriched["calibration_version"] = self.calibration_version
        enriched["quality_reason"] = quality_reason
        enriched.setdefault("snapshot_path", None)
        enriched.setdefault("failure_reason", None)
        frame = frame_info.get("frame")
        if enriched["alarm_level"] in _ALARM_LEVELS and frame is not None:
            key, failure = self._write_snapshot(frame, str(enriched["event_id"]))
            enriched["snapshot_path"] = key
            enriched["failure_reason"] = failure
        return enriched

    def _drop_event(self, event: dict[str, Any], reason: str) -> None:
        self.dropped_events += 1
        logger.warning(
            "vision_event_dropped reason=%s run_id=%s device_id=%s frame_id=%s event_id=%s",
            reason,
            self.run_id,
            self.device_id,
            event["frame_id"],
            event["event_id"],
        )

    def _try_publish(self, event: dict[str, Any]) -> bool:
        event["publish_at"] = _iso_utc(self._utcnow())
        try:
            if self.publisher.publish_event(event):
                return True
            self.last_publish_error = (
                getattr(self.publisher, "last_error", None) or "mqtt_publish_failed"
            )
        except Exception as exc:
            self.last_publish_error = str(exc)
        self.publish_failures += 1
        self._retry_after_refresh = self.config_cache is not None and (
            self.config_fetcher is not None or self.config_url is not None
        )
        logger.warning(
            "vision_publish_failed run_id=%s device_id=%s frame_id=%s event_id=%s reason=%s",
            self.run_id,
            self.device_id,
            event["frame_id"],
            event["event_id"],
            self.last_publish_error,
        )
        return False

    def _publish(self, event: dict[str, Any]) -> None:
        if self.publisher is None:
            return
        # Replay in order only after adopting a current configuration. Never
        # rewrite the original UUID or version when retrying an alarm.
        config = self.state_machine.config
        if not self._retry_after_refresh and self._config_fresh(self._clock()):
            while self._pending:
                pending = self._pending[0]
                if pending["config_version"] != config.config_version:
                    self._drop_event(pending, "config_version_changed")
                elif not config.is_armed and pending["alarm_level"] in _ALARM_LEVELS:
                    self._drop_event(pending, "disarmed")
                elif not self._try_publish(pending):
                    break
                self._pending.popleft()
        if not self._pending and self._try_publish(event):
            return
        self._pending.append(dict(event))
        if len(self._pending) > _PENDING_LIMIT:
            index = next(
                (
                    i
                    for i, item in enumerate(self._pending)
                    if item["alarm_level"] == "NONE"
                ),
                0,
            )
            self._drop_event(self._pending[index], "queue_full")
            del self._pending[index]

    def heartbeat_payload(
        self, now: float | None = None, config_fresh: bool | None = None
    ) -> dict[str, Any]:
        now_val = float(now) if now is not None else float(self._clock())
        if config_fresh is None:
            config_fresh = self._config_fresh(now_val)
        reasons = self._degraded_reasons(now_val, config_fresh)
        latency = self.last_latency_ms
        return {
            "schema_version": "1.0",
            "device_id": self.device_id,
            "timestamp": _iso_utc(self._utcnow()),
            "status": "DEGRADED" if reasons else "ONLINE",
            "fps": round(max(0.0, self.actual_fps), 2),
            "latency_ms": round(max(0.0, latency if latency is not None else 0.0), 2),
            "uptime_sec": round(max(0.0, now_val - self._start_monotonic), 2),
            "provider": self.provider,
            "model_version": self.model_version,
            "config_version": self.config_version,
        }

    def _maybe_heartbeat(self, now: float, config_fresh: bool) -> None:
        if self.publisher is None:
            return
        with self._heartbeat_lock:
            if (
                self._last_heartbeat is not None
                and (now - self._last_heartbeat) < self._heartbeat_interval
            ):
                return
            self._last_heartbeat = now
        payload = self.heartbeat_payload(now, config_fresh=config_fresh)
        try:
            if not self.publisher.publish_heartbeat(payload):
                self.last_publish_error = (
                    getattr(self.publisher, "last_error", None)
                    or "heartbeat_publish_failed"
                )
        except Exception as exc:
            self.last_publish_error = str(exc)

    def _observe_unknown(
        self,
        *,
        ts: float,
        now: float,
        config_fresh: bool,
        frame_info: dict[str, Any],
        quality_reason: str,
    ) -> dict[str, Any]:
        self.last_raw_score = None
        event = self.state_machine.process(
            timestamp=ts,
            pose_label="unknown",
            pose_conf=0.0,
            depth_score=None,
            config_fresh=config_fresh,
        )
        event = self._enrich_event(
            event,
            frame_info=frame_info,
            quality_reason=quality_reason,
        )
        self.last_quality_reason = quality_reason
        self.last_event = event
        self._publish(event)
        self._maybe_heartbeat(now, config_fresh)
        return event

    def step(
        self, frame_info: dict[str, Any], now: float | None = None
    ) -> dict[str, Any]:
        now_val = float(now) if now is not None else float(self._clock())
        started = self._perf_counter()
        config_fresh = self._prepare_config(now_val)

        frame = frame_info.get("frame")
        media_time = frame_info.get("media_time")
        ts = float(
            frame_info.get("capture_monotonic", frame_info.get("monotonic", now_val))
        )
        reset_reason = frame_info.get("reason") if frame_info.get("reset") else None
        if (
            media_time is not None
            and self._last_media_time is not None
            and float(media_time) < self._last_media_time
        ):
            reset_reason = "time_rollback"
        if reset_reason or frame is None:
            self.reset(str(reset_reason or "no_frame"))

        if frame is None:
            self._input_ok = False
            self._input_reason = str(reset_reason or "no_frame")
            return self._observe_unknown(
                ts=ts,
                now=now_val,
                config_fresh=config_fresh,
                frame_info=frame_info,
                quality_reason=str(reset_reason or "no_frame"),
            )

        if media_time is not None:
            self._last_media_time = float(media_time)

        if is_invalid_frame(frame):
            self._input_ok = False
            self._input_reason = "invalid_frame"
            self._clear_tracking()
            event = self._observe_unknown(
                ts=ts,
                now=now_val,
                config_fresh=config_fresh,
                frame_info=frame_info,
                quality_reason="invalid_frame",
            )
            self._record_metrics(now_val, started)
            return event

        self._input_ok = True
        self._input_reason = None
        if not config_fresh or not self.state_machine.config.is_armed:
            self._clear_tracking()
            event = self._observe_unknown(
                ts=ts,
                now=now_val,
                config_fresh=config_fresh,
                frame_info=frame_info,
                quality_reason="config_stale" if not config_fresh else "disarmed",
            )
            self._record_metrics(now_val, started)
            return event

        height, width = int(frame.shape[0]), int(frame.shape[1])
        quality_reason: str | None = None
        detect_error: str | None = None
        detection: dict[str, Any] | None = None
        if self.pose_landmarker is None:
            detect_error = "pose_model_unavailable"
        else:
            # RtspSource selects a MediaPipe clock from the configured input mode.
            # Keep the legacy media-time fallback for callers that provide frames
            # directly without the explicit pose timestamp field.
            pose_time = frame_info.get("pose_timestamp")
            if pose_time is None:
                pose_time = (
                    media_time
                    if media_time is not None
                    else frame_info.get("monotonic", ts)
                )
            timestamp_ms = round(float(pose_time) * 1000)
            try:
                detection = self.pose_landmarker.detect(frame, timestamp_ms)
            except Exception as exc:
                detect_error = f"pose_error: {exc}"
                detection = None

        landmarks = None if detection is None else detection.get("landmarks")
        bbox = None if detection is None else detection.get("bbox")

        if landmarks is None or bbox is None:
            if detect_error is not None:
                quality_reason = detect_error
            elif landmarks is None:
                quality_reason = "no_target"
            else:
                quality_reason = "bbox_degenerate"
            self._clear_tracking()
            event = self._observe_unknown(
                ts=ts,
                now=now_val,
                config_fresh=config_fresh,
                frame_info=frame_info,
                quality_reason=quality_reason,
            )
            self._record_metrics(now_val, started)
            return event

        bbox = tuple(float(v) for v in bbox)
        if self._last_bbox is not None and self._is_target_jump(self._last_bbox, bbox):
            self._clear_tracking()
        self._last_bbox = bbox

        feature = frame_features(np.asarray(landmarks), width, height)
        if feature is not None:
            self._features.append(feature)
            if (
                self.region_polygon is not None
                and feature[101] > 0.5
                and point_in_polygon(
                    float(feature[99]), float(feature[100]), self.region_polygon
                )
            ):
                if self._foot_dwell_start is None:
                    self._foot_dwell_start = ts
            else:
                self._foot_dwell_start = None
        else:
            self._foot_dwell_start = None
            self._clear_tracking()

        pose_label = "unknown"
        pose_conf = 0.0
        if feature is None:
            quality_reason = "feature_invalid"
        elif len(self._features) < self._window_size:
            quality_reason = "window_warmup"
        elif self.classifier is None:
            quality_reason = "classifier_unavailable"
        else:
            try:
                prediction = self.classifier.predict(
                    np.stack(list(self._features), axis=0)
                )
                label = str(prediction.get("label", "unknown"))
                conf = float(prediction.get("conf", 0.0))
                if label not in _VALID_LABELS:
                    label = "unknown"
                    conf = 0.0
                if label != "unknown" and conf < self.pose_threshold:
                    label = "unknown"
                    conf = 0.0
                    quality_reason = "low_pose_conf"
                if label != "unknown":
                    pose_label = label
                    pose_conf = conf
                elif quality_reason is None:
                    quality_reason = "low_pose_conf"
            except Exception as exc:
                quality_reason = f"classifier_error: {exc}"

        if (
            getattr(self.classifier, "actions_only", False)
            and pose_label in ("normal", "bend")
            and self._foot_dwell_start is not None
            and ts - self._foot_dwell_start >= self._dwell_sec
        ):
            pose_label = "intrusion"
        elif pose_label == "intrusion":
            if self.region_polygon is None:
                pose_label, pose_conf = "unknown", 0.0
                quality_reason = "region_unconfigured"
            elif feature is None or feature[101] <= 0.5:
                pose_label, pose_conf = "unknown", 0.0
                quality_reason = "foot_invalid"
            elif self._foot_dwell_start is None:
                pose_label, pose_conf = "unknown", 0.0
                quality_reason = "outside_region"
            elif (ts - self._foot_dwell_start) < self._dwell_sec:
                pose_label, pose_conf = "unknown", 0.0
                quality_reason = "region_dwell_pending"

        depth_value: float | None = None
        depth_reason: str | None = None
        raw_score: float | None = None
        if self.depth_estimator is None:
            depth_reason = "depth_model_unavailable"
        else:
            try:
                rgb = cv2.cvtColor(np.asarray(frame), cv2.COLOR_BGR2RGB)
                result = self.depth_estimator.predict(rgb, bbox)
                if isinstance(result, dict):
                    raw = result.get("raw_score")
                    if raw is not None and math.isfinite(float(raw)):
                        raw_score = float(raw)
                    value = result.get("depth_score")
                    if (
                        value is not None
                        and math.isfinite(float(value))
                        and 0.0 <= float(value) <= 1.0
                    ):
                        depth_value = float(value)
                    else:
                        depth_reason = result.get("reason") or "depth_unavailable"
                else:
                    depth_reason = "depth_unavailable"
            except Exception as exc:
                depth_reason = f"depth_error: {exc}"
        self.last_raw_score = raw_score
        if quality_reason is None and depth_value is None and depth_reason:
            quality_reason = depth_reason

        event = self.state_machine.process(
            timestamp=ts,
            pose_label=pose_label,
            pose_conf=pose_conf,
            depth_score=depth_value,
            config_fresh=config_fresh,
        )
        event = self._enrich_event(
            event,
            frame_info=frame_info,
            quality_reason=quality_reason,
        )
        event["raw_score"] = raw_score
        self.last_quality_reason = quality_reason
        self.last_event = event
        self._publish(event)
        self._record_metrics(now_val, started)
        self._maybe_heartbeat(now_val, config_fresh)
        return event

    def _record_metrics(self, now: float, started: float) -> None:
        elapsed_ms = max(0.0, (self._perf_counter() - started) * 1000.0)
        with self._metrics_lock:
            self.processed_frames += 1
            self._latencies_ms.append(elapsed_ms)
            self._frame_times.append(float(now))


class VisionRuntime:
    def __init__(
        self,
        pipeline: VisionPipeline,
        frames: Iterable[dict[str, Any]],
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.pipeline = pipeline
        self._frames = frames
        self._stop = stop_event or threading.Event()
        self._thread: threading.Thread | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self.last_error: str | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._thread = threading.Thread(
            target=self._run, name="vision-runtime", daemon=True
        )
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="vision-heartbeat", daemon=True
        )
        self._thread.start()
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(1.0):
            now = float(self.pipeline._clock())
            try:
                self.pipeline._maybe_heartbeat(now, self.pipeline._config_fresh(now))
            except Exception:
                pass

    def _run(self) -> None:
        try:
            for frame_info in self._frames:
                if self._stop.is_set():
                    break
                if frame_info is None:
                    continue
                try:
                    self.pipeline.step(frame_info)
                except Exception as exc:
                    self.last_error = str(exc)
                    self.pipeline.last_runtime_error = self.last_error
        except Exception as exc:
            self.last_error = str(exc)
            self.pipeline.last_runtime_error = self.last_error

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        heartbeat = self._heartbeat_thread
        if (
            heartbeat is not None
            and heartbeat.is_alive()
            and heartbeat is not threading.current_thread()
        ):
            heartbeat.join(timeout)
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout)
