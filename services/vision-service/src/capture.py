from __future__ import annotations

import hashlib
import math
import os
import time
from datetime import datetime, timezone

import numpy as np


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ReconnectBackoff:
    def __init__(
        self, initial: float = 1.0, max_delay: float = 8.0, factor: float = 2.0
    ) -> None:
        if initial <= 0 or max_delay < initial or factor < 1.0:
            raise ValueError("invalid backoff parameters")
        self.initial = float(initial)
        self.max_delay = float(max_delay)
        self.factor = float(factor)
        self._next = self.initial

    def next_delay(self) -> float:
        delay = self._next
        self._next = min(self.max_delay, self._next * self.factor)
        return delay

    def reset(self) -> None:
        self._next = self.initial


def is_invalid_frame(frame: object) -> bool:
    if frame is None:
        return True
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim < 2:
        return True
    if any(int(dim) <= 0 for dim in arr.shape[:2]):
        return True
    if not np.issubdtype(arr.dtype, np.number):
        return True
    try:
        peak = float(np.max(arr))
    except (TypeError, ValueError):
        return True
    return not math.isfinite(peak) or peak <= 0.0


def frame_digest(frame: object) -> str | None:
    if frame is None:
        return None
    arr = np.ascontiguousarray(np.asarray(frame))
    if arr.size == 0:
        return None
    digest = hashlib.sha1()
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


class SampleClock:
    def __init__(self, target_fps: float = 5.0) -> None:
        if not isinstance(target_fps, (int, float)) or target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.target_fps = float(target_fps)
        self.interval = 1.0 / self.target_fps
        self._last_sample: float | None = None
        self._last_media_time: float | None = None

    def reset(self) -> None:
        self._last_sample = None
        self._last_media_time = None

    def should_sample(self, now: float, media_time: float | None = None) -> bool:
        current = float(now)
        if (
            media_time is not None
            and self._last_media_time is not None
            and float(media_time) < self._last_media_time
        ):
            self.reset()
        if media_time is not None:
            self._last_media_time = float(media_time)
        if self._last_sample is None or (current - self._last_sample) >= self.interval:
            self._last_sample = current
            return True
        return False


class RtspSource:
    def __init__(
        self,
        url: str,
        *,
        target_fps: float = 5.0,
        reconnect_delays: tuple[float, ...] = (1, 2, 4, 8),
        degraded_after: float = 2.0,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        self.url = url
        self.target_fps = float(target_fps)
        self.reconnect_delays = tuple(float(d) for d in reconnect_delays) or (1.0,)
        self.degraded_after = float(degraded_after)
        self._clock = clock
        self._sleep = sleep
        self._cap = None
        self._status = "DEGRADED"

    @property
    def status(self) -> str:
        return self._status

    def open(self) -> bool:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        import cv2

        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        return True

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def frames(self):
        import cv2

        sample_clock = SampleClock(self.target_fps)
        frame_id = 0
        last_media_time: float | None = None
        last_valid: float | None = None
        reconnect_index = 0

        while True:
            now = self._clock()
            if last_valid is not None and now - last_valid >= self.degraded_after:
                self._status = "DEGRADED"
            if not self.open():
                self._status = "DEGRADED"
                self._sleep(
                    self.reconnect_delays[
                        min(reconnect_index, len(self.reconnect_delays) - 1)
                    ]
                )
                reconnect_index += 1
                continue

            reconnected = False
            while True:
                ok, frame = self._cap.read() if self._cap is not None else (False, None)
                now = self._clock()
                if not ok or is_invalid_frame(frame):
                    self.close()
                    reconnected = True
                    break
                last_valid = now
                self._status = "ONLINE"
                reconnect_index = 0
                try:
                    pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
                except Exception:
                    pos_ms = float("nan")
                media_time = (
                    pos_ms / 1000.0 if math.isfinite(pos_ms) and pos_ms >= 0 else now
                )

                if last_media_time is not None and media_time < last_media_time:
                    sample_clock.reset()
                    yield {
                        "reset": True,
                        "reason": "time_rollback",
                        "frame_id": frame_id,
                        "media_time": media_time,
                        "capture_utc": _utc_iso(),
                        "monotonic": now,
                    }
                last_media_time = media_time

                if not sample_clock.should_sample(now, media_time):
                    continue
                frame_id += 1
                yield {
                    "frame": frame,
                    "frame_id": frame_id,
                    "media_time": media_time,
                    "capture_utc": _utc_iso(),
                    "monotonic": now,
                }

            if reconnected:
                self._sleep(
                    self.reconnect_delays[
                        min(reconnect_index, len(self.reconnect_delays) - 1)
                    ]
                )
                reconnect_index += 1
