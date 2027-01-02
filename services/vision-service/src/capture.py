from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from datetime import UTC, datetime

import numpy as np


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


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
        self._next_sample: float | None = None
        self._last_media_time: float | None = None

    def reset(self) -> None:
        self._next_sample = None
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
        # Anchor to deadlines so decoder jitter doesn't accumulate every frame.
        # Skip missed slots after a stall instead of replaying them in a burst.
        deadline = self._next_sample
        if deadline is None or current >= deadline + self.interval:
            deadline = current
        if current + 1e-9 < deadline:
            return False
        self._next_sample = deadline + self.interval
        return True


class RtspSource:
    def __init__(
        self,
        url: str,
        *,
        input_mode: str = "camera",
        target_fps: float = 5.0,
        reconnect_delays: tuple[float, ...] = (1, 2, 4, 8),
        degraded_after: float = 2.0,
        clock=time.monotonic,
        sleep=time.sleep,
    ) -> None:
        self.url = url
        self._use_media_timestamps = str(input_mode).strip().lower() == "file"
        self.target_fps = float(target_fps)
        self.reconnect_delays = tuple(float(d) for d in reconnect_delays) or (1.0,)
        self.degraded_after = float(degraded_after)
        self._clock = clock
        self._sleep = sleep
        self._uses_default_sleep = sleep is time.sleep
        self._stop_event = threading.Event()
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

    def stop(self) -> None:
        self._stop_event.set()
        self.close()

    def _wait_reconnect(self, delay: float) -> bool:
        if self._uses_default_sleep:
            return self._stop_event.wait(delay)
        self._sleep(delay)
        return self._stop_event.is_set()

    def frames(self):
        import cv2

        sample_clock = SampleClock(self.target_fps)
        frame_id = 0
        reconnect_index = 0
        while not self._stop_event.is_set():
            if reconnect_index:
                delay_index = min(reconnect_index - 1, len(self.reconnect_delays) - 1)
                if self._wait_reconnect(self.reconnect_delays[delay_index]):
                    break
            if self._stop_event.is_set():
                break
            if not self.open():
                reconnect_index = min(reconnect_index + 1, len(self.reconnect_delays))
                continue
            if self._stop_event.is_set():
                self.close()
                break
            reconnect_index = 0
            sample_clock.reset()
            last_media_time = None
            last_sample = None
            last_valid = self._clock()
            reason = "stream_lost"
            try:
                while self._cap is not None:
                    ok, frame = self._cap.read()
                    now = self._clock()
                    if not ok or is_invalid_frame(frame):
                        break
                    media_time = self._media_time()
                    if (
                        media_time is not None
                        and last_media_time is not None
                        and media_time < last_media_time
                    ):
                        sample_clock.reset()
                        last_sample = None
                        yield self._reset("time_rollback", frame_id, media_time, now)
                    # Preserve the last known PTS across missing decoder positions.
                    if media_time is not None:
                        last_media_time = media_time
                    if not sample_clock.should_sample(now):
                        continue
                    # Identical pixels alone can be a person lying still.
                    sample = (media_time, frame_digest(frame))
                    if sample == last_sample:
                        if now - last_valid >= self.degraded_after:
                            reason = "stream_frozen"
                            break
                        continue
                    last_valid = now
                    last_sample = sample
                    self._status = "ONLINE"
                    frame_id += 1
                    pose_timestamp = (
                        media_time
                        if self._use_media_timestamps and media_time is not None
                        else now
                    )
                    yield {
                        "frame": frame,
                        "frame_id": frame_id,
                        "media_time": media_time,
                        "capture_utc": _utc_iso(),
                        "monotonic": now,
                        "pose_timestamp": pose_timestamp,
                    }
            except cv2.error:
                reason = "decode_error"
            finally:
                self.close()
            reconnect_index = 1
            if self._stop_event.is_set():
                break
            self._status = "DEGRADED"
            yield self._reset(reason, frame_id, None, self._clock())

    def _media_time(self) -> float | None:
        import cv2

        try:
            pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        except (cv2.error, TypeError, ValueError):
            return None
        return pos_ms / 1000.0 if math.isfinite(pos_ms) and pos_ms >= 0 else None

    @staticmethod
    def _reset(
        reason: str, frame_id: int, media_time: float | None, now: float
    ) -> dict:
        return {
            "reset": True,
            "reason": reason,
            "frame_id": frame_id,
            "media_time": media_time,
            "capture_utc": _utc_iso(),
            "monotonic": now,
        }
