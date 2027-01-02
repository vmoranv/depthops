# ruff: noqa: E402
from __future__ import annotations

import importlib
import os
import sys
import tempfile
import threading
import unittest
import uuid
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "vision-service"))

from fastapi.testclient import TestClient  # noqa: E402
from src.capture import (  # noqa: E402
    ReconnectBackoff,
    RtspSource,
    SampleClock,
    frame_digest,
    is_invalid_frame,
)
from src.config_client import ConfigCache  # noqa: E402
from src.inference import DepthEstimator, PoseClassifier, PoseLandmarker  # noqa: E402
from src.pipeline import VisionPipeline, point_in_polygon  # noqa: E402
from src.publisher import MqttPublisher  # noqa: E402
from src.state_machine import AlarmStateMachine, VisionConfig  # noqa: E402

FIXED_UTC = datetime(2026, 12, 28, 0, 0, 31, tzinfo=UTC)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += float(delta)


class FakeLandmarker:
    def __init__(self, landmarks=None, bbox=(20.0, 10.0, 140.0, 110.0)) -> None:
        self.landmarks = landmarks
        self.bbox = bbox
        self.calls: list[int] = []

    def detect(self, frame, timestamp_ms):
        self.calls.append(int(timestamp_ms))
        if self.landmarks is None:
            return {"landmarks": None, "bbox": None}
        return {"landmarks": self.landmarks, "bbox": self.bbox}


class FakeClassifier:
    def __init__(
        self,
        label: str = "normal",
        conf: float = 0.95,
        provider: str = "CPUExecutionProvider",
        model_version: str = "pose-head-test",
    ) -> None:
        self.label = label
        self.conf = conf
        self.provider = provider
        self.model_version = model_version
        self.calls = 0

    def predict(self, window):
        arr = np.asarray(window)
        assert arr.shape in ((16, 102), (102, 16)), arr.shape
        self.calls += 1
        return {"label": self.label, "conf": self.conf, "logits": [0.0, 0.0, 0.0, 0.0]}


class FakeDepth:
    provider = "CPUExecutionProvider"

    def __init__(self, score: float = 0.1, reason: str | None = None) -> None:
        self.score = score
        self.reason = reason
        self.calibration_version = "cal-test"
        self.calls: list[tuple] = []

    def predict(self, image_rgb, bbox):
        self.calls.append(tuple(bbox))
        if self.reason is not None:
            return {"depth_score": None, "raw_score": None, "reason": self.reason}
        return {"depth_score": self.score, "raw_score": 0.5, "reason": None}


class FakePublisher:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.heartbeats: list[dict] = []

    def publish_event(self, event: dict) -> bool:
        self.events.append(event)
        return True

    def publish_heartbeat(self, payload: dict) -> bool:
        self.heartbeats.append(payload)
        return True


def make_landmarks() -> np.ndarray:
    lm = np.zeros((33, 3), dtype=np.float32)
    for i in range(33):
        lm[i] = (0.5 + (i % 5) * 0.02, 0.2 + (i % 7) * 0.05, 1.0)
    lm[11] = (0.45, 0.30, 1.0)
    lm[12] = (0.55, 0.30, 1.0)
    lm[23] = (0.45, 0.50, 1.0)
    lm[24] = (0.55, 0.50, 1.0)
    lm[27] = (0.45, 0.80, 1.0)
    lm[28] = (0.55, 0.80, 1.0)
    return lm


def make_frame() -> np.ndarray:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:] = 128
    return frame


def payload(version: int = 1, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "is_armed": True,
        "enter_thresh": 0.78,
        "exit_thresh": 0.68,
        "consecutive_frames": 3,
        "cooldown_sec": 10.0,
        "config_version": version,
    }
    data.update(overrides)
    return data


def make_info(
    clock: FakeClock, *, media_time: float | None = None, frame=None, **extra
):
    info = {
        "frame": make_frame() if frame is None else frame,
        "frame_id": 1,
        "media_time": clock.now if media_time is None else media_time,
        "capture_monotonic": clock.now,
        "capture_utc": "2026-12-28T00:00:31Z",
    }
    info.update(extra)
    return info


def build_pipeline(
    clock: FakeClock,
    *,
    cache: ConfigCache | None = None,
    config_payload: dict | None = None,
    classifier: FakeClassifier | None = None,
    depth: FakeDepth | None = None,
    landmarker: FakeLandmarker | None = None,
    publisher: FakePublisher | None = None,
    snapshot_root: str | None = None,
    region_polygon=None,
    config_fetcher=None,
) -> VisionPipeline:
    config = config_payload or payload(1)
    if cache is None:
        cache = ConfigCache(poll_interval=2.0, stale_after=6.0)
        cache.adopt(config, clock.now)
    state_machine = AlarmStateMachine(
        VisionConfig.from_mapping(config),
        pose_threshold=0.70,
        calibration_version="cal-test",
    )
    return VisionPipeline(
        device_id="cam01",
        target_fps=5.0,
        pose_threshold=0.70,
        snapshot_root=snapshot_root,
        region_polygon=region_polygon,
        pose_landmarker=landmarker or FakeLandmarker(make_landmarks()),
        classifier=classifier or FakeClassifier(),
        depth_estimator=depth or FakeDepth(),
        state_machine=state_machine,
        config_cache=cache,
        config_fetcher=config_fetcher,
        publisher=publisher or FakePublisher(),
        model_version="pose-head-test",
        calibration_version="cal-test",
        clock=clock,
        utcnow=lambda: FIXED_UTC,
    )


class ContractAssertions(unittest.TestCase):
    def assert_vision_event_contract(self, event: dict) -> None:
        self.assertEqual(event["schema_version"], "1.0")
        self.assertEqual(event["device_id"], "cam01")
        timestamp = event["timestamp"]
        self.assertIsInstance(timestamp, str)
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        self.assertIsNotNone(parsed.tzinfo)
        uuid.UUID(event["event_id"])
        self.assertIsInstance(event["armed"], bool)
        self.assertIsInstance(event["config_version"], int)
        self.assertGreaterEqual(event["config_version"], 1)
        self.assertIn(
            event["pose_label"], {"normal", "bend", "fall", "intrusion", "unknown"}
        )
        self.assertGreaterEqual(event["pose_conf"], 0.0)
        self.assertLessEqual(event["pose_conf"], 1.0)
        depth = event["depth_score"]
        if depth is not None:
            self.assertGreaterEqual(depth, 0.0)
            self.assertLessEqual(depth, 1.0)
        self.assertIsInstance(event["is_near"], bool)
        if depth is None:
            self.assertFalse(event["is_near"])
        self.assertIn(event["alarm_level"], {"NONE", "WARN", "HIGH"})
        if event["alarm_level"] == "WARN":
            self.assertTrue(event["is_near"])
            self.assertIn(event["pose_label"], {"normal", "bend", "unknown"})
        if event["alarm_level"] == "HIGH":
            self.assertIn(event["pose_label"], {"fall", "intrusion"})
        path = event.get("snapshot_path")
        if path is not None:
            self.assertFalse(path.startswith("/"))
            self.assertNotIn("\\", path)
            self.assertNotIn("..", path.split("/"))
        self.assertIsInstance(event["model_version"], str)
        self.assertEqual(event["calibration_version"], "cal-test")
        self.assertIsInstance(event["transition_reason"], str)
        self.assertIsInstance(event["consecutive_count"], int)
        self.assertGreaterEqual(event["cooldown_remaining"], 0.0)


class PipelineBehaviorTests(ContractAssertions):
    def test_warn_single_alarm_hold_and_resolved(self) -> None:
        clock = FakeClock(0.0)
        depth = FakeDepth(score=0.1)
        publisher = FakePublisher()
        with tempfile.TemporaryDirectory() as directory:
            pipeline = build_pipeline(
                clock,
                depth=depth,
                publisher=publisher,
                snapshot_root=directory,
            )
            for _ in range(16):
                event = pipeline.step(make_info(clock))
                self.assert_vision_event_contract(event)
                clock.advance(0.1)

            depth.score = 0.8
            outputs = []
            for _ in range(3):
                outputs.append(pipeline.step(make_info(clock)))
                clock.advance(0.1)
            self.assertEqual(
                [e["alarm_level"] for e in outputs], ["NONE", "NONE", "WARN"]
            )
            warn = outputs[-1]
            self.assertEqual(warn["transition_reason"], "near_confirmed")
            self.assert_vision_event_contract(warn)
            snapshot_file = Path(directory) / warn["snapshot_path"]
            self.assertTrue(snapshot_file.is_file())
            self.assertEqual(
                warn["snapshot_path"], f"cam01/20261228/{warn['event_id']}.jpg"
            )

            hold = pipeline.step(make_info(clock))
            clock.advance(0.1)
            self.assertEqual(hold["alarm_level"], "NONE")
            self.assertEqual(hold["transition_reason"], "active_hold")

            depth.score = 0.5
            safe = []
            for _ in range(3):
                safe.append(pipeline.step(make_info(clock)))
                clock.advance(0.1)
            self.assertEqual(
                [e["transition_reason"] for e in safe],
                ["active_hold", "active_hold", "resolved"],
            )
            self.assertIsNone(pipeline.state_machine.active_alarm)

            warn_events = [e for e in publisher.events if e["alarm_level"] == "WARN"]
            self.assertEqual(len(warn_events), 1)
            self.assertEqual(len(publisher.events), 16 + 3 + 1 + 3)
            for event in publisher.events:
                self.assert_vision_event_contract(event)

    def test_fall_high_snapshot_and_snapshot_failure(self) -> None:
        clock = FakeClock(0.0)
        classifier = FakeClassifier("normal", 0.95)
        publisher = FakePublisher()
        with tempfile.TemporaryDirectory() as directory:
            pipeline = build_pipeline(
                clock,
                classifier=classifier,
                publisher=publisher,
                snapshot_root=directory,
            )
            for _ in range(16):
                pipeline.step(make_info(clock))
                clock.advance(0.1)
            classifier.label = "fall"
            outputs = []
            for _ in range(3):
                outputs.append(pipeline.step(make_info(clock)))
                clock.advance(0.1)
            high = outputs[-1]
            self.assertEqual(high["alarm_level"], "HIGH")
            self.assertEqual(high["transition_reason"], "fall_confirmed")
            self.assert_vision_event_contract(high)
            self.assertEqual(
                high["snapshot_path"], f"cam01/20261228/{high['event_id']}.jpg"
            )
            self.assertTrue((Path(directory) / high["snapshot_path"]).is_file())
            self.assertIsNone(high.get("failure_reason"))

        clock = FakeClock(0.0)
        classifier = FakeClassifier("normal", 0.95)
        publisher = FakePublisher()
        with tempfile.TemporaryDirectory() as directory:
            pipeline = build_pipeline(
                clock,
                classifier=classifier,
                publisher=publisher,
                snapshot_root=directory,
            )
            for _ in range(16):
                pipeline.step(make_info(clock))
                clock.advance(0.1)
            classifier.label = "fall"
            for _ in range(2):
                pipeline.step(make_info(clock))
                clock.advance(0.1)
            with mock.patch(
                "src.pipeline.write_snapshot", side_effect=OSError("disk full")
            ):
                high = pipeline.step(make_info(clock))
            self.assertEqual(high["alarm_level"], "HIGH")
            self.assertIsNone(high["snapshot_path"])
            self.assertIn("snapshot_failed", high["failure_reason"])
            self.assertEqual(publisher.events[-1]["event_id"], high["event_id"])
            self.assertEqual(publisher.events[-1]["alarm_level"], "HIGH")

    def test_config_expiry_and_version_change(self) -> None:
        clock = FakeClock(0.0)
        classifier = FakeClassifier("normal", 0.95)
        pipeline = build_pipeline(clock, classifier=classifier)
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        classifier.label = "fall"
        clock.now = 7.0
        expired = pipeline.step(make_info(clock))
        self.assertEqual(expired["transition_reason"], "config_stale")
        self.assertEqual(expired["alarm_level"], "NONE")
        self.assertIsNone(pipeline.state_machine.active_alarm)
        self.assertIn("config_stale", pipeline.degraded_reason)
        self.assertFalse(pipeline.feature_window)
        for _ in range(3):
            clock.advance(0.1)
            out = pipeline.step(make_info(clock))
            self.assertEqual(out["alarm_level"], "NONE")
            self.assertEqual(out["transition_reason"], "config_stale")
        pipeline.config_cache.adopt(payload(1), clock.now)
        restarted = pipeline.step(make_info(clock))
        self.assertEqual(restarted["quality_reason"], "window_warmup")
        self.assertEqual(len(pipeline.feature_window), 1)

        clock = FakeClock(0.0)
        current = {"payload": payload(1)}
        cache = ConfigCache(poll_interval=2.0, stale_after=6.0)
        cache.adopt(payload(1), clock.now)
        classifier = FakeClassifier("normal", 0.95)
        pipeline = build_pipeline(
            clock,
            cache=cache,
            classifier=classifier,
            config_fetcher=lambda: current["payload"],
        )
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        classifier.label = "fall"
        for _ in range(2):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        self.assertEqual(pipeline.state_machine.fall_count, 2)

        current["payload"] = payload(2)
        classifier.label = "normal"
        clock.now = 2.1
        event = pipeline.step(make_info(clock))
        self.assertEqual(event["config_version"], 2)
        self.assertEqual(pipeline.state_machine.config.config_version, 2)
        self.assertEqual(cache.adopted_version, 2)
        self.assertEqual(pipeline.config_version, 2)
        self.assertEqual(pipeline.state_machine.fall_count, 0)
        self.assertEqual(len(pipeline.feature_window), 1)
        self.assertEqual(pipeline.state_machine.active_alarm, None)

    def test_same_version_refresh_after_expiry_clears_active_alarm(self) -> None:
        clock = FakeClock()
        pipeline = build_pipeline(
            clock, config_fetcher=lambda: payload(), depth=FakeDepth(0.9)
        )
        for _ in range(3):
            pipeline.step(make_info(clock))
        self.assertIsNotNone(pipeline.state_machine.active_alarm)
        clock.advance(7)
        event = pipeline.step(make_info(clock))
        self.assertIsNone(pipeline.state_machine.active_alarm)
        self.assertEqual(len(pipeline.feature_window), 1)
        self.assertEqual(event["counts"]["near"], 1)
        self.assertEqual(event["cooldown_remaining"], 0)

    def test_three_action_head_reuses_dwell_and_preserves_fall_and_unknown(self):
        clock = FakeClock()
        classifier = FakeClassifier("bend", 0.9)
        classifier.actions_only = True
        polygon = [[0, 0], [1, 0], [1, 1], [0, 1]]
        pipeline = build_pipeline(clock, classifier=classifier, region_polygon=polygon)
        for _ in range(16):
            event = pipeline.step(make_info(clock))
            clock.advance(0.1)
        self.assertEqual(event["pose_label"], "bend")
        clock.now = 2.0
        self.assertEqual(pipeline.step(make_info(clock))["pose_label"], "intrusion")
        classifier.label = "fall"
        clock.advance(0.2)
        self.assertEqual(pipeline.step(make_info(clock))["pose_label"], "fall")
        classifier.label = "normal"
        classifier.conf = 0.5
        clock.advance(0.2)
        self.assertEqual(pipeline.step(make_info(clock))["pose_label"], "unknown")

    def test_intrusion_requires_two_second_region_dwell(self) -> None:
        clock = FakeClock(0.0)
        classifier = FakeClassifier("intrusion", 0.9)
        polygon = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        pipeline = build_pipeline(clock, classifier=classifier, region_polygon=polygon)
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        clock.now = 1.6
        pending = pipeline.step(make_info(clock))
        self.assertEqual(pending["pose_label"], "unknown")
        self.assertEqual(pending["quality_reason"], "region_dwell_pending")
        self.assertEqual(pipeline.state_machine.intrusion_count, 0)

        clock.now = 2.0
        allowed = pipeline.step(make_info(clock))
        self.assertEqual(allowed["pose_label"], "intrusion")
        self.assertEqual(allowed["pose_conf"], 0.9)
        self.assertEqual(pipeline.state_machine.intrusion_count, 1)

        clock = FakeClock(0.0)
        outside_polygon = [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]]
        pipeline = build_pipeline(
            clock,
            classifier=FakeClassifier("intrusion", 0.9),
            region_polygon=outside_polygon,
        )
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        clock.now = 3.0
        outside = pipeline.step(make_info(clock))
        self.assertEqual(outside["pose_label"], "unknown")
        self.assertEqual(outside["quality_reason"], "outside_region")

        pipeline = build_pipeline(clock, classifier=FakeClassifier("intrusion", 0.9))
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        unconfigured = pipeline.step(make_info(clock))
        self.assertEqual(unconfigured["pose_label"], "unknown")
        self.assertEqual(unconfigured["quality_reason"], "region_unconfigured")

    def test_no_target_and_window_insufficient(self) -> None:
        clock = FakeClock(0.0)
        depth = FakeDepth(score=0.5)
        pipeline = build_pipeline(
            clock, landmarker=FakeLandmarker(landmarks=None), depth=depth
        )
        event = pipeline.step(make_info(clock))
        self.assertEqual(event["pose_label"], "unknown")
        self.assertEqual(event["pose_conf"], 0.0)
        self.assertIsNone(event["depth_score"])
        self.assertEqual(event["quality_reason"], "no_target")
        self.assertEqual(depth.calls, [])

        pipeline = build_pipeline(clock, depth=FakeDepth(score=0.5))
        warmup = pipeline.step(make_info(clock))
        self.assertEqual(warmup["pose_label"], "unknown")
        self.assertEqual(warmup["quality_reason"], "window_warmup")
        self.assertEqual(warmup["depth_score"], 0.5)

        pipeline = build_pipeline(
            clock, landmarker=FakeLandmarker(make_landmarks(), bbox=None)
        )
        degenerate = pipeline.step(make_info(clock))
        self.assertEqual(degenerate["pose_label"], "unknown")
        self.assertEqual(degenerate["quality_reason"], "bbox_degenerate")
        self.assertIsNone(degenerate["depth_score"])

    def test_reset_and_time_rollback_keep_active_alarm(self) -> None:
        clock = FakeClock(0.0)
        classifier = FakeClassifier("normal", 0.95)
        publisher = FakePublisher()
        pipeline = build_pipeline(clock, classifier=classifier, publisher=publisher)
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        classifier.label = "fall"
        for _ in range(3):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        self.assertEqual(pipeline.state_machine.active_alarm["level"], "HIGH")
        self.assertEqual(pipeline.state_machine.fall_count, 3)

        reset_event = pipeline.step(
            {
                "frame": None,
                "reset": True,
                "reason": "stream_lost",
                "media_time": None,
                "capture_monotonic": clock.now,
                "capture_utc": "2026-12-28T00:00:31Z",
            }
        )
        self.assertEqual(reset_event["alarm_level"], "NONE")
        self.assertEqual(reset_event["transition_reason"], "active_hold")
        self.assertEqual(len(pipeline.feature_window), 0)
        self.assertEqual(pipeline.state_machine.fall_count, 0)
        self.assertEqual(pipeline.state_machine.active_alarm["level"], "HIGH")

        clock = FakeClock(0.0)
        classifier = FakeClassifier("normal", 0.95)
        pipeline = build_pipeline(clock, classifier=classifier)
        for _ in range(16):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        classifier.label = "fall"
        for _ in range(3):
            pipeline.step(make_info(clock))
            clock.advance(0.1)
        self.assertEqual(pipeline.state_machine.active_alarm["level"], "HIGH")
        old_media_time = clock.now
        clock.advance(0.1)
        rollback = pipeline.step(make_info(clock, media_time=old_media_time - 0.5))
        self.assertEqual(rollback["alarm_level"], "NONE")
        self.assertEqual(rollback["transition_reason"], "active_hold")
        self.assertEqual(len(pipeline.feature_window), 1)
        self.assertEqual(pipeline.state_machine.fall_count, 0)
        self.assertEqual(pipeline.state_machine.active_alarm["level"], "HIGH")

    def test_heartbeat_payload_fields(self) -> None:
        clock = FakeClock(10.0)
        publisher = FakePublisher()
        pipeline = build_pipeline(clock, publisher=publisher)
        pipeline.step(make_info(clock))
        self.assertTrue(publisher.heartbeats)
        heartbeat = publisher.heartbeats[0]
        for key in (
            "device_id",
            "timestamp",
            "status",
            "fps",
            "latency_ms",
            "uptime_sec",
            "provider",
            "model_version",
            "config_version",
        ):
            self.assertIn(key, heartbeat)
        self.assertEqual(heartbeat["device_id"], "cam01")
        self.assertEqual(heartbeat["model_version"], "pose-head-test")
        self.assertEqual(heartbeat["config_version"], 1)
        self.assertIn(heartbeat["status"], {"ONLINE", "DEGRADED"})
        self.assertGreaterEqual(heartbeat["fps"], 0.0)
        self.assertGreaterEqual(heartbeat["latency_ms"], 0.0)
        self.assertGreaterEqual(heartbeat["uptime_sec"], 0.0)

    def test_metrics_snapshot_is_safe_during_frame_updates(self) -> None:
        class BlockingDeque(deque):
            entered = threading.Event()
            release = threading.Event()

            def __iter__(self):
                iterator = super().__iter__()
                for index in range(len(self)):
                    value = next(iterator)
                    if index == 0:
                        self.entered.set()
                        self.release.wait(timeout=2.0)
                    yield value

        clock = FakeClock()
        pipeline = build_pipeline(clock)
        samples = BlockingDeque([1.0, 2.0, 3.0], maxlen=100)
        pipeline._latencies_ms = samples
        errors: list[BaseException] = []

        def read_percentile() -> None:
            try:
                _ = pipeline.p95_latency_ms
            except BaseException as exc:  # pragma: no cover - assertion below
                errors.append(exc)

        reader = threading.Thread(target=read_percentile)
        reader.start()
        self.assertTrue(samples.entered.wait(timeout=2.0))
        writer = threading.Thread(
            target=pipeline._record_metrics, args=(clock.now, 0.0)
        )
        writer.start()
        samples.release.set()
        reader.join(timeout=2.0)
        writer.join(timeout=2.0)
        self.assertFalse(reader.is_alive())
        self.assertFalse(writer.is_alive())
        self.assertEqual(errors, [])


class PublisherTests(ContractAssertions):
    def test_replay_preserves_identity_and_discards_old_versions(self) -> None:
        clock = FakeClock()
        publisher = FakePublisher()
        config = payload(1, consecutive_frames=1)
        pipeline = build_pipeline(
            clock,
            publisher=publisher,
            depth=FakeDepth(0.9),
            config_fetcher=lambda: config,
        )
        with (
            mock.patch.object(publisher, "publish_event", return_value=False),
            self.assertLogs("src.pipeline"),
        ):
            alarm = pipeline.step(make_info(clock, frame_id=42))
        self.assertEqual(alarm["alarm_level"], "WARN")
        self.assertEqual(pipeline.pending_events, 1)
        self.assertEqual(pipeline.publish_failures, 1)
        self.assertEqual(pipeline.last_publish_error, "mqtt_publish_failed")
        clock.advance(2)
        pipeline.step(make_info(clock))
        self.assertEqual(pipeline.pending_events, 0)
        self.assertEqual(publisher.events[0]["event_id"], alarm["event_id"])
        self.assertEqual(publisher.events[0]["frame_id"], 42)
        self.assertEqual(publisher.events[0]["run_id"], alarm["run_id"])

        with self.assertLogs("src.pipeline"):
            with mock.patch.object(
                publisher, "publish_event", side_effect=OSError("offline")
            ):
                old = pipeline.step(make_info(clock))
            config.update(payload(2, is_armed=0))
            clock.advance(2)
            pipeline.step(make_info(clock))
        self.assertEqual(pipeline.pending_events, 0)
        self.assertEqual(pipeline.dropped_events, 1)
        self.assertNotIn(old["event_id"], {e["event_id"] for e in publisher.events})
        self.assertFalse(pipeline.feature_window)

    def test_queue_evicts_observations_before_alarms(self) -> None:
        clock = FakeClock()
        publisher = FakePublisher()
        pipeline = build_pipeline(clock, publisher=publisher, depth=FakeDepth(0.9))
        with (
            mock.patch.object(publisher, "publish_event", return_value=False),
            self.assertLogs("src.pipeline"),
        ):
            events = [
                pipeline.step(make_info(clock, frame_id=index)) for index in range(104)
            ]
        self.assertEqual(pipeline.pending_events, 100)
        self.assertEqual(pipeline.dropped_events, 4)
        pipeline.step(make_info(clock))
        self.assertEqual(publisher.events[0]["event_id"], events[2]["event_id"])
        self.assertEqual(publisher.events[0]["alarm_level"], "WARN")
        self.assertEqual(publisher.events[1]["frame_id"], 5)

    def test_mqtt_nonzero_result_code_means_failure(self) -> None:
        publisher = MqttPublisher("localhost", 1883, "guard", "cam01")
        publisher._client = mock.Mock()
        publisher._client.publish.return_value.rc = 4
        publisher._connected = True
        self.assertFalse(publisher.publish_event({"event_id": "x"}))
        self.assertIn("rc=4", publisher.last_error)

    def test_publisher_topics_payload_and_offline_safety(self) -> None:
        publisher = MqttPublisher("localhost", 1883, "guard", "cam01", qos=1)
        self.assertEqual(publisher.event_topic, "guard/cam01/event")
        self.assertEqual(publisher.heartbeat_topic, "guard/cam01/heartbeat")
        self.assertFalse(publisher.connected)
        self.assertFalse(publisher.publish_event({"event_id": "x"}))
        self.assertFalse(publisher.connected)

        calls = []

        class FakeClient:
            def publish(self, topic, payload, qos=0, retain=False):
                calls.append((topic, payload, qos, retain))
                return object()

        publisher._client = FakeClient()
        publisher._connected = True
        event = {
            "schema_version": "1.0",
            "event_id": str(uuid.uuid4()),
            "device_id": "cam01",
            "timestamp": "2026-12-28T00:00:31Z",
            "armed": True,
            "config_version": 1,
            "pose_label": "normal",
            "pose_conf": 0.9,
            "depth_score": 0.8,
            "is_near": True,
            "alarm_level": "WARN",
        }
        self.assertTrue(publisher.publish_event(event))
        self.assertTrue(publisher.publish_heartbeat({"device_id": "cam01"}))
        self.assertEqual(calls[0][0], "guard/cam01/event")
        self.assertEqual(calls[0][2], 1)
        self.assertFalse(calls[0][3])
        self.assertEqual(calls[1][0], "guard/cam01/heartbeat")
        self.assertFalse(calls[1][3])
        import json

        decoded = json.loads(calls[0][1].decode("utf-8"))
        self.assertEqual(decoded["event_id"], event["event_id"])
        self.assertEqual(decoded["alarm_level"], "WARN")
        self.assert_vision_event_contract(
            {
                **decoded,
                "model_version": "x",
                "calibration_version": "cal-test",
                "transition_reason": "near_confirmed",
                "consecutive_count": 3,
                "cooldown_remaining": 10.0,
            }
        )


class CaptureAndInferenceTests(unittest.TestCase):
    def test_pose_head_output_requires_matching_mode(self):
        session = mock.Mock()
        session.get_inputs.return_value = [mock.Mock(shape=[1, 102, 16])]
        with mock.patch("src.inference._create_session", return_value=(session, "CPU")):
            for count in (2, 3):
                session.get_outputs.return_value = [mock.Mock(shape=[1, count])]
                with self.assertRaisesRegex(ValueError, "pose requires"):
                    PoseClassifier(__file__)
            classifier = PoseClassifier(__file__, head_mode="actions_rule")
            self.assertTrue(classifier.actions_only)
            session.get_outputs.return_value = [mock.Mock(shape=[1, 4])]
            self.assertFalse(PoseClassifier(__file__).actions_only)

    def test_source_freeze_and_reconnect_reset_pipeline(self) -> None:
        clock = FakeClock()
        delays = []
        source = RtspSource("rtsp://test", clock=clock, sleep=delays.append)
        frame = make_frame()
        capture = mock.Mock()
        samples = iter(
            [
                (0, True),
                (200, True),
                (200, True),
                (200, True),
                (200, True),
                (200, False),
                (200, True),
            ]
        )

        def read():
            position, ok = next(samples)
            clock.advance(1.0)
            capture.get.return_value = position
            return ok, frame

        capture.read.side_effect = read
        pipeline = build_pipeline(
            clock, depth=FakeDepth(0.9), config_fetcher=lambda: payload()
        )
        with mock.patch("cv2.VideoCapture", return_value=capture):
            frames = source.frames()
            first = next(frames)
            pipeline.step(first)
            second = next(frames)
            pipeline.step(second)
            self.assertEqual(pipeline.state_machine.near_count, 2)
            frozen = next(frames)
            self.assertEqual(frozen["reason"], "stream_frozen")
            self.assertEqual(source.status, "DEGRADED")
            pipeline.step(frozen)
            self.assertFalse(pipeline.feature_window)
            resumed = pipeline.step(next(frames))
            self.assertEqual(resumed["alarm_level"], "NONE")
            self.assertEqual(pipeline.state_machine.near_count, 1)
            self.assertEqual(next(frames)["reason"], "stream_lost")
            self.assertEqual(next(frames)["frame_id"], 4)
            self.assertEqual(delays, [1.0, 1.0])
            frames.close()

    def test_source_open_failures_use_exponential_reconnect_backoff(self) -> None:
        delays = []
        source = RtspSource(
            "rtsp://test",
            reconnect_delays=(1.0, 2.0, 4.0),
            sleep=delays.append,
        )
        failed_capture = mock.Mock()
        failed_capture.isOpened.return_value = False
        with mock.patch(
            "cv2.VideoCapture",
            side_effect=[failed_capture, failed_capture, RuntimeError("stop")],
        ):
            frames = source.frames()
            with self.assertRaisesRegex(RuntimeError, "stop"):
                next(frames)
            frames.close()
        self.assertEqual(delays, [1.0, 2.0])

    def test_source_stop_interrupts_reconnect_wait(self) -> None:
        source = RtspSource("rtsp://test", reconnect_delays=(8.0,))
        failed_capture = mock.Mock()
        failed_capture.isOpened.return_value = False
        opened = threading.Event()

        def capture_factory(*args, **kwargs):
            opened.set()
            return failed_capture

        with mock.patch("cv2.VideoCapture", side_effect=capture_factory):
            frames = source.frames()
            worker = threading.Thread(target=lambda: list(frames), daemon=True)
            worker.start()
            self.assertTrue(opened.wait(timeout=1.0))
            source.stop()
            worker.join(timeout=1.0)
            frames.close()
        self.assertFalse(worker.is_alive())

    def test_reconnect_backoff_sequence(self) -> None:
        backoff = ReconnectBackoff()
        self.assertEqual(
            [backoff.next_delay() for _ in range(5)], [1.0, 2.0, 4.0, 8.0, 8.0]
        )
        backoff.reset()
        self.assertEqual(backoff.next_delay(), 1.0)

    def test_invalid_frame_and_digest(self) -> None:
        self.assertTrue(is_invalid_frame(None))
        self.assertTrue(is_invalid_frame(np.zeros((0, 10, 3), dtype=np.uint8)))
        self.assertTrue(is_invalid_frame(np.zeros((10, 10, 3), dtype=np.uint8)))
        frame = make_frame()
        self.assertFalse(is_invalid_frame(frame))
        self.assertEqual(frame_digest(frame), frame_digest(frame.copy()))
        other = frame.copy()
        other[0, 0, 0] = 1
        self.assertNotEqual(frame_digest(frame), frame_digest(other))

    def test_sample_clock(self) -> None:
        clock = SampleClock(5.0)
        self.assertTrue(clock.should_sample(0.0))
        self.assertFalse(clock.should_sample(0.1))
        self.assertTrue(clock.should_sample(0.2))
        self.assertTrue(clock.should_sample(1.0, media_time=2.0))
        self.assertTrue(clock.should_sample(1.05, media_time=1.0))
        clock.reset()
        self.assertTrue(clock.should_sample(1.06))

    def test_point_in_polygon_boundary(self) -> None:
        polygon = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.assertTrue(point_in_polygon(0.5, 0.5, polygon))
        self.assertTrue(point_in_polygon(0.0, 0.5, polygon))
        self.assertTrue(point_in_polygon(1.0, 1.0, polygon))
        self.assertFalse(point_in_polygon(1.5, 0.5, polygon))
        self.assertFalse(point_in_polygon(0.5, 0.5, [(0.0, 0.0), (1.0, 1.0)]))

    def test_real_model_classes_require_files(self) -> None:
        with self.assertRaises(FileNotFoundError):
            PoseLandmarker("/nonexistent/pose.task")
        with self.assertRaises(FileNotFoundError):
            PoseClassifier("/nonexistent/pose.onnx")
        with self.assertRaises(FileNotFoundError):
            DepthEstimator("/nonexistent/depth.onnx", None)


class MainStubTests(unittest.TestCase):
    def test_health_stub_when_models_missing(self) -> None:
        module = importlib.import_module("src.main")
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            env = {
                "DEVICE_ID": "cam-stub",
                "POSE_LANDMARKER_MODEL": str(missing / "pose.task"),
                "POSE_HEAD_MODEL": str(missing / "head.onnx"),
                "DEPTH_MODEL": str(missing / "depth.onnx"),
                "CALIBRATION_PATH": str(missing / "calibration.json"),
                "SNAPSHOT_ROOT": str(Path(directory) / "snapshots"),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                module = importlib.reload(module)
                with TestClient(module.app) as client:
                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    body = health.json()
                    self.assertEqual(body["status"], "ok")
                    self.assertFalse(body["ready"])
                    self.assertEqual(body["mode"], "bootstrap-stub")
                    self.assertFalse(body["model_loaded"])
                    self.assertIn("models_missing", body["degraded_reason"])
                    self.assertEqual(body["device_id"], "cam-stub")
                    for key in (
                        "provider",
                        "actual_fps",
                        "processed_frames",
                        "last_latency_ms",
                        "p50_latency_ms",
                        "p95_latency_ms",
                        "config_version",
                        "calibration_version",
                        "uptime_sec",
                        "target_fps",
                    ):
                        self.assertIn(key, body)
                    self.assertEqual(client.get("/healthz").status_code, 200)
                    metrics = client.get("/metrics")
                    self.assertEqual(metrics.status_code, 200)
                    self.assertEqual(metrics.json()["processed_frames"], 0)
                    self.assertEqual(metrics.json()["mode"], "bootstrap-stub")
                    state = client.get("/api/state")
                    self.assertEqual(state.status_code, 200)
                    state_body = state.json()
                    self.assertEqual(state_body["pose_label"], "unknown")
                    self.assertEqual(state_body["alarm_level"], "NONE")
        importlib.reload(module)


if __name__ == "__main__":
    unittest.main()
