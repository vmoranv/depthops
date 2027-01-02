# ruff: noqa: E402
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src import snapshot as snapshot_module  # noqa: E402
from src.capture import RtspSource, SampleClock
from src.config_client import (  # noqa: E402
    ConfigCache,
    fetch_config,
    poll_config,
    poll_with_fetcher,
)
from src.pipeline import VisionPipeline
from src.snapshot import (  # noqa: E402
    resolve_snapshot_path,
    snapshot_key,
    write_snapshot,
)


def payload(version: int = 1) -> dict[str, object]:
    return {
        "is_armed": True,
        "enter_thresh": 0.78,
        "exit_thresh": 0.68,
        "consecutive_frames": 3,
        "cooldown_sec": 10.0,
        "config_version": version,
    }


class CaptureTimestampTests(unittest.TestCase):
    def test_sample_deadlines_resist_jitter_and_skip_missed_slots(self) -> None:
        clock = SampleClock(5.0)
        samples = [0.0, 0.223, 0.406, 0.600, 0.810, 1.0]
        self.assertTrue(all(clock.should_sample(t) for t in samples))
        self.assertTrue(clock.should_sample(5.19))
        self.assertFalse(clock.should_sample(5.20))
        self.assertTrue(clock.should_sample(5.39))

    def test_missing_pts_preserves_live_timing_and_detects_real_rollback(self) -> None:
        # A decoder can temporarily return -1 or NaN between valid positions.
        capture = mock.Mock()
        capture.get.side_effect = [1000, -1, 1500, float("nan"), 500]
        frame = np.ones((8, 8, 3), dtype=np.uint8)
        capture.read.return_value = (True, frame)
        clock = mock.Mock(side_effect=[99.75, 100, 100.25, 100.5, 100.75, 101])
        detector = mock.Mock()
        detector.detect.return_value = None
        pipeline = VisionPipeline(pose_landmarker=detector)
        with mock.patch("cv2.VideoCapture", return_value=capture):
            frames = RtspSource("rtsp://test", clock=clock).frames()
            self.addCleanup(frames.close)
            for position in (1.0, None, 1.5, None):
                info = next(frames)
                self.assertEqual(info["media_time"], position)
                self.assertEqual(pipeline.step(info)["media_time"], position)
            reset = next(frames)
            self.assertEqual(reset["reason"], "time_rollback")
            self.assertEqual(reset["media_time"], 0.5)
            pipeline.step(reset)
            self.assertEqual(pipeline.step(next(frames))["media_time"], 0.5)
        self.assertEqual(
            [call.args[1] for call in detector.detect.call_args_list],
            [100000, 100250, 100500, 100750, 101000],
        )

    def test_file_playback_preserves_media_timestamps(self) -> None:
        detector = mock.Mock()
        detector.detect.return_value = None
        pipeline = VisionPipeline(pose_landmarker=detector)
        frame = np.ones((8, 8, 3), dtype=np.uint8)
        pipeline.step(
            {
                "frame": frame,
                "media_time": 0.125,
                "capture_monotonic": 100,
                "monotonic": 100,
                "pose_timestamp": 0.125,
            }
        )
        self.assertEqual(detector.detect.call_args.args[1], 125)

    def test_rtsp_timestamp_source_uses_media_time_for_file_mode(self) -> None:
        detector = mock.Mock()
        detector.detect.return_value = None
        pipeline = VisionPipeline(pose_landmarker=detector)
        capture = mock.Mock()
        capture.get.return_value = 125
        capture.read.return_value = (True, np.ones((8, 8, 3), dtype=np.uint8))
        clock = mock.Mock(side_effect=[100.0, 100.1])
        source = RtspSource("rtsp://test", input_mode="file", clock=clock)
        with mock.patch("cv2.VideoCapture", return_value=capture):
            frames = source.frames()
            self.addCleanup(frames.close)
            info = next(frames)
        self.assertEqual(info["media_time"], 0.125)
        self.assertEqual(info["monotonic"], 100.1)
        self.assertEqual(info["pose_timestamp"], 0.125)
        pipeline.step(info)
        self.assertEqual(detector.detect.call_args.args[1], 125)


class ConfigCacheTests(unittest.TestCase):
    def test_cache_freshness_boundary(self) -> None:
        cache = ConfigCache(poll_interval=2.0, stale_after=6.0)
        self.assertIsNone(cache.config)
        self.assertIsNone(cache.adopted_version)
        self.assertFalse(cache.is_fresh(0.0))
        self.assertIsNone(cache.seconds_since_refresh(0.0))

        config = cache.adopt(payload(1), now=100.0)
        self.assertEqual(config.config_version, 1)
        self.assertEqual(cache.adopted_version, 1)
        self.assertTrue(cache.is_fresh(106.0))
        self.assertFalse(cache.is_fresh(106.001))
        self.assertAlmostEqual(cache.seconds_since_refresh(103.0), 3.0)

    def test_sqlite_arming_flag_only_accepts_binary_integers(self) -> None:
        cache = ConfigCache()
        for value in (0, 1):
            data = {**payload(1), "is_armed": value}
            self.assertIs(cache.adopt(data, now=1).is_armed, bool(value))
            self.assertIs(type(data["is_armed"]), int)
        for invalid in (2, -1, "0", 1.0, None):
            with self.assertRaises(ValueError):
                cache.adopt({**payload(1), "is_armed": invalid}, now=2)
        self.assertEqual(cache.last_ok, 1)

    def test_invalid_adopt_keeps_old_config_and_refresh_time(self) -> None:
        cache = ConfigCache(stale_after=6.0)
        cache.adopt(payload(1), now=100.0)
        with self.assertRaises(ValueError):
            cache.adopt(
                {"is_armed": True, "enter_thresh": 0.6, "exit_thresh": 0.7},
                now=105.0,
            )
        self.assertEqual(cache.adopted_version, 1)
        self.assertEqual(cache.last_ok, 100.0)
        self.assertTrue(cache.is_fresh(105.0))

    def test_poll_with_fetcher_success_and_failure(self) -> None:
        cache = ConfigCache()
        config, changed = poll_with_fetcher(cache, lambda: payload(1), 10.0)
        assert config is not None
        self.assertEqual(config.config_version, 1)
        self.assertTrue(changed)

        config, changed = poll_with_fetcher(cache, lambda: payload(1), 12.0)
        assert config is not None
        self.assertFalse(changed)
        self.assertEqual(cache.last_ok, 12.0)

        config, changed = poll_with_fetcher(cache, lambda: payload(2), 14.0)
        assert config is not None
        self.assertEqual(config.config_version, 2)
        self.assertTrue(changed)

        def failing() -> dict[str, object]:
            raise RuntimeError("network down")

        config, changed = poll_with_fetcher(cache, failing, 20.0)
        self.assertIsNone(config)
        self.assertFalse(changed)
        self.assertEqual(cache.adopted_version, 2)
        self.assertEqual(cache.last_ok, 14.0)

    def test_poll_config_reads_local_json_and_handles_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(payload(3)), encoding="utf-8")
            cache = ConfigCache()
            config, changed = poll_config(cache, path.as_uri(), 5.0, timeout=0.1)
            assert config is not None
            self.assertEqual(config.config_version, 3)
            self.assertTrue(changed)
            self.assertEqual(
                fetch_config(path.as_uri(), timeout=0.1)["config_version"], 3
            )

            missing = Path(directory) / "missing.json"
            config, changed = poll_config(cache, missing.as_uri(), 7.0, timeout=0.1)
            self.assertIsNone(config)
            self.assertFalse(changed)
            self.assertEqual(cache.last_ok, 5.0)


class SnapshotTests(unittest.TestCase):
    def test_snapshot_key_utc_date_and_validation(self) -> None:
        event_id = "550e8400-e29b-41d4-a716-446655440000"
        stamp = datetime(2026, 12, 28, 1, 0, tzinfo=UTC).astimezone(UTC)
        self.assertEqual(
            snapshot_key("cam01", stamp, event_id),
            f"cam01/20261228/{event_id}.jpg",
        )
        aware = datetime(2026, 12, 28, 1, 0, tzinfo=timezone(timedelta(hours=8)))
        self.assertEqual(
            snapshot_key("cam01", aware, event_id),
            f"cam01/20261227/{event_id}.jpg",
        )
        for device in ("", "../cam", "a/b", "a\\b", ".hidden"):
            with self.assertRaises(ValueError):
                snapshot_key(device, stamp, event_id)
        for event in ("", "..", "a/b", "a\\b", "bad id", "x" * 129):
            with self.assertRaises(ValueError):
                snapshot_key("cam01", stamp, event)

    def test_write_and_resolve_snapshot(self) -> None:
        event_id = "550e8400-e29b-41d4-a716-446655440000"
        stamp = datetime(2026, 12, 28, tzinfo=UTC)
        key = snapshot_key("cam01", stamp, event_id)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "snapshots"
            returned = write_snapshot(root, key, b"\xff\xd8jpeg")
            self.assertEqual(returned, key)
            target = root / key
            self.assertEqual(target.read_bytes(), b"\xff\xd8jpeg")
            self.assertEqual(resolve_snapshot_path(root, key), target.resolve())
            self.assertEqual(
                [p.name for p in target.parent.iterdir() if p.name.startswith(".tmp-")],
                [],
            )

            with self.assertRaises(ValueError):
                write_snapshot(root, key, b"")
            for bad_key in (
                "../escape.jpg",
                "/absolute.jpg",
                "C:/drive.jpg",
                "a\\b.jpg",
                "cam01//x.jpg",
                "cam01/20261228/../x.jpg",
                "cam01/20261228/",
                "",
            ):
                with self.assertRaises(ValueError):
                    write_snapshot(root, bad_key, b"x")
                with self.assertRaises(ValueError):
                    resolve_snapshot_path(root, bad_key)

    def test_write_snapshot_cleans_temp_file_on_replace_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key = "cam01/20261228/event-1.jpg"
            with mock.patch.object(
                snapshot_module.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    write_snapshot(root, key, b"jpeg")
            parent = root / "cam01" / "20261228"
            self.assertEqual(
                [p.name for p in parent.iterdir() if p.name.startswith(".tmp-")], []
            )
            self.assertFalse((root / key).exists())

    def test_resolve_rejects_escaping_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "root"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            link = root / "link"
            try:
                os.symlink(outside, link, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation not permitted")
            with self.assertRaises(ValueError):
                resolve_snapshot_path(root, "link/event.jpg")
            with self.assertRaises(ValueError):
                write_snapshot(root, "link/event.jpg", b"jpeg")
            self.assertFalse((outside / "event.jpg").exists())


if __name__ == "__main__":
    unittest.main()
