# ruff: noqa: E402
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src import snapshot as snapshot_module  # noqa: E402
from src.config_client import (  # noqa: E402
    ConfigCache,
    fetch_config,
    poll_config,
    poll_with_fetcher,
)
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
        stamp = datetime(2026, 12, 28, 1, 0, tzinfo=timezone.utc).astimezone(
            timezone.utc
        )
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
        stamp = datetime(2026, 12, 28, tzinfo=timezone.utc)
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
