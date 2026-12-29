from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.input_manifest import file_entry, validate_manifest
from scripts.input_manifest import main as manifest_main
from scripts.push_video import build_ffmpeg_command
from scripts.push_video import main as push_main

ROOT = Path(__file__).resolve().parents[1]


class PushVideoTests(unittest.TestCase):
    def test_file_loop_default(self) -> None:
        command = build_ffmpeg_command(
            ffmpeg="ffmpeg", url="rtsp://127.0.0.1:8554/live", file="a.mp4"
        )
        self.assertIn("-stream_loop", command)
        self.assertEqual(command[command.index("-stream_loop") + 1], "-1")
        self.assertIn("libx264", command)
        self.assertIn("yuv420p", command)
        self.assertIn("-an", command)
        self.assertEqual(command[command.index("-rtsp_transport") + 1], "tcp")

    def test_file_once_has_no_loop(self) -> None:
        command = build_ffmpeg_command(
            ffmpeg="ffmpeg",
            url="rtsp://127.0.0.1:8554/live",
            file="a.mp4",
            once=True,
        )
        self.assertNotIn("-stream_loop", command)

    def test_camera_dshow(self) -> None:
        command = build_ffmpeg_command(
            ffmpeg="ffmpeg",
            url="rtsp://127.0.0.1:8554/live",
            camera="Integrated Camera",
        )
        self.assertIn("dshow", command)
        self.assertIn("video=Integrated Camera", command)

    def test_segments_build_once_each(self) -> None:
        commands = build_ffmpeg_command(
            ffmpeg="ffmpeg",
            url="rtsp://127.0.0.1:8554/live",
            segments=["a.mp4", "b.mp4"],
        )
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertNotIn("-stream_loop", command)
        self.assertIn("a.mp4", " ".join(commands[0]))
        self.assertIn("b.mp4", " ".join(commands[1]))

    def test_source_mutual_exclusion(self) -> None:
        with self.assertRaises(ValueError):
            build_ffmpeg_command(
                ffmpeg="ffmpeg", url="rtsp://x", file="a.mp4", segments=["b.mp4"]
            )
        with self.assertRaises(ValueError):
            build_ffmpeg_command(ffmpeg="ffmpeg", url="rtsp://x")
        with self.assertRaises(SystemExit):
            push_main(["--file", "a.mp4", "--segments", "segments.json"])


class InputManifestTests(unittest.TestCase):
    def _entry(self, video: Path, **overrides):
        values = dict(
            source="self-recorded",
            license="CC-BY-4.0",
            consent_ref="consent-001",
            recorded_on="2026-12-29",
            delete_by="2027-12-29",
            participant_group="group-a",
            recording_id="rec-001",
            scene="normal-walk",
            camera="cam01",
            start_sec=0,
            end_sec=10,
            action="normal",
            region=None,
            near=False,
            expected_alarm_level="NONE",
        )
        values.update(overrides)
        return file_entry(video, **values)

    def test_entry_and_validate_ok(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            video.write_bytes(b"fake video bytes")
            entry = self._entry(video)
            self.assertEqual(entry["size_bytes"], len(b"fake video bytes"))
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertEqual(validate_manifest([entry]), [])

    def test_entry_rejects_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            video.write_bytes(b"x")
            for overrides in (
                {"action": "unknown"},
                {"recorded_on": "2026/12/29"},
                {"delete_by": "2026-01-01"},
                {"start_sec": 10, "end_sec": 10},
                {"license": ""},
                {"consent_ref": " "},
                {"expected_alarm_level": "LOW"},
            ):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    self._entry(video, **overrides)

    def test_validate_reports_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            video.write_bytes(b"x")
            entry = self._entry(video)
            bad = dict(entry)
            bad["sha256"] = "abc"
            bad["size_bytes"] = 0
            bad["near"] = "false"
            bad["region"] = []
            bad["delete_by"] = "2026-01-01"
            bad["expected_alarm_level"] = "LOW"
            errors = validate_manifest([bad, entry])
            self.assertGreaterEqual(len(errors), 6)
            self.assertTrue(any("重复 path" in error for error in errors))

    def test_cli_build_and_validate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            video.write_bytes(b"fake video bytes")
            manifest_path = root / "inputs" / "manifest.json"
            args = [
                "build",
                "--video",
                str(video),
                "--output",
                str(manifest_path),
                "--source",
                "self-recorded",
                "--license",
                "CC-BY-4.0",
                "--consent-ref",
                "consent-001",
                "--recorded-on",
                "2026-12-29",
                "--delete-by",
                "2027-12-29",
                "--participant-group",
                "group-a",
                "--recording-id",
                "rec-001",
                "--scene",
                "normal-walk",
                "--camera",
                "cam01",
                "--start-sec",
                "0",
                "--end-sec",
                "10",
                "--action",
                "normal",
                "--near",
                "false",
                "--expected-alarm-level",
                "NONE",
            ]
            self.assertEqual(manifest_main(args), 0)
            self.assertEqual(
                manifest_main(["validate", "--manifest", str(manifest_path)]), 0
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "1.0")
            self.assertEqual(len(manifest["entries"]), 1)
            self.assertIs(manifest["entries"][0]["near"], False)

            manifest["entries"][0]["sha256"] = "bad"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                manifest_main(["validate", "--manifest", str(manifest_path)]), 1
            )


class FrozenMatrixTests(unittest.TestCase):
    def test_frozen_matrix_schema(self) -> None:
        matrix = json.loads(
            (ROOT / "benchmarks" / "frozen_matrix.json").read_text(encoding="utf-8")
        )
        self.assertEqual(matrix["schema_version"], "1.0")
        self.assertEqual(matrix["frozen_on"], "2026-12-29")
        self.assertEqual(matrix["owner"], "A")
        required = {
            "case_id",
            "stage",
            "owner",
            "requirement",
            "input_hash",
            "config_version",
            "model_version",
            "target",
            "measured",
            "denominator",
            "provider",
            "status",
            "exception",
            "retest",
        }
        expected_ids = {
            "M1-RTSP-DUAL-READ",
            "M2-POSE-EXPORT",
            "M2-DEPTH-CALIB",
            "M3-STATE-MACHINE",
            "M6-RESOURCE-30MIN",
            "M6-ABLATION",
        }
        cases = matrix["cases"]
        self.assertEqual({case["case_id"] for case in cases}, expected_ids)
        for case in cases:
            with self.subTest(case=case["case_id"]):
                self.assertTrue(required.issubset(case))
                self.assertIn(case["status"], {"pending", "N/A", "PASS", "FAIL"})
                if case["status"] == "pending":
                    self.assertIsNone(case["measured"])


if __name__ == "__main__":
    unittest.main()
