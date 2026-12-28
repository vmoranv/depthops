from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.tracelog import TraceLogger, validate_trace_log


class TraceLogTests(unittest.TestCase):
    def test_trace_records_are_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            with TraceLogger(
                path, run_id="run-test", component="unit", default_stage="M0"
            ) as trace:
                trace.emit("check_passed", data={"count": 1}, event_id="event-1")

            self.assertEqual(validate_trace_log(path), [])
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(records[0]["run_id"], "run-test")
            self.assertEqual(records[-1]["event"], "run_end")

    def test_validator_rejects_mixed_run_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            record = {
                "schema_version": "1.0",
                "timestamp": "2026-12-28T00:00:00Z",
                "run_id": "run-a",
                "component": "unit",
                "stage": "M0",
                "event": "one",
                "level": "INFO",
            }
            path.write_text(
                json.dumps(record)
                + "\n"
                + json.dumps({**record, "run_id": "run-b"})
                + "\n",
                encoding="utf-8",
            )
            errors = validate_trace_log(path)
            self.assertTrue(any("run_id changed" in error for error in errors))
