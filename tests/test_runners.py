from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.run_benchmark import main as run_benchmark
from scripts.run_tests import main as run_tests
from scripts.tracelog import validate_trace_log


class RunnerTests(unittest.TestCase):
    def test_benchmark_writes_required_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory) / "run"
            returncode = run_benchmark(
                [
                    "--name",
                    "unit",
                    "--stage",
                    "M0",
                    "--run-id",
                    "runner-test",
                    "--output-dir",
                    str(run_root),
                    "--repeat",
                    "2",
                    "--metadata-json",
                    json.dumps(
                        {
                            "input_hash": "sha256:test",
                            "config_version": 3,
                            "model_version": "stub-v1",
                            "target": {"p95_ms": 100},
                            "measured": {"p95_ms": 1},
                            "denominator": 2,
                            "provider": "CPUExecutionProvider",
                            "exception": None,
                            "retest": {"required": False},
                        }
                    ),
                    "--",
                    sys.executable,
                    "-c",
                    "print(1)",
                ]
            )

            self.assertEqual(returncode, 0)
            expected_paths = (
                run_root / "benchmarks" / "benchmark_manifest.json",
                run_root / "benchmarks" / "results.csv",
                run_root / "benchmarks" / "summary.md",
                run_root / "tracelog" / "events.jsonl",
            )
            self.assertTrue(all(path.is_file() for path in expected_paths))
            self.assertEqual(validate_trace_log(expected_paths[-1]), [])
            manifest = json.loads(expected_paths[0].read_text(encoding="utf-8"))
            self.assertEqual(manifest["run_id"], "runner-test")
            self.assertEqual(manifest["status"], "PASS")
            self.assertEqual(manifest["metadata"]["input_hash"], "sha256:test")
            self.assertIn("python", manifest["environment"])

    def test_test_runner_records_disabled_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "stage": "M0",
                        "tests": [
                            {
                                "test_id": "disabled-case",
                                "enabled": False,
                                "skip_reason": "fixture unavailable",
                                "owner": "A",
                                "reviewer": "B",
                                "command": [
                                    sys.executable,
                                    "-c",
                                    "raise SystemExit(99)",
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            run_root = root / "run"

            returncode = run_tests(
                [
                    "--manifest",
                    str(manifest_path),
                    "--run-id",
                    "skip-test",
                    "--output-dir",
                    str(run_root),
                ]
            )

            self.assertEqual(returncode, 1)
            results = [
                json.loads(line)
                for line in (run_root / "tests" / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(results[0]["result"], "SKIP")
            self.assertEqual(results[0]["reason"], "fixture unavailable")
            summary = json.loads(
                (run_root / "tests" / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(summary["status"], "SKIP")
            self.assertEqual(summary["skipped"], 1)
