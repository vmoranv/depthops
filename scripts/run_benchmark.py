"""Run a repeatable command and write benchmark, test, and trace artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tracelog import TraceLogger, new_run_id


STAGES = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[index], 3)


def as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def collect_environment(cwd: Path) -> dict[str, str | None]:
    environment: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "git_commit": None,
    }
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return environment
    if revision.returncode == 0:
        environment["git_commit"] = revision.stdout.strip() or None
    return environment


def load_metadata(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    source = value
    candidate = Path(value)
    if candidate.is_file():
        source = candidate.read_text(encoding="utf-8")
    try:
        metadata = json.loads(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"--metadata-json 必须是 JSON 对象或可读文件: {exc}") from exc
    if not isinstance(metadata, dict):
        raise SystemExit("--metadata-json 必须解析为 JSON 对象")
    return metadata


def run_sample(
    command: list[str],
    *,
    sample_index: int,
    output_dir: Path,
    cwd: Path,
    timeout_sec: float,
    stage: str,
    test_id: str,
    trace: TraceLogger,
) -> dict[str, Any]:
    trace.emit(
        "command_start",
        stage=stage,
        test_id=test_id,
        expected={"returncode": 0, "timed_out": False},
        data={"sample": sample_index, "command": command, "cwd": str(cwd)},
    )
    started = time.perf_counter()
    stdout = ""
    stderr = ""
    returncode: int | None = None
    timed_out = False
    error: str | None = None
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        stdout, stderr, returncode = result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = as_text(exc.stdout)
        stderr = as_text(exc.stderr)
        error = f"timeout after {timeout_sec:g}s"
    except OSError as exc:
        error = f"command failed to start: {exc}"
        stderr = str(exc)
    duration_ms = round((time.perf_counter() - started) * 1000, 3)
    stdout_path = output_dir / f"sample-{sample_index:03d}.stdout.log"
    stderr_path = output_dir / f"sample-{sample_index:03d}.stderr.log"
    write_text(stdout_path, stdout)
    write_text(stderr_path, stderr)
    passed = returncode == 0 and not timed_out and error is None
    sample = {
        "sample": sample_index,
        "duration_ms": duration_ms,
        "returncode": returncode,
        "timed_out": timed_out,
        "status": "PASS" if passed else "FAIL",
        "reason": None if passed else error or f"returncode={returncode}",
        "stdout_path": stdout_path.name,
        "stderr_path": stderr_path.name,
    }
    trace.emit(
        "command_end",
        stage=stage,
        level="INFO" if passed else "ERROR",
        test_id=test_id,
        expected={"returncode": 0, "timed_out": False},
        actual={
            "returncode": returncode,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
        },
        result="PASS" if passed else "FAIL",
        reason=sample["reason"],
        phase_times={"command": duration_ms},
        data=sample,
    )
    return sample


def write_results_csv(path: Path, samples: list[dict[str, Any]]) -> None:
    fields = (
        "sample",
        "duration_ms",
        "returncode",
        "timed_out",
        "status",
        "reason",
        "stdout_path",
        "stderr_path",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: sample.get(field) for field in fields} for sample in samples
        )


def write_summary_markdown(path: Path, result: dict[str, Any]) -> None:
    summary = result["summary"]
    lines = [
        "# Benchmark Summary",
        "",
        f"- run_id: {result['run_id']}",
        f"- stage: {result['stage']}",
        f"- name: {result['name']}",
        f"- command: {shlex.join(result['command'])}",
        f"- metadata: {json.dumps(result.get('metadata', {}), ensure_ascii=False, sort_keys=True)}",
        f"- repeat: {result['repeat']}",
        f"- successful: {summary['successful']}",
        f"- failed: {summary['failed']}",
        f"- mean_duration_ms: {summary['mean_duration_ms']}",
        f"- p50_duration_ms: {summary['p50_duration_ms']}",
        f"- p95_duration_ms: {summary['p95_duration_ms']}",
        "",
        "| Sample | Duration (ms) | Return code | Timed out | Status | Reason |",
        "| ---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for sample in result["samples"]:
        lines.append(
            "| {sample} | {duration_ms} | {returncode} | {timed_out} | {status} | {reason} |".format(
                **sample
            )
        )
    write_text(path, "\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a command repeatedly and save benchmark artifacts"
    )
    parser.add_argument("--name", default="command")
    parser.add_argument("--stage", choices=STAGES, default="M0")
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="run root for artifacts; defaults to artifacts/<run_id>",
    )
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=300)
    parser.add_argument(
        "--metadata-json",
        default=None,
        help="benchmark metadata as a JSON object or path, including input_hash, target, measured, provider, and retest",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise SystemExit("请在 -- 后提供待测命令")
    if args.repeat < 1:
        raise SystemExit("--repeat 必须大于等于 1")
    if args.timeout_sec <= 0:
        raise SystemExit("--timeout-sec 必须大于 0")

    run_id = args.run_id or new_run_id("bench")
    run_root = args.output_dir or Path("artifacts") / run_id
    benchmark_dir = run_root / "benchmarks"
    trace_path = run_root / "tracelog" / "events.jsonl"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    started_at = utc_now()
    test_id = f"benchmark:{args.name}"
    resolved_cwd = args.cwd.resolve()
    environment = collect_environment(resolved_cwd)
    metadata = load_metadata(args.metadata_json)

    with TraceLogger(
        trace_path,
        run_id=run_id,
        component="benchmark",
        default_stage=args.stage,
        default_test_id=test_id,
    ) as trace:
        trace.emit(
            "benchmark_start",
            stage=args.stage,
            test_id=test_id,
            expected={"repeat": args.repeat, "returncode": 0},
            data={
                "name": args.name,
                "command": command,
                "cwd": str(resolved_cwd),
                "repeat": args.repeat,
                "environment": environment,
                "metadata": metadata,
            },
        )
        for sample_index in range(1, args.repeat + 1):
            samples.append(
                run_sample(
                    command,
                    sample_index=sample_index,
                    output_dir=benchmark_dir,
                    cwd=resolved_cwd,
                    timeout_sec=args.timeout_sec,
                    stage=args.stage,
                    test_id=test_id,
                    trace=trace,
                )
            )
        successful = sum(sample["status"] == "PASS" for sample in samples)
        trace.emit(
            "benchmark_end",
            stage=args.stage,
            test_id=test_id,
            level="INFO" if successful == len(samples) else "ERROR",
            expected={"successful": len(samples)},
            actual={"successful": successful, "failed": len(samples) - successful},
            result="PASS" if successful == len(samples) else "FAIL",
            reason=None if successful == len(samples) else "one or more samples failed",
            data={"name": args.name, "samples": len(samples), "metadata": metadata},
        )

    durations = [
        sample["duration_ms"] for sample in samples if sample["status"] == "PASS"
    ]
    successful = len(durations)
    summary = {
        "successful": successful,
        "failed": len(samples) - successful,
        "mean_duration_ms": round(sum(durations) / len(durations), 3)
        if durations
        else None,
        "p50_duration_ms": percentile(durations, 0.50),
        "p95_duration_ms": percentile(durations, 0.95),
    }
    result = {
        "schema_version": "1.0",
        "run_id": run_id,
        "stage": args.stage,
        "name": args.name,
        "command": command,
        "repeat": args.repeat,
        "started_at": started_at,
        "finished_at": utc_now(),
        "cwd": str(resolved_cwd),
        "environment": environment,
        "metadata": metadata,
        "timeout_sec": args.timeout_sec,
        "samples": samples,
        "summary": summary,
        "trace_log": "tracelog/events.jsonl",
    }
    manifest = {
        "schema_version": "1.0",
        "run_id": run_id,
        "stage": args.stage,
        "name": args.name,
        "command": command,
        "cwd": str(resolved_cwd),
        "environment": environment,
        "metadata": metadata,
        "repeat": args.repeat,
        "timeout_sec": args.timeout_sec,
        "started_at": started_at,
        "finished_at": result["finished_at"],
        "trace_log": "tracelog/events.jsonl",
        "results_csv": "benchmarks/results.csv",
        "summary_markdown": "benchmarks/summary.md",
        "status": "PASS" if summary["failed"] == 0 else "FAIL",
    }
    write_json(benchmark_dir / "benchmark_manifest.json", manifest)
    write_json(benchmark_dir / "summary.json", result)
    write_results_csv(benchmark_dir / "results.csv", samples)
    write_summary_markdown(benchmark_dir / "summary.md", result)
    summary_path = benchmark_dir / "summary.json"
    print(f"run_id={run_id} summary={summary_path}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
