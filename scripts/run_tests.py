"""Execute a declared test manifest and archive results with one run_id."""

from __future__ import annotations

import argparse
import json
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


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


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"测试清单不是有效 JSON: {path}: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("tests"), list):
        raise SystemExit("测试清单必须是对象并包含 tests 数组")
    if not value["tests"]:
        raise SystemExit("测试清单 tests 不能为空")
    return value


def normalize_command(command: Any) -> list[str]:
    if not isinstance(command, list) or not command:
        raise ValueError("command must be a non-empty array")
    normalized = [str(part) for part in command]
    if normalized[0] in {"{python}", "python", "python3"}:
        normalized[0] = sys.executable
    return normalized


def safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value
    )


def case_metadata(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "category": case.get("category", "unspecified"),
        "preconditions": case.get("preconditions", []),
        "owner": case.get("owner"),
        "reviewer": case.get("reviewer"),
        "evidence_path": case.get("evidence_path"),
        "next_step": case.get("next_step"),
        "powershell_command": case.get("powershell_command"),
    }


def overall_status(results: list[dict[str, Any]]) -> str:
    if any(item.get("result") == "FAIL" for item in results):
        return "FAIL"
    if any(item.get("result") == "SKIP" for item in results):
        return "SKIP"
    return "PASS"


def run_case(
    case: dict[str, Any],
    *,
    index: int,
    output_dir: Path,
    commands_dir: Path,
    base_cwd: Path,
    default_timeout_sec: float,
    stage: str,
    trace: TraceLogger,
    environment: dict[str, str | None],
    skip_reason: str | None = None,
) -> dict[str, Any]:
    test_id = str(case.get("test_id") or f"test-{index:03d}")
    metadata = case_metadata(case)
    if skip_reason is None:
        command = normalize_command(case.get("command"))
    else:
        try:
            command = normalize_command(case.get("command"))
        except (TypeError, ValueError):
            command = case.get("command")
        metadata["next_step"] = metadata["next_step"] or "补齐前置条件后重新执行"
    relative_cwd = Path(str(case.get("cwd", ".")))
    cwd = (
        (base_cwd / relative_cwd).resolve()
        if not relative_cwd.is_absolute()
        else relative_cwd.resolve()
    )
    try:
        expected_returncode = int(case.get("expected_returncode", 0))
    except (TypeError, ValueError):
        if skip_reason is None:
            raise
        expected_returncode = 0
    try:
        timeout_sec = float(case.get("timeout_sec", default_timeout_sec))
    except (TypeError, ValueError):
        if skip_reason is None:
            raise
        timeout_sec = default_timeout_sec
    if timeout_sec <= 0:
        raise ValueError(f"{test_id}: timeout_sec must be greater than zero")
    shell_name = f"{platform.system()} subprocess(shell=False)"
    command_text = shlex.join(command) if isinstance(command, list) else None
    if metadata["powershell_command"] is None and isinstance(command, list):
        metadata["powershell_command"] = subprocess.list2cmdline(command)
    command_record = {
        "test_id": test_id,
        "name": case.get("name", test_id),
        "command": command,
        "command_text": command_text,
        "cwd": str(cwd),
        "shell": shell_name,
        "timeout_sec": timeout_sec,
        "expected_returncode": expected_returncode,
        "environment": environment,
        "enabled": skip_reason is None,
        **metadata,
    }
    file_id = safe_filename(test_id) or f"test-{index:03d}"
    command_path = commands_dir / f"{index:03d}-{file_id}.json"
    write_json(command_path, command_record)
    trace.emit(
        "test_start",
        stage=stage,
        test_id=test_id,
        expected={
            "returncode": expected_returncode,
            "timed_out": False,
            "enabled": skip_reason is None,
        },
        data=command_record,
    )

    started = time.perf_counter()
    stdout = ""
    stderr = ""
    returncode: int | None = None
    timed_out = False
    reason: str | None = None
    if skip_reason is None:
        try:
            completed = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
                check=False,
            )
            stdout, stderr, returncode = (
                completed.stdout,
                completed.stderr,
                completed.returncode,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else exc.stdout or ""
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else exc.stderr or ""
            )
            reason = f"timeout after {timeout_sec:g}s"
        except OSError as exc:
            stderr = str(exc)
            reason = f"command failed to start: {exc}"
    else:
        reason = skip_reason
    duration_ms = round((time.perf_counter() - started) * 1000, 3)
    stdout_path = output_dir / f"{index:03d}-{file_id}.stdout.log"
    stderr_path = output_dir / f"{index:03d}-{file_id}.stderr.log"
    stdout_path.write_text(stdout, encoding="utf-8")
    stderr_path.write_text(stderr, encoding="utf-8")
    passed = returncode == expected_returncode and not timed_out and reason is None
    result_status = (
        "SKIP" if skip_reason is not None else ("PASS" if passed else "FAIL")
    )
    if result_status == "FAIL" and reason is None:
        reason = f"expected returncode {expected_returncode}, got {returncode}"
    result = {
        "schema_version": "1.0",
        "test_id": test_id,
        "name": case.get("name", test_id),
        "command": command,
        "cwd": str(cwd),
        "shell": shell_name,
        "timeout_sec": timeout_sec,
        "environment": environment,
        "enabled": skip_reason is None,
        **metadata,
        "expected": {"returncode": expected_returncode, "timed_out": False},
        "actual": {
            "returncode": returncode,
            "timed_out": timed_out,
            "duration_ms": duration_ms,
            "enabled": skip_reason is None,
        },
        "result": result_status,
        "reason": reason,
        "stdout_path": stdout_path.name,
        "stderr_path": stderr_path.name,
        "command_path": str(command_path.relative_to(output_dir.parent)).replace(
            "\\", "/"
        ),
    }
    trace.emit(
        "test_end",
        stage=stage,
        level=(
            "INFO"
            if result_status == "PASS"
            else "WARNING"
            if result_status == "SKIP"
            else "ERROR"
        ),
        test_id=test_id,
        expected={**result["expected"], "enabled": skip_reason is None},
        actual=result["actual"],
        result=result_status,
        reason=reason,
        phase_times={"command": duration_ms},
        data=result,
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute a JSON test manifest and save evidence"
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("tests/test_manifest.json")
    )
    parser.add_argument("--stage", choices=STAGES, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="run root for artifacts"
    )
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--timeout-sec", type=float, default=300)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout_sec <= 0:
        raise SystemExit("--timeout-sec 必须大于 0")
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    stage = args.stage or str(manifest.get("stage", "M0"))
    if stage not in STAGES:
        raise SystemExit(f"stage 必须是 {', '.join(STAGES)}")
    run_id = args.run_id or new_run_id("test")
    run_root = args.output_dir or Path("artifacts") / run_id
    test_dir = run_root / "tests"
    commands_dir = test_dir / "commands"
    trace_path = run_root / "tracelog" / "events.jsonl"
    test_dir.mkdir(parents=True, exist_ok=True)
    commands_dir.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    base_cwd = args.cwd.resolve()
    environment = collect_environment(base_cwd)
    started_at = utc_now()
    results: list[dict[str, Any]] = []

    with TraceLogger(
        trace_path,
        run_id=run_id,
        component="test-runner",
        default_stage=stage,
        default_test_id="test-suite",
    ) as trace:
        trace.emit(
            "test_run_start",
            stage=stage,
            test_id="test-suite",
            expected={"tests": len(manifest["tests"])},
            data={
                "manifest": str(manifest_path),
                "base_cwd": str(base_cwd),
                "environment": environment,
            },
        )
        for index, case in enumerate(manifest["tests"], start=1):
            if not isinstance(case, dict):
                raise SystemExit(f"tests[{index - 1}] 必须是对象")
            skip_reason = None
            if case.get("enabled", True) is False:
                skip_reason = str(
                    case.get("skip_reason")
                    or case.get("reason")
                    or "disabled by manifest"
                )
            try:
                results.append(
                    run_case(
                        case,
                        index=index,
                        output_dir=test_dir,
                        commands_dir=commands_dir,
                        base_cwd=base_cwd,
                        default_timeout_sec=args.timeout_sec,
                        stage=stage,
                        trace=trace,
                        environment=environment,
                        skip_reason=skip_reason,
                    )
                )
            except (TypeError, ValueError) as exc:
                test_id = str(case.get("test_id", f"test-{index:03d}"))
                result = {
                    "schema_version": "1.0",
                    "test_id": test_id,
                    "name": case.get("name", test_id),
                    "command": case.get("command"),
                    "cwd": str(case.get("cwd", base_cwd)),
                    "shell": f"{platform.system()} subprocess(shell=False)",
                    "environment": environment,
                    **case_metadata(case),
                    "enabled": skip_reason is None,
                    "expected": {"valid_manifest_case": True},
                    "actual": {"valid_manifest_case": False},
                    "result": "FAIL",
                    "reason": str(exc),
                }
                results.append(result)
                trace.emit(
                    "test_end",
                    stage=stage,
                    level="ERROR",
                    test_id=test_id,
                    expected={"valid_manifest_case": True},
                    actual={"valid_manifest_case": False},
                    result="FAIL",
                    reason=str(exc),
                    data=result,
                )
        passed = sum(item.get("result") == "PASS" for item in results)
        skipped = sum(item.get("result") == "SKIP" for item in results)
        failed = sum(item.get("result") == "FAIL" for item in results)
        status = overall_status(results)
        counts = {"passed": passed, "failed": failed, "skipped": skipped}
        trace.emit(
            "test_run_end",
            stage=stage,
            test_id="test-suite",
            level="INFO"
            if status == "PASS"
            else "WARNING"
            if status == "SKIP"
            else "ERROR",
            expected={"failed": 0, "skipped": 0},
            actual=counts,
            result=status,
            reason=(
                None
                if status == "PASS"
                else "one or more tests skipped"
                if status == "SKIP"
                else "one or more tests failed"
            ),
            data={"status": status, **counts},
        )

    finished_at = utc_now()
    for result in results:
        result["run_id"] = run_id
        result["stage"] = stage
    result_lines = "".join(
        json.dumps(item, ensure_ascii=False) + "\n" for item in results
    )
    (test_dir / "results.jsonl").write_text(result_lines, encoding="utf-8")
    output_manifest = dict(manifest)
    output_manifest["run"] = {
        "run_id": run_id,
        "stage": stage,
        "started_at": started_at,
        "finished_at": finished_at,
        "base_cwd": str(base_cwd),
        "environment": environment,
    }
    output_manifest["results_path"] = "tests/results.jsonl"
    output_manifest["trace_log"] = "tracelog/events.jsonl"
    output_manifest["status"] = status
    output_manifest["counts"] = counts
    write_json(test_dir / "test_manifest.json", output_manifest)
    summary = {
        "schema_version": "1.0",
        "run_id": run_id,
        "stage": stage,
        "manifest": str(manifest_path),
        "started_at": started_at,
        "finished_at": finished_at,
        "total": len(results),
        "status": status,
        **counts,
        "results_path": "tests/results.jsonl",
        "trace_log": "tracelog/events.jsonl",
        "environment": environment,
    }
    write_json(test_dir / "summary.json", summary)
    print(f"run_id={run_id} summary={test_dir / 'summary.json'}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
