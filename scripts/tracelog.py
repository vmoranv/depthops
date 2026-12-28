"""Write and validate structured JSONL trace records."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
REQUIRED_FIELDS = (
    "schema_version",
    "timestamp",
    "run_id",
    "component",
    "stage",
    "event",
    "level",
    "test_id",
    "frame_id",
    "event_id",
    "config_version",
    "model_version",
    "expected",
    "actual",
    "result",
    "reason",
    "phase_times",
)
LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def new_run_id(prefix: str = "run") -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{timestamp}-{uuid.uuid4().hex[:8]}"


class TraceLogger:
    """Append one validated trace record per line."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        component: str,
        default_stage: str = "unknown",
        default_test_id: str = "manual",
    ) -> None:
        if not run_id.strip():
            raise ValueError("run_id must not be empty")
        if not component.strip():
            raise ValueError("component must not be empty")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.component = component
        self.default_stage = default_stage.strip() or "unknown"
        self.default_test_id = default_test_id.strip() or "manual"
        self._closed = False

    def emit(
        self,
        event: str,
        *,
        stage: str | None = None,
        level: str = "INFO",
        data: Mapping[str, Any] | None = None,
        device_id: str | None = None,
        frame_id: str | int | None = None,
        event_id: str | None = None,
        test_id: str | None = None,
        config_version: int | str | None = None,
        model_version: str | None = None,
        expected: Any = None,
        actual: Any = None,
        result: str | None = None,
        reason: str | None = None,
        phase_times: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("trace logger is closed")
        if not event.strip():
            raise ValueError("event must not be empty")
        if level not in LEVELS:
            raise ValueError(f"unsupported trace level: {level}")
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": utc_now(),
            "run_id": self.run_id,
            "component": self.component,
            "stage": self.default_stage if stage is None else stage,
            "event": event,
            "level": level,
            "test_id": test_id or self.default_test_id,
            "frame_id": str(frame_id) if frame_id is not None else None,
            "event_id": event_id,
            "config_version": config_version,
            "model_version": model_version,
            "expected": expected,
            "actual": actual,
            "result": result,
            "reason": reason,
            "phase_times": {
                "input": None,
                "inference": None,
                "mqtt": None,
                "sqlite": None,
                "ws": None,
                "feedback": None,
                **(dict(phase_times) if phase_times else {}),
            },
        }
        if data is not None:
            record["data"] = dict(data)
        for key, value in (("device_id", device_id),):
            if value is not None:
                record[key] = str(value)
        with self.path.open("a", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
        return record

    def close(self, *, error: str | None = None) -> None:
        if self._closed:
            return
        self.emit(
            "run_end",
            level="ERROR" if error else "INFO",
            data={"error": error} if error else None,
        )
        self._closed = True

    def __enter__(self) -> TraceLogger:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, _tb: Any
    ) -> None:
        self.close(error=f"{exc_type.__name__}: {exc}" if exc_type and exc else None)


def validate_trace_log(path: Path) -> list[str]:
    errors: list[str] = []
    trace_path = Path(path)
    if not trace_path.is_file():
        return [f"trace log does not exist: {trace_path}"]
    run_id: str | None = None
    with trace_path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                errors.append(f"line {line_number}: blank line")
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON ({exc.msg})")
                continue
            if not isinstance(record, dict):
                errors.append(f"line {line_number}: record must be an object")
                continue
            missing = [field for field in REQUIRED_FIELDS if field not in record]
            if missing:
                errors.append(
                    f"line {line_number}: missing fields {', '.join(missing)}"
                )
            if record.get("schema_version") != SCHEMA_VERSION:
                errors.append(f"line {line_number}: unsupported schema_version")
            if record.get("level") not in LEVELS:
                errors.append(f"line {line_number}: unsupported level")
            if not isinstance(record.get("phase_times"), dict):
                errors.append(f"line {line_number}: phase_times must be an object")
            timestamp = record.get("timestamp")
            if isinstance(timestamp, str):
                try:
                    datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                except ValueError:
                    errors.append(f"line {line_number}: invalid timestamp")
            current_run_id = record.get("run_id")
            if run_id is None and isinstance(current_run_id, str):
                run_id = current_run_id
            elif current_run_id != run_id:
                errors.append(f"line {line_number}: run_id changed within trace log")
    if run_id is None and not errors:
        errors.append("trace log is empty")
    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write or validate DepthOps JSONL traces"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    emit = subparsers.add_parser("emit", help="append one trace event")
    emit.add_argument("--output", type=Path, required=True)
    emit.add_argument("--run-id", default=None)
    emit.add_argument("--component", required=True)
    emit.add_argument("--stage", default="unknown")
    emit.add_argument("--event", required=True)
    emit.add_argument("--level", choices=sorted(LEVELS), default="INFO")
    emit.add_argument("--data-json", default=None)
    emit.add_argument("--device-id", default=None)
    emit.add_argument("--frame-id", default=None)
    emit.add_argument("--event-id", default=None)

    validate = subparsers.add_parser(
        "validate", help="validate an existing JSONL trace"
    )
    validate.add_argument("path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "emit":
        data = json.loads(args.data_json) if args.data_json else None
        with TraceLogger(
            args.output,
            run_id=args.run_id or new_run_id(),
            component=args.component,
            default_stage=args.stage,
        ) as logger:
            logger.emit(
                args.event,
                level=args.level,
                data=data,
                device_id=args.device_id,
                frame_id=args.frame_id,
                event_id=args.event_id,
            )
        return 0

    errors = validate_trace_log(args.path)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"trace-ok {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
