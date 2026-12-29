"""Build and validate the authorized input manifest for evaluation videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

ACTIONS = ("normal", "bend", "fall", "intrusion")
ALARM_LEVELS = ("NONE", "WARN", "HIGH")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_FIELDS = (
    "path",
    "sha256",
    "size_bytes",
    "source",
    "license",
    "consent_ref",
    "recorded_on",
    "delete_by",
    "participant_group",
    "recording_id",
    "scene",
    "camera",
    "start_sec",
    "end_sec",
    "action",
    "region",
    "near",
    "expected_alarm_level",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_date(value, field: str) -> None:
    if not isinstance(value, str) or not DATE_RE.match(value):
        raise ValueError(f"{field} 必须是 YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} 不是有效日期: {value}") from exc


def file_entry(
    path,
    *,
    source,
    license,
    consent_ref,
    recorded_on,
    delete_by,
    participant_group,
    recording_id,
    scene,
    camera,
    start_sec,
    end_sec,
    action,
    region,
    near,
    expected_alarm_level,
):
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"文件不存在: {file_path}")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source 不能为空")
    if not isinstance(license, str) or not license.strip():
        raise ValueError("license 不能为空")
    if not isinstance(consent_ref, str) or not consent_ref.strip():
        raise ValueError("consent_ref 不能为空")
    _check_date(recorded_on, "recorded_on")
    _check_date(delete_by, "delete_by")
    if delete_by < recorded_on:
        raise ValueError("delete_by 不能早于 recorded_on")
    if action not in ACTIONS:
        raise ValueError(f"action 必须是 {', '.join(ACTIONS)}")
    if expected_alarm_level not in ALARM_LEVELS:
        raise ValueError(f"expected_alarm_level 必须是 {', '.join(ALARM_LEVELS)}")
    if not isinstance(near, bool):
        raise ValueError("near 必须是 bool")
    if region is not None and not isinstance(region, dict):
        raise ValueError("region 必须是 dict 或 null")
    if not isinstance(start_sec, (int, float)) or not isinstance(end_sec, (int, float)):
        raise ValueError("start_sec/end_sec 必须是数字")
    if start_sec >= end_sec:
        raise ValueError("start_sec 必须小于 end_sec")
    return {
        "path": str(file_path),
        "sha256": sha256_file(file_path),
        "size_bytes": file_path.stat().st_size,
        "source": source,
        "license": license,
        "consent_ref": consent_ref,
        "recorded_on": recorded_on,
        "delete_by": delete_by,
        "participant_group": participant_group,
        "recording_id": recording_id,
        "scene": scene,
        "camera": camera,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "action": action,
        "region": region,
        "near": near,
        "expected_alarm_level": expected_alarm_level,
    }


def validate_manifest(entries) -> list[str]:
    errors: list[str] = []
    if not isinstance(entries, list):
        return ["entries 必须是数组"]
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        prefix = f"entries[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix}: 必须是对象")
            continue
        for field in REQUIRED_FIELDS:
            if field not in entry:
                errors.append(f"{prefix}: 缺少字段 {field}")
        path = entry.get("path")
        if not isinstance(path, str) or not path:
            errors.append(f"{prefix}: path 必须是非空字符串")
        else:
            if path in seen:
                errors.append(f"{prefix}: 重复 path {path}")
            seen.add(path)
        for field in (
            "source",
            "license",
            "consent_ref",
            "participant_group",
            "recording_id",
            "scene",
            "camera",
        ):
            value = entry.get(field)
            if field in entry and (not isinstance(value, str) or not value.strip()):
                errors.append(f"{prefix}: {field} 不能为空")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            errors.append(f"{prefix}: sha256 必须是 64 位小写十六进制")
        size = entry.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            errors.append(f"{prefix}: size_bytes 必须是大于 0 的整数")
        dates_ok = True
        for field in ("recorded_on", "delete_by"):
            value = entry.get(field)
            try:
                _check_date(value, field)
            except ValueError as exc:
                errors.append(f"{prefix}: {exc}")
                dates_ok = False
        if dates_ok and entry["delete_by"] < entry["recorded_on"]:
            errors.append(f"{prefix}: delete_by 不能早于 recorded_on")
        start, end = entry.get("start_sec"), entry.get("end_sec")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or start >= end
        ):
            errors.append(f"{prefix}: start_sec 必须小于 end_sec")
        if entry.get("action") not in ACTIONS:
            errors.append(f"{prefix}: action 必须是 {', '.join(ACTIONS)}")
        if entry.get("expected_alarm_level") not in ALARM_LEVELS:
            errors.append(
                f"{prefix}: expected_alarm_level 必须是 {', '.join(ALARM_LEVELS)}"
            )
        if not isinstance(entry.get("near"), bool):
            errors.append(f"{prefix}: near 必须是 bool")
        region = entry.get("region")
        if region is not None and not isinstance(region, dict):
            errors.append(f"{prefix}: region 必须是 dict 或 null")
    return errors


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("必须是 true 或 false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建或校验输入素材清单")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="生成或追加输入清单")
    build.add_argument("--video", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    for name in (
        "source",
        "license",
        "consent-ref",
        "recorded-on",
        "delete-by",
        "participant-group",
        "recording-id",
        "scene",
        "camera",
        "action",
        "expected-alarm-level",
    ):
        build.add_argument(f"--{name}", required=True)
    build.add_argument("--start-sec", type=float, required=True)
    build.add_argument("--end-sec", type=float, required=True)
    build.add_argument("--near", type=_parse_bool, required=True)
    validate = sub.add_parser("validate", help="校验输入清单")
    validate.add_argument("--manifest", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        try:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"无法读取清单 {args.manifest}: {exc}")
            return 1
        if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
            print("清单必须是 schema_version=1.0 的对象")
            return 1
        errors = validate_manifest(manifest.get("entries"))
        for error in errors:
            print(error)
        return 1 if errors else 0

    if args.output.exists():
        try:
            manifest = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"无法读取清单 {args.output}: {exc}")
            return 1
        if not isinstance(manifest, dict) or not isinstance(
            manifest.get("entries"), list
        ):
            print("现有清单必须是包含 entries 数组的对象")
            return 1
        entries = manifest["entries"]
    else:
        entries = []
    try:
        entries.append(
            file_entry(
                args.video,
                source=args.source,
                license=args.license,
                consent_ref=args.consent_ref,
                recorded_on=args.recorded_on,
                delete_by=args.delete_by,
                participant_group=args.participant_group,
                recording_id=args.recording_id,
                scene=args.scene,
                camera=args.camera,
                start_sec=args.start_sec,
                end_sec=args.end_sec,
                action=args.action,
                region=None,
                near=args.near,
                expected_alarm_level=args.expected_alarm_level,
            )
        )
    except ValueError as exc:
        print(exc)
        return 1
    errors = validate_manifest(entries)
    if errors:
        for error in errors:
            print(error)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"schema_version": "1.0", "entries": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
