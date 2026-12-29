from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

_SAFE_DEVICE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_EVENT = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def snapshot_key(device_id: str, timestamp: datetime, event_id: str) -> str:
    if not isinstance(device_id, str) or not _SAFE_DEVICE.fullmatch(device_id):
        raise ValueError("invalid device_id")
    if not isinstance(event_id, str) or not _SAFE_EVENT.fullmatch(event_id):
        raise ValueError("invalid event_id")
    if not isinstance(timestamp, datetime):
        raise ValueError("timestamp must be a datetime")
    if timestamp.tzinfo is None:
        utc_stamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        utc_stamp = timestamp.astimezone(timezone.utc)
    day = utc_stamp.strftime("%Y%m%d")
    return f"{device_id}/{day}/{event_id}.jpg"


def _key_parts(key: str) -> list[str]:
    if not isinstance(key, str) or not key:
        raise ValueError("snapshot key must be a non-empty string")
    if "\\" in key or "\x00" in key or ":" in key:
        raise ValueError("snapshot key contains forbidden characters")
    if key.startswith("/") or PureWindowsPath(key).is_absolute():
        raise ValueError("snapshot key must be relative")
    if PureWindowsPath(key).drive:
        raise ValueError("snapshot key must not contain a drive")
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("snapshot key has invalid path segments")
    return parts


def _ensure_within(root: Path, candidate: Path) -> Path:
    root_resolved = root.resolve()
    try:
        candidate_resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError("cannot resolve snapshot path") from exc
    if not candidate_resolved.is_relative_to(root_resolved):
        raise ValueError("snapshot path escapes root")
    return candidate_resolved


def write_snapshot(root: Path, key: str, jpeg_bytes: bytes) -> str:
    parts = _key_parts(key)
    if (
        not isinstance(jpeg_bytes, (bytes, bytearray, memoryview))
        or len(jpeg_bytes) == 0
    ):
        raise ValueError("snapshot bytes must be non-empty")

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    target = root_path.joinpath(*parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    _ensure_within(root_path, target)

    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp-", suffix=".jpg")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(jpeg_bytes)
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return key


def resolve_snapshot_path(root: Path, key: str) -> Path:
    parts = _key_parts(key)
    root_path = Path(root)
    candidate = root_path.joinpath(*parts)
    return _ensure_within(root_path, candidate)
