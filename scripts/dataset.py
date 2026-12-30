"""Dataset authorization index: validation, label conflicts, and grouped splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from datetime import date
from pathlib import Path
from typing import Any

ACTIONS = ("normal", "bend", "fall", "intrusion", "unknown")
ALARM_LEVELS = ("NONE", "WARN", "HIGH")
SPLITS = ("train", "val", "test")
REQUIRED_FIELDS = (
    "source",
    "license",
    "consent_ref",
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
    "split",
    "delete_by",
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or not DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _is_number(value: Any) -> bool:
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def validate_index(records: list[dict]) -> list[str]:
    errors: list[str] = []
    if not isinstance(records, list):
        return ["index must be a list of records"]
    group_split: dict[str, str] = {}
    recording_split: dict[str, str] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"record {index}: must be an object")
            continue
        missing = [field for field in REQUIRED_FIELDS if field not in record]
        if missing:
            errors.append(f"record {index}: missing fields {', '.join(missing)}")
        for field in (
            "source",
            "license",
            "consent_ref",
            "participant_group",
            "recording_id",
            "scene",
            "camera",
        ):
            value = record.get(field)
            if field in record and (not isinstance(value, str) or not value.strip()):
                errors.append(f"record {index}: {field} must be a non-empty string")
        action = record.get("action")
        if action not in ACTIONS:
            errors.append(f"record {index}: invalid action {action!r}")
        level = record.get("expected_alarm_level")
        if level not in ALARM_LEVELS:
            errors.append(f"record {index}: invalid expected_alarm_level {level!r}")
        near = record.get("near")
        if not isinstance(near, bool):
            errors.append(f"record {index}: near must be bool")
        start, end = record.get("start_sec"), record.get("end_sec")
        if not _is_number(start) or not _is_number(end):
            errors.append(f"record {index}: start_sec/end_sec must be numbers")
        elif start < 0 or start >= end:
            errors.append(f"record {index}: start_sec must be >= 0 and < end_sec")
        split = record.get("split")
        if split not in SPLITS:
            errors.append(f"record {index}: invalid split {split!r}")
        if "delete_by" in record and parse_date(record.get("delete_by")) is None:
            errors.append(
                f"record {index}: delete_by must be YYYY-MM-DD, got {record.get('delete_by')!r}"
            )
        group = record.get("participant_group")
        if isinstance(group, str) and split in SPLITS:
            previous = group_split.setdefault(group, split)
            if previous != split:
                errors.append(
                    f"record {index}: participant_group {group!r} spans splits "
                    f"{previous}/{split}"
                )
        recording = record.get("recording_id")
        if isinstance(recording, str) and split in SPLITS:
            previous = recording_split.setdefault(recording, split)
            if previous != split:
                errors.append(
                    f"record {index}: recording_id {recording!r} spans splits "
                    f"{previous}/{split}"
                )
    return errors


def resolve_label(labels: dict) -> str:
    if labels.get("fall"):
        return "fall"
    if labels.get("region_valid") and float(labels.get("dwell_sec") or 0) >= 2:
        return "intrusion"
    if labels.get("bend") or labels.get("crouch"):
        return "bend"
    if labels.get("normal"):
        return "normal"
    return "unknown"


def _connected_groups(records: list[dict]) -> dict[str, list[int]]:
    # Any chain of shared participants or recordings must stay in one split.
    parents: dict[str, str] = {}
    recording_owner: dict[str, str] = {}

    def root(group: str) -> str:
        while group != parents[group]:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for record in records:
        group = record["participant_group"]
        parents.setdefault(group, group)
        recording = record.get("recording_id")
        if recording:
            owner = recording_owner.setdefault(recording, group)
            parents[root(group)] = root(owner)

    groups: dict[str, list[int]] = {}
    for position, record in enumerate(records):
        groups.setdefault(root(record["participant_group"]), []).append(position)
    return groups


def assign_splits(
    records: list[dict],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> list[dict]:
    if len(ratios) != len(SPLITS) or any(ratio < 0 for ratio in ratios):
        raise ValueError("ratios must be three non-negative values for train/val/test")
    total_ratio = sum(ratios)
    if total_ratio <= 0:
        raise ValueError("ratios must sum to a positive value")
    ratios = tuple(ratio / total_ratio for ratio in ratios)
    groups = _connected_groups(records)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    total = len(records)
    targets = [ratio * total for ratio in ratios]
    counts = [0, 0, 0]
    classes = sorted({str(record.get("action", "")) for record in records})
    class_targets = {
        cls: [
            ratio * sum(str(r.get("action", "")) == cls for r in records)
            for ratio in ratios
        ]
        for cls in classes
    }
    class_counts = {cls: [0, 0, 0] for cls in classes}
    result = [dict(record) for record in records]
    active = [i for i, ratio in enumerate(ratios) if ratio > 0]

    def cost(split_index: int, size: int, group_classes: dict[str, int]) -> float:
        # Compare change in total squared error, not absolute error of one split.
        difference = counts[split_index] - targets[split_index]
        value = (difference + size) ** 2 - difference**2
        for cls, amount in group_classes.items():
            delta = class_counts[cls][split_index] - class_targets[cls][split_index]
            value += 0.5 * ((delta + amount) ** 2 - delta**2)
        return value

    for index, key in enumerate(keys):
        positions = groups[key]
        group_classes: dict[str, int] = {}
        for position in positions:
            cls = str(records[position].get("action", ""))
            group_classes[cls] = group_classes.get(cls, 0) + 1
        empty = [i for i in active if counts[i] == 0]
        candidates = empty if len(keys) - index == len(empty) else active
        best = min(
            candidates,
            key=lambda split_index: (
                cost(split_index, len(positions), group_classes),
                split_index,
            ),
        )
        for position in positions:
            result[position]["split"] = SPLITS[best]
        counts[best] += len(positions)
        for cls, amount in group_classes.items():
            class_counts[cls][best] += amount

    return result


def authorized(record: dict, today: date) -> bool:
    license_name = record.get("license")
    consent_ref = record.get("consent_ref")
    if not isinstance(license_name, str) or not license_name.strip():
        return False
    if not isinstance(consent_ref, str) or not consent_ref.strip():
        return False
    delete_by = parse_date(record.get("delete_by"))
    return delete_by is not None and delete_by >= today


def load_index(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        data = data["records"]
    if not isinstance(data, list):
        raise ValueError(
            "index must be a JSON array or an object with a 'records' array"
        )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dataset index utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    validate_parser = sub.add_parser("validate", help="validate an index")
    validate_parser.add_argument("--index", required=True, type=Path)
    split_parser = sub.add_parser("split", help="assign grouped splits")
    split_parser.add_argument("--index", required=True, type=Path)
    split_parser.add_argument("--output", required=True, type=Path)
    split_parser.add_argument("--seed", type=int, default=42)
    hash_parser = sub.add_parser("hash", help="print sha256 of a file")
    hash_parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    if args.command == "hash":
        print(sha256_file(args.path))
        return 0
    if args.command == "validate":
        errors = validate_index(load_index(args.index))
        if errors:
            for error in errors:
                print(error)
            return 1
        print("index valid")
        return 0
    records = load_index(args.index)
    errors = validate_index(records)
    if errors:
        for error in errors:
            print(error)
        return 1
    result = assign_splits(records, seed=args.seed)
    errors = validate_index(result)
    if errors:
        for error in errors:
            print(error)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(result)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
