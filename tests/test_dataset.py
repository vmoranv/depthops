from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from scripts import dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def make_record(**overrides: object) -> dict:
    record = {
        "source": "self_recorded",
        "license": "CC-BY-NC-SA-4.0",
        "consent_ref": "consent-001",
        "participant_group": "p01",
        "recording_id": "rec-001",
        "scene": "room",
        "camera": "cam01",
        "start_sec": 0.0,
        "end_sec": 5.0,
        "action": "normal",
        "region": "zone-a",
        "near": False,
        "expected_alarm_level": "NONE",
        "split": "train",
        "delete_by": "2030-01-01",
    }
    record.update(overrides)
    return record


class DatasetTests(unittest.TestCase):
    def test_validate_index_accepts_valid_records(self) -> None:
        records = [
            make_record(),
            make_record(
                participant_group="p02",
                recording_id="rec-002",
                action="fall",
                expected_alarm_level="HIGH",
                near=True,
                split="val",
            ),
        ]
        self.assertEqual(dataset.validate_index(records), [])

    def test_validate_index_reports_field_errors(self) -> None:
        bad = make_record(
            action="dance",
            expected_alarm_level="CRITICAL",
            near="yes",
            start_sec=5,
            end_sec=5,
            split="holdout",
            delete_by="2030/01/01",
        )
        errors = dataset.validate_index([bad])
        joined = "\n".join(errors)
        self.assertIn("action", joined)
        self.assertIn("expected_alarm_level", joined)
        self.assertIn("near", joined)
        self.assertIn("start_sec", joined)
        self.assertIn("split", joined)
        self.assertIn("delete_by", joined)

        missing = make_record()
        del missing["source"]
        self.assertTrue(
            any(
                "missing fields" in error for error in dataset.validate_index([missing])
            )
        )

    def test_validate_index_rejects_group_and_recording_leakage(self) -> None:
        records = [
            make_record(split="train"),
            make_record(recording_id="rec-002", split="test"),
            make_record(participant_group="p02", recording_id="rec-001", split="val"),
        ]
        errors = dataset.validate_index(records)
        self.assertTrue(any("participant_group" in error for error in errors))
        self.assertTrue(any("recording_id" in error for error in errors))

    def test_resolve_label_priority(self) -> None:
        self.assertEqual(
            dataset.resolve_label(
                {"fall": True, "region_valid": True, "dwell_sec": 5, "bend": True}
            ),
            "fall",
        )
        self.assertEqual(
            dataset.resolve_label({"region_valid": True, "dwell_sec": 2, "bend": True}),
            "intrusion",
        )
        self.assertEqual(
            dataset.resolve_label(
                {"region_valid": True, "dwell_sec": 1.5, "bend": True}
            ),
            "bend",
        )
        self.assertEqual(dataset.resolve_label({"crouch": True}), "bend")
        self.assertEqual(dataset.resolve_label({"normal": True}), "normal")
        self.assertEqual(dataset.resolve_label({}), "unknown")

    def test_assign_splits_groups_and_determinism(self) -> None:
        actions = ["normal", "bend", "fall", "intrusion"]
        records = []
        for group in range(12):
            for offset in range(3):
                records.append(
                    make_record(
                        participant_group=f"p{group:02d}",
                        recording_id=f"rec-{group:02d}-{offset}",
                        action=actions[(group + offset) % len(actions)],
                    )
                )
        original = [dict(record) for record in records]
        first = dataset.assign_splits(records, seed=7)
        second = dataset.assign_splits(records, seed=7)
        self.assertEqual(records, original)
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(records))
        group_splits: dict[str, set[str]] = {}
        counts = {"train": 0, "val": 0, "test": 0}
        for record in first:
            group_splits.setdefault(record["participant_group"], set()).add(
                record["split"]
            )
            counts[record["split"]] += 1
        self.assertTrue(all(len(splits) == 1 for splits in group_splits.values()))
        self.assertTrue(all(count > 0 for count in counts.values()))
        self.assertGreater(counts["train"], counts["val"])
        self.assertEqual(dataset.validate_index(first), [])
        with self.assertRaises(ValueError):
            dataset.assign_splits(records, ratios=(1.0, 0.0))

    def test_split_keeps_connected_recordings_together(self) -> None:
        shared = [
            make_record(participant_group=f"group{i}", recording_id="session")
            for i in range(20)
        ]
        shared.extend(
            [
                make_record(participant_group="group1", recording_id="second"),
                make_record(participant_group="other", recording_id="second"),
            ]
        )
        result = dataset.assign_splits(shared)
        self.assertEqual({row["split"] for row in result}, {"train"})
        self.assertEqual(dataset.validate_index(result), [])

    def test_small_split_uses_all_enabled_partitions(self) -> None:
        records = [
            make_record(participant_group=str(i), recording_id=str(i)) for i in range(3)
        ]
        self.assertEqual(
            {r["split"] for r in dataset.assign_splits(records)}, set(dataset.SPLITS)
        )
        train = dataset.assign_splits(records, ratios=(1.0, 0.0, 0.0))
        self.assertEqual({r["split"] for r in train}, {"train"})

    def test_authorized(self) -> None:
        today = date(2026, 12, 29)
        self.assertTrue(dataset.authorized(make_record(delete_by="2026-12-29"), today))
        self.assertFalse(dataset.authorized(make_record(delete_by="2026-12-28"), today))
        self.assertFalse(dataset.authorized(make_record(license=""), today))
        self.assertFalse(dataset.authorized(make_record(consent_ref=" "), today))
        self.assertFalse(dataset.authorized(make_record(delete_by="bad"), today))

    def test_sha256_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            path.write_bytes(b"depthops")
            self.assertEqual(
                dataset.sha256_file(path), hashlib.sha256(b"depthops").hexdigest()
            )

    def test_cli_validate_split_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "index.json"
            records = [
                make_record(
                    participant_group=f"p{index}",
                    recording_id=f"rec-{index}",
                    action=("normal", "bend", "fall")[index % 3],
                )
                for index in range(9)
            ]
            index_path.write_text(json.dumps({"records": records}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(
                    dataset.main(["validate", "--index", str(index_path)]), 0
                )
            self.assertIn("valid", out.getvalue())

            split_path = root / "split.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    dataset.main(
                        [
                            "split",
                            "--index",
                            str(index_path),
                            "--output",
                            str(split_path),
                            "--seed",
                            "3",
                        ]
                    ),
                    0,
                )
            split_records = json.loads(split_path.read_text(encoding="utf-8"))
            self.assertEqual(dataset.validate_index(split_records), [])
            self.assertEqual(
                [record["split"] for record in split_records],
                [record["split"] for record in dataset.assign_splits(records, seed=3)],
            )

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(dataset.main(["hash", str(index_path)]), 0)
            self.assertEqual(out.getvalue().strip(), dataset.sha256_file(index_path))

            bad_path = root / "bad.json"
            bad_path.write_text(
                json.dumps([make_record(action="bad")]), encoding="utf-8"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    dataset.main(["validate", "--index", str(bad_path)]), 1
                )


if __name__ == "__main__":
    unittest.main()
