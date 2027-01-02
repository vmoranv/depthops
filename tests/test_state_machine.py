# ruff: noqa: E402
from __future__ import annotations

import sys
import unittest
import uuid
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "services" / "vision-service")
)

from src.state_machine import AlarmStateMachine, VisionConfig  # noqa: E402


def make_config(**overrides: object) -> VisionConfig:
    values: dict[str, object] = {
        "is_armed": True,
        "enter_thresh": 0.78,
        "exit_thresh": 0.68,
        "consecutive_frames": 3,
        "cooldown_sec": 10.0,
        "config_version": 1,
    }
    values.update(overrides)
    return VisionConfig(**values)  # type: ignore[arg-type]


class VisionConfigTests(unittest.TestCase):
    def test_from_mapping_defaults_and_validation(self) -> None:
        config = VisionConfig.from_mapping(
            {"is_armed": True, "enter_thresh": 0.78, "exit_thresh": 0.68}
        )
        self.assertEqual(config.consecutive_frames, 3)
        self.assertEqual(config.cooldown_sec, 10.0)
        self.assertEqual(config.config_version, 1)

        bad_payloads = [
            {"is_armed": True, "enter_thresh": 0.68, "exit_thresh": 0.78},
            {"is_armed": True, "enter_thresh": 0.78, "exit_thresh": 0.78},
            {"is_armed": True, "enter_thresh": 1.2, "exit_thresh": 0.68},
            {
                "is_armed": True,
                "enter_thresh": 0.78,
                "exit_thresh": 0.68,
                "consecutive_frames": 0,
            },
            {
                "is_armed": True,
                "enter_thresh": 0.78,
                "exit_thresh": 0.68,
                "consecutive_frames": 31,
            },
            {
                "is_armed": True,
                "enter_thresh": 0.78,
                "exit_thresh": 0.68,
                "cooldown_sec": 3601,
            },
            {
                "is_armed": True,
                "enter_thresh": 0.78,
                "exit_thresh": 0.68,
                "config_version": 0,
            },
            {"is_armed": 1, "enter_thresh": 0.78, "exit_thresh": 0.68},
        ]
        for payload in bad_payloads:
            with self.assertRaises(ValueError):
                VisionConfig.from_mapping(payload)


class StateMachineTests(unittest.TestCase):
    def test_rpd_sample_warn_upgrade_resolve(self) -> None:
        machine = AlarmStateMachine(make_config(), calibration_version="cal-1")
        depths = [0.77, 0.79, 0.74, 0.80]
        expected_near = [0, 1, 2, 3]
        outputs = []
        for index, depth in enumerate(depths):
            out = machine.process(
                timestamp=float(index),
                pose_label="normal",
                pose_conf=0.9,
                depth_score=depth,
            )
            outputs.append(out)
            self.assertEqual(out["consecutive_count"], expected_near[index])
            self.assertEqual(out["calibration_version"], "cal-1")
            uuid.UUID(out["event_id"])

        for out in outputs[:3]:
            self.assertEqual(out["alarm_level"], "NONE")
            self.assertEqual(out["transition_reason"], "observation")
        warn = outputs[3]
        self.assertEqual(warn["alarm_level"], "WARN")
        self.assertEqual(warn["transition_reason"], "near_confirmed")
        self.assertEqual(warn["pose_label"], "normal")
        self.assertTrue(warn["is_near"])
        warn_event_id = warn["event_id"]
        self.assertEqual(machine.active_alarm["level"], "WARN")

        for index in range(3):
            out = machine.process(
                timestamp=4.0 + index,
                pose_label="fall",
                pose_conf=0.92,
                depth_score=0.80,
            )
            if index < 2:
                self.assertEqual(out["alarm_level"], "NONE")
                self.assertEqual(out["transition_reason"], "active_hold")
            else:
                high = out
        self.assertEqual(high["alarm_level"], "HIGH")
        self.assertEqual(high["transition_reason"], "upgraded_to_high")
        self.assertNotEqual(high["event_id"], warn_event_id)
        self.assertEqual(high["previous_event_id"], warn_event_id)
        self.assertEqual(high["consecutive_count"], 3)
        self.assertEqual(machine.active_alarm["level"], "HIGH")
        self.assertEqual(machine.active_alarm["event_id"], high["event_id"])
        self.assertEqual(machine.active_alarm["causes"], {"near", "fall"})

        safe_outputs = []
        for index in range(3):
            out = machine.process(
                timestamp=7.0 + index,
                pose_label="normal",
                pose_conf=0.95,
                depth_score=0.67,
            )
            safe_outputs.append(out)
            if index < 2:
                self.assertEqual(out["alarm_level"], "NONE")
                self.assertEqual(out["transition_reason"], "active_hold")
                self.assertIsNotNone(machine.active_alarm)
        resolved = safe_outputs[2]
        self.assertEqual(resolved["alarm_level"], "NONE")
        self.assertEqual(resolved["transition_reason"], "resolved")
        self.assertIsNone(machine.active_alarm)
        self.assertEqual(resolved["consecutive_count"], 0)
        self.assertEqual(machine.safe_count, 0)

    def test_warn_with_high_risk_pose_outputs_unknown(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(2):
            machine.process(
                timestamp=float(index),
                pose_label="normal",
                pose_conf=0.9,
                depth_score=0.80,
            )
        out = machine.process(
            timestamp=2.0,
            pose_label="fall",
            pose_conf=0.9,
            depth_score=0.80,
        )
        self.assertEqual(out["alarm_level"], "WARN")
        self.assertEqual(out["pose_label"], "unknown")
        self.assertEqual(out["pose_conf"], 0.0)

    def test_disarmed_and_config_stale_clear_state(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(3):
            machine.process(
                timestamp=float(index),
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.80,
            )
        self.assertIsNotNone(machine.active_alarm)
        out = machine.process(
            timestamp=3.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.80,
            config_fresh=False,
        )
        self.assertEqual(out["alarm_level"], "NONE")
        self.assertEqual(out["transition_reason"], "config_stale")
        self.assertIsNone(machine.active_alarm)
        self.assertEqual(machine.counts, {"fall": 0, "intrusion": 0, "near": 0})
        self.assertEqual(out["cooldown_remaining"], 0.0)

        for index in range(3):
            machine.process(
                timestamp=4.0 + index,
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.80,
            )
        disarmed = make_config(is_armed=False)
        self.assertFalse(machine.apply_config(disarmed))
        out = machine.process(
            timestamp=7.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.80,
        )
        self.assertEqual(out["transition_reason"], "disarmed")
        self.assertEqual(out["alarm_level"], "NONE")
        self.assertFalse(out["armed"])
        self.assertIsNone(machine.active_alarm)
        self.assertEqual(machine.counts, {"fall": 0, "intrusion": 0, "near": 0})

    def test_version_change_resets_and_same_version_keeps_state(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(2):
            machine.process(
                timestamp=float(index),
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.80,
            )
        self.assertEqual(machine.fall_count, 2)
        same = make_config(consecutive_frames=5)
        self.assertFalse(machine.apply_config(same))
        self.assertEqual(machine.fall_count, 2)
        self.assertEqual(machine.config.consecutive_frames, 5)

        new_version = make_config(config_version=2)
        self.assertTrue(machine.apply_config(new_version))
        self.assertEqual(machine.fall_count, 0)
        self.assertEqual(machine.near_count, 0)
        self.assertFalse(machine.near_state)
        out = machine.process(
            timestamp=3.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.5,
        )
        self.assertEqual(out["config_version"], 2)
        self.assertEqual(out["transition_reason"], "observation")

    def test_cooldown_suppresses_new_alarm_and_expires_without_event(self) -> None:
        machine = AlarmStateMachine(make_config(cooldown_sec=10.0))
        for index in range(3):
            out = machine.process(
                timestamp=float(index),
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.1,
            )
        self.assertEqual(out["alarm_level"], "HIGH")
        self.assertEqual(out["transition_reason"], "fall_confirmed")
        self.assertEqual(out["cooldown_remaining"], 10.0)

        for index in range(3):
            machine.process(
                timestamp=3.0 + index,
                pose_label="normal",
                pose_conf=0.9,
                depth_score=0.1,
            )
        self.assertIsNone(machine.active_alarm)

        for index in range(3):
            out = machine.process(
                timestamp=6.0 + index,
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.1,
            )
        self.assertEqual(out["alarm_level"], "NONE")
        self.assertEqual(out["transition_reason"], "cooldown")
        self.assertGreater(out["cooldown_remaining"], 0.0)
        self.assertIsNone(machine.active_alarm)

        expired = machine.process(
            timestamp=20.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.1,
        )
        self.assertEqual(expired["alarm_level"], "NONE")
        self.assertEqual(expired["transition_reason"], "observation")
        self.assertEqual(expired["cooldown_remaining"], 0.0)

    def test_warn_can_upgrade_to_high_during_cooldown(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(3):
            out = machine.process(
                timestamp=float(index),
                pose_label="normal",
                pose_conf=0.9,
                depth_score=0.80,
            )
        self.assertEqual(out["alarm_level"], "WARN")
        for index in range(3):
            out = machine.process(
                timestamp=3.0 + index,
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.80,
            )
        self.assertEqual(out["alarm_level"], "HIGH")
        self.assertEqual(out["transition_reason"], "upgraded_to_high")

    def test_branches_are_independent(self) -> None:
        machine = AlarmStateMachine(make_config())
        sequence = [
            ("fall", 0.10),
            ("fall", 0.10),
            ("normal", 0.80),
            ("fall", 0.10),
            ("fall", 0.10),
            ("normal", 0.80),
        ]
        for index, (label, depth) in enumerate(sequence):
            out = machine.process(
                timestamp=float(index),
                pose_label=label,
                pose_conf=0.9,
                depth_score=depth,
            )
            self.assertEqual(out["alarm_level"], "NONE")
            self.assertEqual(out["transition_reason"], "observation")
        self.assertEqual(machine.fall_count, 0)
        self.assertEqual(machine.near_count, 1)

    def test_hysteresis_middle_band_and_depth_loss_reset(self) -> None:
        machine = AlarmStateMachine(make_config())
        first = machine.process(
            timestamp=0.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.74,
        )
        self.assertFalse(first["is_near"])
        self.assertEqual(first["consecutive_count"], 0)

        for index in range(3):
            out = machine.process(
                timestamp=1.0 + index,
                pose_label="normal",
                pose_conf=0.9,
                depth_score=0.79 if index == 0 else 0.74,
            )
            if index < 2:
                self.assertEqual(out["alarm_level"], "NONE")
        self.assertEqual(out["alarm_level"], "WARN")

        hold = machine.process(
            timestamp=4.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.74,
        )
        self.assertEqual(hold["transition_reason"], "active_hold")
        self.assertTrue(hold["is_near"])

        exit_out = machine.process(
            timestamp=5.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=0.67,
        )
        self.assertFalse(exit_out["is_near"])
        self.assertFalse(machine.near_state)

        lost = machine.process(
            timestamp=6.0,
            pose_label="normal",
            pose_conf=0.9,
            depth_score=None,
        )
        self.assertIsNone(lost["depth_score"])
        self.assertFalse(lost["is_near"])
        self.assertEqual(machine.near_count, 0)
        self.assertFalse(machine.near_state)

    def test_warn_resolution_requires_valid_depth_branch(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(3):
            machine.process(
                timestamp=float(index),
                pose_label="normal",
                pose_conf=0.9,
                depth_score=0.80,
            )
        for index in range(5):
            out = machine.process(
                timestamp=3.0 + index,
                pose_label="normal",
                pose_conf=0.9,
                depth_score=None,
            )
            self.assertEqual(out["transition_reason"], "active_hold")
            self.assertIsNotNone(machine.active_alarm)
            self.assertEqual(machine.safe_count, 0)

    def test_low_pose_conf_and_invalid_pose_reset_counts(self) -> None:
        machine = AlarmStateMachine(make_config())
        for index in range(2):
            machine.process(
                timestamp=float(index),
                pose_label="fall",
                pose_conf=0.9,
                depth_score=0.1,
            )
        self.assertEqual(machine.fall_count, 2)
        out = machine.process(
            timestamp=2.0,
            pose_label="fall",
            pose_conf=0.69,
            depth_score=0.1,
        )
        self.assertEqual(out["pose_label"], "unknown")
        self.assertEqual(out["pose_conf"], 0.0)
        self.assertEqual(machine.fall_count, 0)
        machine.process(
            timestamp=3.0,
            pose_label="unknown",
            pose_conf=0.99,
            depth_score=0.1,
        )
        self.assertEqual(machine.fall_count, 0)


if __name__ == "__main__":
    unittest.main()
