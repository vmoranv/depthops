from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any

VALID_POSE_LABELS = frozenset({"normal", "bend", "fall", "intrusion"})
HIGH_RISK_LABELS = frozenset({"fall", "intrusion"})
RECOVERED_LABELS = frozenset({"normal", "bend"})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class VisionConfig:
    is_armed: bool
    enter_thresh: float
    exit_thresh: float
    consecutive_frames: int = 3
    cooldown_sec: float = 10.0
    config_version: int = 1

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> VisionConfig:
        if not isinstance(mapping, dict):
            raise ValueError("config payload must be a mapping")
        for key in ("is_armed", "enter_thresh", "exit_thresh"):
            if key not in mapping:
                raise ValueError(f"missing config field: {key}")

        is_armed = mapping["is_armed"]
        if not isinstance(is_armed, bool):
            raise ValueError("is_armed must be a boolean")

        enter = mapping["enter_thresh"]
        exit_ = mapping["exit_thresh"]
        if not _is_number(enter) or not _is_number(exit_):
            raise ValueError("thresholds must be numbers")
        enter = float(enter)
        exit_ = float(exit_)
        if not math.isfinite(enter) or not math.isfinite(exit_):
            raise ValueError("thresholds must be finite")
        if not 0.0 <= exit_ < enter <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= exit < enter <= 1")

        n = mapping.get("consecutive_frames", 3)
        if not _is_int(n) or not 1 <= n <= 30:
            raise ValueError("consecutive_frames must be an integer in 1..30")

        cooldown = mapping.get("cooldown_sec", 10.0)
        if not _is_number(cooldown):
            raise ValueError("cooldown_sec must be a number")
        cooldown = float(cooldown)
        if not math.isfinite(cooldown) or not 0.0 <= cooldown <= 3600.0:
            raise ValueError("cooldown_sec must be in 0..3600")

        version = mapping.get("config_version", 1)
        if not _is_int(version) or version < 1:
            raise ValueError("config_version must be a positive integer")

        return cls(
            is_armed=is_armed,
            enter_thresh=enter,
            exit_thresh=exit_,
            consecutive_frames=n,
            cooldown_sec=cooldown,
            config_version=version,
        )


class AlarmStateMachine:
    def __init__(
        self,
        config: VisionConfig,
        *,
        pose_threshold: float = 0.70,
        calibration_version: str | None = None,
    ) -> None:
        if not isinstance(config, VisionConfig):
            raise ValueError("config must be a VisionConfig")
        self._config = config
        self.pose_threshold = float(pose_threshold)
        self.calibration_version = calibration_version
        self.fall_count = 0
        self.intrusion_count = 0
        self.near_count = 0
        self.safe_count = 0
        self.near_state = False
        self.active_alarm: dict[str, Any] | None = None
        self.last_trigger_ts: float | None = None
        self.last_trigger_level: str | None = None

    @property
    def config(self) -> VisionConfig:
        return self._config

    @property
    def counts(self) -> dict[str, int]:
        return {
            "fall": self.fall_count,
            "intrusion": self.intrusion_count,
            "near": self.near_count,
        }

    @property
    def state(self) -> dict[str, Any]:
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_alarm": self._active_alarm_copy(),
            "counts": self.counts,
            "near_state": self.near_state,
            "safe_count": self.safe_count,
            "last_trigger_ts": self.last_trigger_ts,
            "last_trigger_level": self.last_trigger_level,
            "config_version": self._config.config_version,
            "calibration_version": self.calibration_version,
            "armed": self._config.is_armed,
        }

    def _active_alarm_copy(self) -> dict[str, Any] | None:
        if self.active_alarm is None:
            return None
        return {
            "level": self.active_alarm["level"],
            "event_id": self.active_alarm["event_id"],
            "causes": set(self.active_alarm["causes"]),
        }

    def apply_config(self, config: VisionConfig) -> bool:
        if not isinstance(config, VisionConfig):
            raise ValueError("config must be a VisionConfig")
        version_changed = config.config_version != self._config.config_version
        self._config = config
        if version_changed:
            self.reset()
        return version_changed

    def reset_tracking(self) -> None:
        """Clear per-frame counters and hysteresis, keeping any active alarm/cooldown."""
        self.fall_count = 0
        self.intrusion_count = 0
        self.near_count = 0
        self.safe_count = 0
        self.near_state = False

    def reset(self) -> None:
        self.reset_tracking()
        self.active_alarm = None
        self.last_trigger_ts = None
        self.last_trigger_level = None

    def _cooldown_remaining(self, timestamp: float) -> float:
        if self.last_trigger_ts is None:
            return 0.0
        elapsed = max(0.0, float(timestamp) - self.last_trigger_ts)
        return max(0.0, self._config.cooldown_sec - elapsed)

    def _consecutive_count(self, level: str | None) -> int:
        if level == "HIGH":
            return max(self.fall_count, self.intrusion_count)
        if level == "WARN":
            return self.near_count
        return max(self.fall_count, self.intrusion_count, self.near_count)

    def _output(
        self,
        *,
        pose_label: str,
        pose_conf: float,
        depth_score: float | None,
        is_near: bool,
        alarm_level: str,
        transition_reason: str,
        timestamp: float,
    ) -> dict[str, Any]:
        level_for_count = alarm_level
        if level_for_count == "NONE" and self.active_alarm is not None:
            level_for_count = self.active_alarm["level"]
        return {
            "schema_version": "1.0",
            "pose_label": pose_label,
            "pose_conf": float(pose_conf),
            "depth_score": depth_score,
            "is_near": bool(is_near),
            "alarm_level": alarm_level,
            "event_id": str(uuid.uuid4()),
            "transition_reason": transition_reason,
            "consecutive_count": int(self._consecutive_count(level_for_count)),
            "counts": self.counts,
            "cooldown_remaining": float(self._cooldown_remaining(timestamp)),
            "config_version": self._config.config_version,
            "calibration_version": self.calibration_version,
            "armed": self._config.is_armed,
        }

    def process(
        self,
        *,
        timestamp: float,
        pose_label: str,
        pose_conf: float,
        depth_score: float | None,
        config_fresh: bool = True,
    ) -> dict[str, Any]:
        cfg = self._config
        ts = float(timestamp)

        pose_valid = (
            isinstance(pose_label, str)
            and pose_label in VALID_POSE_LABELS
            and _is_number(pose_conf)
            and math.isfinite(float(pose_conf))
            and float(pose_conf) >= self.pose_threshold
        )
        eff_label = pose_label if pose_valid else "unknown"
        eff_conf = float(pose_conf) if pose_valid else 0.0

        depth_valid = (
            depth_score is not None
            and _is_number(depth_score)
            and math.isfinite(float(depth_score))
            and 0.0 <= float(depth_score) <= 1.0
        )
        valid_depth = float(depth_score) if depth_valid else None

        if not cfg.is_armed or not config_fresh:
            self.reset()
            reason = "disarmed" if not cfg.is_armed else "config_stale"
            return self._output(
                pose_label=eff_label,
                pose_conf=eff_conf,
                depth_score=valid_depth,
                is_near=False,
                alarm_level="NONE",
                transition_reason=reason,
                timestamp=ts,
            )

        if depth_valid:
            if valid_depth >= cfg.enter_thresh:
                self.near_state = True
            elif valid_depth <= cfg.exit_thresh:
                self.near_state = False
        else:
            self.near_state = False

        near_cond = depth_valid and self.near_state
        self.near_count = self.near_count + 1 if near_cond else 0

        fall_cond = pose_valid and eff_label == "fall"
        intrusion_cond = pose_valid and eff_label == "intrusion"
        self.fall_count = self.fall_count + 1 if fall_cond else 0
        self.intrusion_count = self.intrusion_count + 1 if intrusion_cond else 0

        n = cfg.consecutive_frames
        high = self.fall_count >= n or self.intrusion_count >= n
        warn = self.near_count >= n
        is_near = bool(depth_valid and self.near_state)

        if self.active_alarm is not None:
            active_level = self.active_alarm["level"]
            if active_level == "WARN" and high:
                previous_event_id = self.active_alarm["event_id"]
                new_causes = set(self.active_alarm["causes"])
                if self.fall_count >= n:
                    new_causes.add("fall")
                if self.intrusion_count >= n:
                    new_causes.add("intrusion")
                self.active_alarm = {
                    "level": "HIGH",
                    "event_id": str(uuid.uuid4()),
                    "causes": new_causes,
                }
                self.safe_count = 0
                self.last_trigger_ts = ts
                self.last_trigger_level = "HIGH"
                out = self._output(
                    pose_label=eff_label,
                    pose_conf=eff_conf,
                    depth_score=valid_depth,
                    is_near=is_near,
                    alarm_level="HIGH",
                    transition_reason="upgraded_to_high",
                    timestamp=ts,
                )
                out["event_id"] = self.active_alarm["event_id"]
                out["previous_event_id"] = previous_event_id
                return out

            causes = self.active_alarm["causes"]
            corresponding_valid = True
            if causes & {"fall", "intrusion"} and not pose_valid:
                corresponding_valid = False
            if "near" in causes and not depth_valid:
                corresponding_valid = False
            safe = (
                corresponding_valid
                and pose_valid
                and eff_label in RECOVERED_LABELS
                and not fall_cond
                and not intrusion_cond
                and not near_cond
            )
            if safe:
                self.safe_count += 1
            else:
                self.safe_count = 0

            if self.safe_count >= n:
                self.active_alarm = None
                self.safe_count = 0
                return self._output(
                    pose_label=eff_label,
                    pose_conf=eff_conf,
                    depth_score=valid_depth,
                    is_near=is_near,
                    alarm_level="NONE",
                    transition_reason="resolved",
                    timestamp=ts,
                )

            return self._output(
                pose_label=eff_label,
                pose_conf=eff_conf,
                depth_score=valid_depth,
                is_near=is_near,
                alarm_level="NONE",
                transition_reason="active_hold",
                timestamp=ts,
            )

        in_cooldown = (
            self.last_trigger_ts is not None
            and (ts - self.last_trigger_ts) < cfg.cooldown_sec
        )
        if in_cooldown and not (high and self.last_trigger_level == "WARN"):
            return self._output(
                pose_label=eff_label,
                pose_conf=eff_conf,
                depth_score=valid_depth,
                is_near=is_near,
                alarm_level="NONE",
                transition_reason="cooldown",
                timestamp=ts,
            )

        if high:
            causes = set()
            if self.fall_count >= n:
                causes.add("fall")
            if self.intrusion_count >= n:
                causes.add("intrusion")
            reason = "fall_confirmed" if self.fall_count >= n else "intrusion_confirmed"
            event_id = str(uuid.uuid4())
            self.active_alarm = {
                "level": "HIGH",
                "event_id": event_id,
                "causes": causes,
            }
            self.safe_count = 0
            self.last_trigger_ts = ts
            self.last_trigger_level = "HIGH"
            out = self._output(
                pose_label=eff_label,
                pose_conf=eff_conf,
                depth_score=valid_depth,
                is_near=is_near,
                alarm_level="HIGH",
                transition_reason=reason,
                timestamp=ts,
            )
            out["event_id"] = event_id
            return out

        if warn:
            warn_label = eff_label
            warn_conf = eff_conf
            if eff_label in HIGH_RISK_LABELS:
                warn_label = "unknown"
                warn_conf = 0.0
            event_id = str(uuid.uuid4())
            self.active_alarm = {
                "level": "WARN",
                "event_id": event_id,
                "causes": {"near"},
            }
            self.safe_count = 0
            self.last_trigger_ts = ts
            self.last_trigger_level = "WARN"
            out = self._output(
                pose_label=warn_label,
                pose_conf=warn_conf,
                depth_score=valid_depth,
                is_near=is_near,
                alarm_level="WARN",
                transition_reason="near_confirmed",
                timestamp=ts,
            )
            out["event_id"] = event_id
            return out

        return self._output(
            pose_label=eff_label,
            pose_conf=eff_conf,
            depth_score=valid_depth,
            is_near=is_near,
            alarm_level="NONE",
            transition_reason="observation",
            timestamp=ts,
        )
