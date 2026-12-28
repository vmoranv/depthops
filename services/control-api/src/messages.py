from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

HEARTBEAT_TTL = timedelta(seconds=15)
EventId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]


class ArmingRequest(BaseModel):
    is_armed: bool
    enter_thresh: float = Field(ge=0, le=1)
    exit_thresh: float = Field(ge=0, le=1)
    consecutive_frames: int = Field(default=3, ge=1, le=30)
    cooldown_sec: int = Field(default=10, ge=0, le=3600)
    config_version: int | None = Field(default=None, strict=True, ge=1, le=2**63 - 1)

    @model_validator(mode="after")
    def validate_hysteresis(self) -> ArmingRequest:
        if self.enter_thresh <= self.exit_thresh:
            raise ValueError("enter_thresh must be greater than exit_thresh")
        return self


class FeedbackRequest(BaseModel):
    state: Literal["IDLE", "WARN", "ALERT"]
    text: str = Field(min_length=1, max_length=500)
    event_id: EventId | None = None


class DeviceMessage(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    device_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    timestamp: AwareDatetime
    model_version: str | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_timestamp(cls, value: object) -> datetime:
        if not isinstance(value, str) or "T" not in value:
            raise ValueError("timestamp must be an RFC 3339 date-time string")
        return datetime.fromisoformat(value)


class Heartbeat(DeviceMessage):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["ONLINE", "OFFLINE", "DEGRADED"]
    fps: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    uptime_sec: float = Field(ge=0)
    config_version: int | None = Field(default=None, ge=1, le=2**63 - 1)
    provider: str | None = None

    @model_validator(mode="after")
    def validate_time(self) -> Heartbeat:
        now = datetime.now(timezone.utc)
        if self.timestamp > now + HEARTBEAT_TTL:
            raise ValueError("heartbeat timestamp is in the future")
        if self.timestamp <= now - HEARTBEAT_TTL:
            self.status = "OFFLINE"
        return self


class VisionEvent(DeviceMessage):
    schema_version: Literal["1.0"]
    event_id: EventId
    pose_label: Literal["normal", "bend", "fall", "intrusion", "unknown"]
    pose_conf: float = Field(ge=0, le=1)
    depth_score: float | None = Field(ge=0, le=1)
    is_near: bool
    alarm_level: Literal["NONE", "WARN", "HIGH"]
    armed: bool
    config_version: int | None = Field(default=None, ge=1, le=2**63 - 1)
    snapshot_path: str | None = None
    calibration_version: str | None = None
    failure_reason: str | None = None
    transition_reason: str | None = None
    consecutive_count: int | None = Field(default=None, ge=0)
    cooldown_remaining: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_event(self) -> VisionEvent:
        path = self.snapshot_path
        if path is not None and (
            any(char in path for char in ("\\", ":", "\0"))
            or any(part in ("", ".", "..") for part in path.split("/"))
        ):
            raise ValueError("snapshot_path must be a relative path")
        if self.is_near and self.depth_score is None:
            raise ValueError("near requires a depth score")
        if self.alarm_level != "NONE":
            if self.config_version is None:
                raise ValueError("alarm requires config_version")
            event_id = str(UUID(self.event_id))
            if self.event_id.lower() != event_id:
                raise ValueError("alarm requires a hyphenated UUID")
            self.event_id = event_id
            abnormal = self.pose_label in {"fall", "intrusion"}
            if self.alarm_level == "HIGH" and not abnormal:
                raise ValueError("HIGH requires fall or intrusion")
            if self.alarm_level == "WARN" and (abnormal or not self.is_near):
                raise ValueError("WARN requires a near-only event")
        return self
