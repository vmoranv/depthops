from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .messages import ArmingRequest, FeedbackRequest, Heartbeat, VisionEvent

DB_PATH = os.getenv("DB_PATH", "/data/db/guard.db")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(DB_PATH, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        yield db


def init_db() -> None:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with get_db() as db:
        db.executescript(
            """
            PRAGMA journal_mode=WAL;
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS alarms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                device_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                received_at TEXT NOT NULL,
                pose_label TEXT NOT NULL,
                pose_conf REAL NOT NULL,
                depth_score REAL,
                is_near INTEGER NOT NULL,
                alarm_level TEXT NOT NULL,
                armed INTEGER NOT NULL,
                snapshot_path TEXT,
                model_version TEXT,
                calibration_version TEXT,
                failure_reason TEXT,
                config_version INTEGER,
                handled INTEGER NOT NULL DEFAULT 0,
                raw_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS system_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                is_armed INTEGER NOT NULL DEFAULT 1,
                enter_thresh REAL NOT NULL DEFAULT 0.78,
                exit_thresh REAL NOT NULL DEFAULT 0.68,
                consecutive_frames INTEGER NOT NULL DEFAULT 3,
                cooldown_sec INTEGER NOT NULL DEFAULT 10,
                config_version INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS device_status (
                device_id TEXT PRIMARY KEY,
                last_seen TEXT NOT NULL,
                fps REAL NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                model_version TEXT,
                uptime_sec REAL NOT NULL DEFAULT 0,
                config_version INTEGER,
                provider TEXT
            );
            CREATE TABLE IF NOT EXISTS feedback_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                event_id TEXT,
                state TEXT NOT NULL,
                text TEXT NOT NULL,
                success INTEGER NOT NULL,
                error TEXT
            );
            """
        )
        migrate_schema(db)
        if db.execute("SELECT 1 FROM system_config WHERE id = 1").fetchone():
            return
        config = ArmingRequest(
            is_armed=True,
            enter_thresh=float(os.getenv("DEPTH_ENTER_THRESHOLD", "0.78")),
            exit_thresh=float(os.getenv("DEPTH_EXIT_THRESHOLD", "0.68")),
            consecutive_frames=int(os.getenv("ALARM_CONSECUTIVE_FRAMES", "3")),
            cooldown_sec=int(os.getenv("ALARM_COOLDOWN_SEC", "10")),
        )
        db.execute(
            """
            INSERT INTO system_config
            (id, is_armed, enter_thresh, exit_thresh, consecutive_frames, cooldown_sec, updated_at)
            VALUES (1, :is_armed, :enter_thresh, :exit_thresh, :consecutive_frames, :cooldown_sec, :updated_at)
            """,
            {**config.model_dump(), "updated_at": utc_now()},
        )


def migrate_schema(db: sqlite3.Connection) -> None:
    # Existing volumes used a mandatory depth value, even without calibration.
    columns = {row["name"]: row for row in db.execute("PRAGMA table_info(alarms)")}
    if columns["depth_score"]["notnull"]:
        db.execute("ALTER TABLE alarms RENAME COLUMN depth_score TO old_depth")
        db.execute("ALTER TABLE alarms ADD COLUMN depth_score REAL")
        db.execute("UPDATE alarms SET depth_score = old_depth")
        db.execute("ALTER TABLE alarms DROP COLUMN old_depth")
    if "failure_reason" not in columns:
        db.execute("ALTER TABLE alarms ADD COLUMN failure_reason TEXT")
    if "config_version" not in columns:
        db.execute("ALTER TABLE alarms ADD COLUMN config_version INTEGER")
    if "config_version" not in {
        row[1] for row in db.execute("PRAGMA table_info(system_config)")
    }:
        db.execute(
            "ALTER TABLE system_config ADD COLUMN config_version INTEGER NOT NULL DEFAULT 1"
        )
    if "event_id" not in {
        row[1] for row in db.execute("PRAGMA table_info(feedback_logs)")
    }:
        db.execute("ALTER TABLE feedback_logs ADD COLUMN event_id TEXT")
    if "provider" not in {
        row[1] for row in db.execute("PRAGMA table_info(device_status)")
    }:
        db.execute("ALTER TABLE device_status ADD COLUMN provider TEXT")
    if "config_version" not in {
        row[1] for row in db.execute("PRAGMA table_info(device_status)")
    }:
        db.execute("ALTER TABLE device_status ADD COLUMN config_version INTEGER")


def store_alarm(event: VisionEvent, raw_json: str) -> bool:
    if not event.armed or event.alarm_level == "NONE":
        return False
    with get_db() as db:
        # Reserve the write lock before reading the authoritative arming state.
        db.execute("BEGIN IMMEDIATE")
        config = db.execute(
            "SELECT is_armed, config_version FROM system_config WHERE id = 1"
        ).fetchone()
        if not config["is_armed"]:
            return False
        if event.config_version != config["config_version"]:
            return False
        result = db.execute(
            """
            INSERT INTO alarms
            (event_id, device_id, timestamp, received_at, pose_label, pose_conf,
             depth_score, is_near, alarm_level, armed, snapshot_path,
             model_version, calibration_version, failure_reason, config_version, raw_json)
            VALUES (:event_id, :device_id, :timestamp, :received_at, :pose_label, :pose_conf,
                    :depth_score, :is_near, :alarm_level, :armed, :snapshot_path,
                    :model_version, :calibration_version, :failure_reason, :config_version, :raw_json)
            ON CONFLICT(event_id) DO NOTHING
            """,
            {
                **event.model_dump(mode="json"),
                "received_at": utc_now(),
                "raw_json": raw_json,
            },
        )
        return result.rowcount == 1


def store_heartbeat(heartbeat: Heartbeat) -> bool:
    with get_db() as db:
        result = db.execute(
            """
            INSERT INTO device_status
            (device_id, last_seen, fps, latency_ms, status, model_version, uptime_sec, config_version, provider)
            VALUES (:device_id, :timestamp, :fps, :latency_ms, :status, :model_version, :uptime_sec, :config_version, :provider)
            ON CONFLICT(device_id) DO UPDATE SET
                last_seen=excluded.last_seen, fps=excluded.fps,
                latency_ms=excluded.latency_ms, status=excluded.status,
                model_version=excluded.model_version, uptime_sec=excluded.uptime_sec,
                config_version=excluded.config_version,
                provider=excluded.provider
            WHERE julianday(excluded.last_seen) > coalesce(julianday(device_status.last_seen), 0)
            """,
            heartbeat.model_dump(mode="json"),
        )
        return result.rowcount == 1


def get_feedback_for_event(
    db: sqlite3.Connection, event_id: str
) -> dict[str, object] | None:
    row = db.execute(
        """
        SELECT state, success, error, created_at
        FROM feedback_logs
        WHERE event_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (event_id,),
    ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["success"] = bool(result["success"])
    return result


def record_feedback(request: FeedbackRequest, error: str | None) -> None:
    with get_db() as db:
        db.execute(
            """
            INSERT INTO feedback_logs (created_at, event_id, state, text, success, error)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now(),
                request.event_id,
                request.state,
                request.text,
                error is None,
                error,
            ),
        )
