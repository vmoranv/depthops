from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import paho.mqtt.client as mqtt
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect

from .messages import (
    HEARTBEAT_TTL,
    ArmingRequest,
    FeedbackRequest,
    Heartbeat,
    VisionEvent,
)
from .storage import (
    get_db,
    get_feedback_for_event,
    init_db,
    record_feedback,
    store_alarm,
    store_heartbeat,
    utc_now,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("control-api")

SNAPSHOT_ROOT = Path(os.getenv("SNAPSHOT_ROOT", "/data/snapshots"))
MQTT_HOST = os.getenv("MQTT_HOST", "mqtt-broker")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))
MQTT_TOPIC_PREFIX = os.getenv("MQTT_EVENT_TOPIC_PREFIX", "guard").strip("/")
FEEDBACK_URL = os.getenv("FEEDBACK_URL", "http://feedback-service:9000").rstrip("/")


class ConnectionManager:
    def __init__(self) -> None:
        self.connections: set[WebSocket] = set()
        self.lock = asyncio.Lock()
        self.sequence = 0

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self.lock:
            self.connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self.lock:
            self.connections.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self.lock:
            self.sequence += 1
            message = {"server_seq": self.sequence, **payload}
            stale: list[WebSocket] = []
            for websocket in self.connections:
                try:
                    await asyncio.wait_for(websocket.send_json(message), timeout=2)
                except Exception:
                    stale.append(websocket)
            for websocket in stale:
                self.connections.discard(websocket)


def on_connect(
    client: mqtt.Client, _userdata: Any, _flags: Any, reason_code: Any, _properties: Any
) -> None:
    if reason_code != 0:
        logger.error("MQTT connection failed with reason %s", reason_code)
        return
    client.subscribe(
        [
            (f"{MQTT_TOPIC_PREFIX}/+/event", MQTT_QOS),
            (f"{MQTT_TOPIC_PREFIX}/+/heartbeat", MQTT_QOS),
        ]
    )
    logger.info("connected to MQTT broker")


def ingest(message: mqtt.MQTTMessage) -> dict[str, Any] | None:
    prefix, device_id, kind = message.topic.rsplit("/", 2)
    if prefix != MQTT_TOPIC_PREFIX or kind not in {"event", "heartbeat"}:
        raise ValueError("unexpected topic")
    if kind == "heartbeat":
        heartbeat = Heartbeat.model_validate_json(message.payload)
        if heartbeat.device_id != device_id:
            raise ValueError("heartbeat device does not match topic")
        if not store_heartbeat(heartbeat):
            return None
        return {"type": "device_status", "data": heartbeat.model_dump(mode="json")}

    if message.retain:
        raise ValueError("retained event")
    event = VisionEvent.model_validate_json(message.payload)
    if event.device_id != device_id:
        raise ValueError("event device does not match topic")
    if event.alarm_level == "NONE":
        event_type = "state"
    elif store_alarm(event, message.payload.decode("utf-8")):
        event_type = "alarm"
    else:
        return None
    return {
        "type": event_type,
        "data": event.model_dump(mode="json", exclude_unset=True),
    }


def on_message(
    _client: mqtt.Client,
    submit: Callable[[dict[str, Any]], None],
    message: mqtt.MQTTMessage,
) -> None:
    try:
        event = ingest(message)
        if event is not None:
            submit(event)
    except UnicodeDecodeError:
        logger.warning("discarding MQTT message with invalid UTF-8")
    except ValueError:
        logger.warning("discarding invalid MQTT message on %s", message.topic)
    except sqlite3.Error:
        logger.exception("failed to persist MQTT message on %s", message.topic)


async def send_feedback(request: FeedbackRequest) -> dict[str, Any]:
    error = None
    try:
        response = await app.state.http.post(
            f"{FEEDBACK_URL}/api/feedback", json=request.model_dump(exclude_none=True)
        )
        response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        error = str(exc) or type(exc).__name__
        logger.warning("feedback service unavailable: %s", error)
    await asyncio.to_thread(record_feedback, request, error)
    return {"state": request.state, "success": error is None, "error": error}


async def notify_alarm(data: dict[str, Any]) -> None:
    text = {
        "fall": "检测到人员倒地，请及时查看。",
        "intrusion": "检测到禁区闯入，请及时查看。",
    }.get(data["pose_label"], "人员接近警戒范围，请保持安全距离。")
    request = FeedbackRequest(
        state="ALERT" if data["alarm_level"] == "HIGH" else "WARN",
        text=text,
        event_id=data["event_id"],
    )
    try:
        await send_feedback(request)
    except sqlite3.Error:
        logger.exception("failed to log feedback for %s", request.event_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    app.state.manager = ConnectionManager()
    recent_states: deque[str] = deque(maxlen=128)
    async with (
        httpx.AsyncClient(timeout=2, trust_env=False) as http,
        asyncio.TaskGroup() as tasks,
    ):
        app.state.http = http

        def dispatch(event: dict[str, Any]) -> None:
            if event["type"] == "state":
                event_id = event["data"]["event_id"]
                if event_id in recent_states:
                    return
                recent_states.append(event_id)
            tasks.create_task(app.state.manager.broadcast(event))
            if event["type"] == "alarm":
                tasks.create_task(notify_alarm(event["data"]))

        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            protocol=mqtt.MQTTv311,
            userdata=lambda event: loop.call_soon_threadsafe(dispatch, event),
        )
        app.state.mqtt = client
        client.on_connect = on_connect
        client.on_message = on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
        client.loop_start()
        try:
            yield
        finally:
            client.disconnect()
            await asyncio.to_thread(client.loop_stop)


app = FastAPI(title="Guard Control API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
@app.get("/healthz")
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mqtt_connected": app.state.mqtt.is_connected(),
        "timestamp": utc_now(),
    }


@app.get("/api/alarms")
def list_alarms(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    level: str | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    where: list[str] = []
    params: list[Any] = []
    if level:
        where.append("alarm_level = ?")
        params.append(level)
    if device_id:
        where.append("device_id = ?")
        params.append(device_id)
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    offset = (page - 1) * page_size
    with get_db() as db:
        db.execute("BEGIN")
        total = db.execute(
            f"SELECT COUNT(*) AS count FROM alarms{clause}", params
        ).fetchone()["count"]
        rows = db.execute(
            f"SELECT * FROM alarms{clause} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()
    return {
        "items": [dict(row) for row in rows],
        "page": page,
        "page_size": page_size,
        "total": total,
    }


@app.get("/api/alarms/{alarm_id}")
def get_alarm(alarm_id: int) -> dict[str, Any]:
    with get_db() as db:
        row = db.execute("SELECT * FROM alarms WHERE id = ?", (alarm_id,)).fetchone()
        feedback_result = get_feedback_for_event(db, row["event_id"]) if row else None
    if row is None:
        raise HTTPException(status_code=404, detail="alarm not found")
    alarm = dict(row)
    alarm["feedback"] = feedback_result
    return alarm


@app.post("/api/alarms/{alarm_id}/ack")
def acknowledge_alarm(alarm_id: int) -> dict[str, Any]:
    with get_db() as db:
        result = db.execute("UPDATE alarms SET handled = 1 WHERE id = ?", (alarm_id,))
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="alarm not found")
    return {"id": alarm_id, "handled": True}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    with get_db() as db:
        row = db.execute("SELECT * FROM system_config WHERE id = 1").fetchone()
    return dict(row)


@app.put("/api/config")
@app.post("/api/arming")
def update_arming(request: ArmingRequest) -> dict[str, Any]:
    with get_db() as db:
        result = db.execute(
            """
            UPDATE system_config
            SET is_armed = :is_armed, enter_thresh = :enter_thresh, exit_thresh = :exit_thresh,
                consecutive_frames = :consecutive_frames, cooldown_sec = :cooldown_sec,
                updated_at = :updated_at, config_version = config_version + 1
            WHERE id = 1 AND (:config_version IS NULL OR config_version = :config_version)
            """,
            {**request.model_dump(), "updated_at": utc_now()},
        )
        if not result.rowcount:
            raise HTTPException(status_code=409, detail="config_version conflict")
        return dict(db.execute("SELECT * FROM system_config WHERE id = 1").fetchone())


@app.get("/api/devices")
def list_devices() -> list[dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            """
            SELECT device_id, last_seen, fps, latency_ms, model_version, uptime_sec,
                   config_version, provider,
                   CASE WHEN julianday(last_seen) > julianday('now', ?) THEN status ELSE 'OFFLINE' END AS status
            FROM device_status ORDER BY device_id
            """,
            (f"-{HEARTBEAT_TTL.total_seconds()} seconds",),
        ).fetchall()
    return [dict(row) for row in rows]


@app.post("/api/feedback")
async def feedback(request: FeedbackRequest) -> dict[str, Any]:
    return await send_feedback(request)


@app.websocket("/ws/events")
async def events(websocket: WebSocket) -> None:
    manager = app.state.manager
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await manager.disconnect(websocket)
