from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI

DEVICE_ID = os.getenv("DEVICE_ID", "cam01")
INPUT_MODE = os.getenv("INPUT_MODE", "file")
TARGET_FPS = float(os.getenv("TARGET_FPS", "5"))
STARTED_AT = time.monotonic()

app = FastAPI(title="Guard Vision Service", version="0.1.0")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@app.get("/health")
@app.get("/healthz")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device_id": DEVICE_ID,
        "input_mode": INPUT_MODE,
        "model_loaded": False,
        "ready": False,
        "provider": None,
        "mode": "bootstrap-stub",
        "timestamp": utc_now(),
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    return {
        "device_id": DEVICE_ID,
        "target_fps": TARGET_FPS,
        "processed_frames": 0,
        "last_latency_ms": None,
        "provider": None,
        "uptime_sec": round(time.monotonic() - STARTED_AT, 2),
        "timestamp": utc_now(),
    }


@app.get("/api/state")
async def state() -> dict[str, Any]:
    return {
        "device_id": DEVICE_ID,
        "pose_label": "unknown",
        "pose_conf": 0,
        "depth_score": None,
        "is_near": False,
        "alarm_level": "NONE",
        "timestamp": utc_now(),
    }
