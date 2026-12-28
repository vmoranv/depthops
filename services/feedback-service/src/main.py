from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Guard Feedback Adapter", version="0.1.0")
last_feedback: dict[str, Any] = {
    "state": "IDLE",
    "text": "系统待机",
    "event_id": None,
    "updated_at": None,
}


class FeedbackRequest(BaseModel):
    state: Literal["IDLE", "WARN", "ALERT"]
    text: str = Field(min_length=1, max_length=500)
    event_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@app.get("/health")
@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok", "timestamp": utc_now()}


@app.get("/api/feedback/state")
async def get_feedback_state() -> dict[str, Any]:
    return last_feedback


@app.post("/api/feedback")
async def set_feedback(request: FeedbackRequest) -> dict[str, Any]:
    last_feedback.update({**request.model_dump(), "updated_at": utc_now()})
    return {"accepted": True, **last_feedback}
