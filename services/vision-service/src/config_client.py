from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from typing import Any

from .state_machine import VisionConfig


class ConfigCache:
    def __init__(self, poll_interval: float = 2.0, stale_after: float = 6.0) -> None:
        self.poll_interval = float(poll_interval)
        self.stale_after = float(stale_after)
        self._config: VisionConfig | None = None
        self._last_ok: float | None = None

    @property
    def config(self) -> VisionConfig | None:
        return self._config

    @property
    def adopted_version(self) -> int | None:
        return None if self._config is None else self._config.config_version

    @property
    def last_ok(self) -> float | None:
        return self._last_ok

    def adopt(self, payload: dict[str, Any], now: float) -> VisionConfig:
        # SQLite-backed control APIs serialize the boolean column as 0 or 1.
        armed = payload.get("is_armed") if isinstance(payload, dict) else None
        if type(armed) is int and armed in (0, 1):
            payload = {**payload, "is_armed": bool(armed)}
        config = VisionConfig.from_mapping(payload)
        self._config = config
        self._last_ok = float(now)
        return config

    def is_fresh(self, now: float) -> bool:
        if self._config is None or self._last_ok is None:
            return False
        return (float(now) - self._last_ok) <= self.stale_after

    def seconds_since_refresh(self, now: float) -> float | None:
        if self._last_ok is None:
            return None
        return float(now) - self._last_ok


def fetch_config(url: str, timeout: float = 1.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config response must be a JSON object")
    return data


def poll_with_fetcher(
    cache: ConfigCache,
    fetcher: Callable[[], dict[str, Any]],
    now: float,
) -> tuple[VisionConfig | None, bool]:
    try:
        payload = fetcher()
        previous = cache.adopted_version
        config = cache.adopt(payload, now)
    except Exception:
        return None, False
    return config, previous != config.config_version


def poll_config(
    cache: ConfigCache,
    url: str,
    now: float,
    timeout: float = 1.0,
) -> tuple[VisionConfig | None, bool]:
    return poll_with_fetcher(cache, lambda: fetch_config(url, timeout=timeout), now)
