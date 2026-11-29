"""Cached /health assembly (avoids repeated Qdrant/Chroma probes on every poll)."""

from __future__ import annotations

import time
from typing import Any, Callable

_CACHE_TTL_SEC = 30.0
_cache: dict[str, Any] = {"at": 0.0, "payload": None}


def get_cached_health(build: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    now = time.monotonic()
    if _cache["payload"] is not None and now - _cache["at"] < _CACHE_TTL_SEC:
        return dict(_cache["payload"])
    payload = build()
    _cache["at"] = now
    _cache["payload"] = payload
    return dict(payload)
