"""Redis-backed index of recent query traces for admin UI."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from db.redis_client import RedisStore

logger = logging.getLogger(__name__)

TRACES_RECENT_KEY = "rdi:traces:recent"
MAX_RECENT_TRACES = 200


def record_trace_index(
    redis: RedisStore | None,
    *,
    trace_id: str,
    question: str,
    status: str,
    llm_provider: str | None,
    duration_ms: int,
    query_route: str | None = None,
    agent_metrics: list[dict[str, Any]] | None = None,
) -> None:
    if redis is None or not trace_id:
        return
    agent_summary = {}
    if agent_metrics:
        for m in agent_metrics:
            name = m.get("agent", "unknown")
            agent_summary[name] = {
                "duration_ms": m.get("duration_ms"),
                "success": m.get("success"),
                "llm_model": m.get("llm_model"),
            }
    entry = {
        "trace_id": trace_id,
        "question": question[:200],
        "status": status,
        "llm_provider": llm_provider,
        "duration_ms": duration_ms,
        "created_at": int(time.time()),
        "query_route": query_route,
        "agent_summary": agent_summary,
    }
    try:
        redis.client.lpush(TRACES_RECENT_KEY, json.dumps(entry))
        redis.client.ltrim(TRACES_RECENT_KEY, 0, MAX_RECENT_TRACES - 1)
    except Exception as exc:
        logger.debug("[trace_index] Failed to record trace: %s", exc)


def get_recent_traces(redis: RedisStore | None, limit: int = 50) -> list[dict[str, Any]]:
    if redis is None:
        return []
    try:
        raw_items = redis.client.lrange(TRACES_RECENT_KEY, 0, max(limit - 1, 0))
        traces: list[dict[str, Any]] = []
        for raw in raw_items:
            try:
                traces.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return traces
    except Exception as exc:
        logger.debug("[trace_index] Failed to read traces: %s", exc)
        return []
