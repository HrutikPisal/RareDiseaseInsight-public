"""User feedback scores on Langfuse traces (explicit thumbs)."""

from __future__ import annotations

import logging
from typing import Any

from observability.langfuse_client import flush_traces, get_client, is_tracing_enabled

logger = logging.getLogger(__name__)

USER_THUMBS_SCORE = "user-thumbs"


def record_user_thumbs(
    trace_id: str,
    *,
    positive: bool,
    comment: str | None = None,
) -> bool:
    """Attach a boolean thumbs score to a trace. Returns False if Langfuse unavailable."""
    if not trace_id or not is_tracing_enabled():
        return False
    client = get_client()
    if client is None:
        return False
    try:
        kwargs: dict[str, Any] = {
            "trace_id": trace_id,
            "name": USER_THUMBS_SCORE,
            "value": 1 if positive else 0,
            "data_type": "BOOLEAN",
        }
        if comment:
            kwargs["comment"] = comment[:500]
        if hasattr(client, "create_score"):
            client.create_score(**kwargs)
        elif hasattr(client, "score"):
            client.score(**kwargs)
        else:
            return False
        flush_traces()
        return True
    except Exception as exc:
        logger.warning("[feedback] Langfuse score failed: %s", exc)
        return False
