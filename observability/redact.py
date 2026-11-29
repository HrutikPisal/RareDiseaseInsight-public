"""Sanitize payloads before sending to Langfuse."""

from __future__ import annotations

from typing import Any

MAX_TEXT_LEN = 2000
MAX_QUESTION_LEN = 500


def truncate_text(text: str | None, limit: int = MAX_TEXT_LEN) -> str:
    if not text:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} chars truncated]"


def redact_payload(data: Any) -> Any:
    """Recursively truncate long strings in trace payloads."""
    if isinstance(data, str):
        from services.input_guard import redact_phi

        text, _ = redact_phi(data)
        return truncate_text(text)
    if isinstance(data, dict):
        return {k: redact_payload(v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_payload(item) for item in data[:50]]
    return data
