"""
Typed decision API client (TypeSafe Jev /decide or Laya Studio /v1/systemone).

Fail-open: returns None when disabled, unconfigured, or on HTTP errors.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

from config.settings import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_BASE = "https://jevtypesafeai.com/api/v1"


def jev_configured(settings: Settings | None = None) -> bool:
    settings = settings or get_settings()
    return bool(settings.jev_enabled and settings.jev_api_key)


def decide(
    state: str | dict[str, Any] | list[Any],
    questions: dict[str, dict[str, Any]],
    *,
    model: str | None = None,
    settings: Settings | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, Any] | None:
    """
    Call Jev /decide. questions values are typed question specs (choice, noul, score).
    """
    settings = settings or get_settings()
    if not jev_configured(settings):
        return None

    path = settings.jev_api_path.strip().lstrip("/")
    url = f"{settings.jev_base_url.rstrip('/')}/{path}"
    payload: dict[str, Any] = {
        "state": state,
        "questions": questions,
        "model": model or settings.jev_model,
    }
    headers = {
        "Authorization": f"Bearer {settings.jev_api_key}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout_sec)
        if resp.status_code >= 400:
            logger.warning("[jev_client] HTTP %s: %s", resp.status_code, resp.text[:300])
            return None
        return resp.json()
    except Exception as exc:
        logger.warning("[jev_client] request failed: %s", exc)
        return None


def noul_yes(answer_block: dict[str, Any] | None, *, min_prob: float = 0.5) -> bool | None:
    if not answer_block or "noul" not in answer_block:
        return None
    try:
        return float(answer_block["noul"]) >= min_prob
    except (TypeError, ValueError):
        return None


def choice_value(answer_block: dict[str, Any] | None) -> str | None:
    if not answer_block:
        return None
    choice = answer_block.get("choice")
    if isinstance(choice, str):
        return choice
    return None
