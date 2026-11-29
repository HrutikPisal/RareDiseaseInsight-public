"""Langfuse client singleton with no-op fallback when disabled."""

from __future__ import annotations

import logging
import os
from typing import Any

from config.settings import get_settings

logger = logging.getLogger(__name__)

_langfuse_client: Any | None = None
_langfuse_checked = False


def _apply_env_from_settings() -> None:
    """Ensure Langfuse SDK reads credentials (import after load_dotenv)."""
    settings = get_settings()
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    host = settings.langfuse_host.rstrip("/")
    os.environ.setdefault("LANGFUSE_HOST", host)
    os.environ.setdefault("LANGFUSE_BASE_URL", host)
    if settings.langfuse_release:
        os.environ.setdefault("LANGFUSE_RELEASE", settings.langfuse_release)
    if settings.langfuse_environment:
        os.environ.setdefault("LANGFUSE_TRACING_ENVIRONMENT", settings.langfuse_environment)


def is_tracing_enabled() -> bool:
    settings = get_settings()
    if not settings.langfuse_enabled:
        return False
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def _quiet_langfuse_propagation_warnings() -> None:
    """LangGraph metadata fields are non-string; Langfuse drops them and logs loudly."""
    logging.getLogger("langfuse").setLevel(logging.ERROR)


def get_langfuse() -> Any | None:
    """Return Langfuse client or None when tracing is disabled."""
    global _langfuse_client, _langfuse_checked
    if _langfuse_checked:
        return _langfuse_client

    _langfuse_checked = True
    if not is_tracing_enabled():
        return None

    _quiet_langfuse_propagation_warnings()
    _apply_env_from_settings()
    try:
        from langfuse import Langfuse
        from langfuse.span_filter import is_default_export_span

        settings = get_settings()

        def _should_export_span(span: Any) -> bool:
            # SDK v4+ filters non-LLM spans by default; keep Langfuse + custom rdi spans.
            if is_default_export_span(span):
                return True
            scope = getattr(span.instrumentation_scope, "name", "") or ""
            return scope.startswith("langfuse") or "rdi" in scope.lower()

        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host.rstrip("/"),
            should_export_span=_should_export_span,
        )
        return _langfuse_client
    except Exception as exc:
        logger.warning("[observability] Langfuse init failed: %s", exc)
        return None


def get_client() -> Any | None:
    """Langfuse SDK v4 recommended accessor."""
    if not is_tracing_enabled():
        return None
    _apply_env_from_settings()
    try:
        from langfuse import get_client as _get_client

        return _get_client()
    except Exception as exc:
        logger.debug("[observability] get_client failed: %s", exc)
        return get_langfuse()


def flush_traces() -> None:
    client = get_client() or get_langfuse()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:
        logger.debug("[observability] Langfuse flush failed: %s", exc)
