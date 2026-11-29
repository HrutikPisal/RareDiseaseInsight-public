"""Span and generation helpers for pipeline instrumentation."""

from __future__ import annotations

import functools
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

from observability.langfuse_client import get_client, is_tracing_enabled
from observability.redact import redact_payload
from observability.trace_context import get_trace_id

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def stringify_metadata(data: dict[str, Any]) -> dict[str, str]:
    """Langfuse metadata must be dict[str, str] with values <= 200 chars."""
    out: dict[str, str] = {}
    for key, value in data.items():
        text = str(value)
        out[str(key)] = text[:200]
    return out


def _trace_context() -> dict[str, str] | None:
    trace_id = get_trace_id()
    if trace_id:
        return {"trace_id": trace_id}
    return None


@contextmanager
def traced_span(
    name: str,
    *,
    input_data: dict[str, Any] | None = None,
    as_type: str = "span",
) -> Iterator[dict[str, Any]]:
    """Open a Langfuse observation; yields a mutable metadata dict for updates."""
    metadata: dict[str, Any] = {}
    if not is_tracing_enabled():
        yield metadata
        return

    client = get_client()
    if client is None:
        yield metadata
        return

    started = time.perf_counter()
    trace_ctx = _trace_context()
    kwargs: dict[str, Any] = {"as_type": as_type, "name": name}
    if input_data is not None:
        kwargs["input"] = redact_payload(input_data)
    if trace_ctx:
        kwargs["trace_context"] = trace_ctx

    try:
        with client.start_as_current_observation(**kwargs) as span:
            yield metadata
            duration_ms = int((time.perf_counter() - started) * 1000)
            metadata["duration_ms"] = duration_ms
            span.update(metadata=stringify_metadata(metadata))
    except Exception:
        logger.exception("traced span %s failed", name)
        raise


@contextmanager
def traced_retriever(
    name: str,
    *,
    input_data: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Retriever-type observation for search/fetch steps."""
    with traced_span(name, input_data=input_data, as_type="retriever") as meta:
        yield meta


def langchain_callbacks() -> list[Any]:
    """LangChain/LangGraph CallbackHandler within active trace context."""
    if not is_tracing_enabled():
        return []
    try:
        from langfuse.langchain import CallbackHandler

        trace_ctx = _trace_context()
        if trace_ctx:
            return [CallbackHandler(trace_context=trace_ctx)]
        return [CallbackHandler()]
    except Exception:
        return []


def record_guardrail_event(name: str, detail: str | None = None) -> None:
    """Record guardrail firing on the active Langfuse observation (metadata only)."""
    if not is_tracing_enabled():
        return
    client = get_client()
    if client is None:
        return
    try:
        meta = {"guardrail_triggered": name[:200]}
        if detail:
            meta["guardrail_detail"] = detail[:200]
        with traced_span("guardrail", input_data=meta) as _:
            pass
    except Exception:
        logger.debug("record_guardrail_event failed for %s", name)


def langgraph_config() -> dict[str, Any]:
    """RunnableConfig for LangGraph with Langfuse callbacks."""
    callbacks = langchain_callbacks()
    if not callbacks:
        return {}
    return {"callbacks": callbacks}


def invoke_with_trace(chain: Any, payload: dict[str, Any]) -> Any:
    """Invoke a LangChain runnable with Langfuse callbacks (captures tokens/model)."""
    config = langgraph_config()
    if config:
        return chain.invoke(payload, config=config)
    return chain.invoke(payload)


def observe(name: str | None = None, **kwargs: Any) -> Callable[[F], F]:
    """Re-export Langfuse @observe when tracing enabled; no-op otherwise."""
    if not is_tracing_enabled():
        def noop_decorator(fn: F) -> F:
            return fn

        if name is not None or kwargs:
            return noop_decorator
        return noop_decorator  # type: ignore[return-value]

    from langfuse import observe as lf_observe

    return lf_observe(name=name, **kwargs)  # type: ignore[return-value]
