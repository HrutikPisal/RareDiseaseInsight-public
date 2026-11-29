"""Query trace lifecycle and thread-safe trace_id propagation."""

from __future__ import annotations

import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from observability.langfuse_client import get_client, is_tracing_enabled
from observability.redact import redact_payload

_trace_id_var: ContextVar[str | None] = ContextVar("trace_id", default=None)
_propagate_ctx: Any = None

TRACE_NAME = "rare-disease-query"
TRACE_TAGS = ("app:rare-disease-insight", "feature:query")


def set_trace_id(trace_id: str | None) -> None:
    _trace_id_var.set(trace_id)


def get_trace_id() -> str | None:
    return _trace_id_var.get()


@dataclass
class QueryTrace:
    """Root trace for a single user query."""

    trace_id: str
    started_at: float = field(default_factory=time.perf_counter)
    _span_ctx: Any = field(default=None, repr=False)
    _span: Any = field(default=None, repr=False)
    _propagate_ctx: Any = field(default=None, repr=False)
    _enabled: bool = True

    @classmethod
    def start(
        cls,
        name: str = TRACE_NAME,
        input_data: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        extra_tags: list[str] | None = None,
    ) -> QueryTrace:
        global _propagate_ctx

        if not is_tracing_enabled():
            trace_id = str(uuid.uuid4())
            set_trace_id(trace_id)
            return cls(trace_id=trace_id, _enabled=False)

        client = get_client()
        if client is None:
            trace_id = str(uuid.uuid4())
            set_trace_id(trace_id)
            return cls(trace_id=trace_id, _enabled=False)

        from langfuse import propagate_attributes

        tags = list(TRACE_TAGS)
        if extra_tags:
            tags.extend(extra_tags)
        propagate_kwargs: dict[str, Any] = {"trace_name": name, "tags": tags}
        if session_id:
            propagate_kwargs["session_id"] = session_id[:128]

        # Trace-level correlating attributes (SDK v4 best practice).
        propagate_ctx = propagate_attributes(**propagate_kwargs)
        propagate_ctx.__enter__()
        _propagate_ctx = propagate_ctx

        # Explicit trace input: user question only (not all handler args).
        trace_input = redact_payload(input_data or {})
        span_ctx = client.start_as_current_observation(
            as_type="span",
            name=name,
            input=trace_input,
        )
        span = span_ctx.__enter__()
        trace_id = getattr(span, "trace_id", None) or str(uuid.uuid4())
        set_trace_id(trace_id)

        return cls(
            trace_id=trace_id,
            _span_ctx=span_ctx,
            _span=span,
            _propagate_ctx=propagate_ctx,
        )

    def finish(
        self,
        output: dict[str, Any] | None = None,
        *,
        error: str | None = None,
    ) -> None:
        global _propagate_ctx

        if self._enabled and self._span is not None:
            duration_ms = int((time.perf_counter() - self.started_at) * 1000)
            metadata = {
                "duration_ms": str(duration_ms),
            }
            if error:
                metadata["error"] = error[:500]

            try:
                if output is not None:
                    self._span.update(
                        output=redact_payload(output),
                        metadata=metadata,
                    )
                elif metadata:
                    self._span.update(metadata=metadata)
                if error:
                    self._span.update(level="ERROR")
            except Exception:
                pass
            finally:
                if self._span_ctx is not None:
                    try:
                        self._span_ctx.__exit__(None, None, None)
                    except Exception:
                        pass
                self._span_ctx = None
                self._span = None

        if self._propagate_ctx is not None:
            try:
                self._propagate_ctx.__exit__(None, None, None)
            except Exception:
                pass
            self._propagate_ctx = None
            _propagate_ctx = None

    @property
    def duration_ms(self) -> int:
        return int((time.perf_counter() - self.started_at) * 1000)
