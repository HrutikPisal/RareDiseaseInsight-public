"""
Thin LLM adapter — swap external provider APIs for an injected completion handler.

Use when API keys are unavailable: set LLM_ADAPTER=cursor and register a handler
that returns generated text (e.g. from a Cursor session). No .env provider keys
or template mocks are used on this path.

Usage (later, when testing):
  from tools.cursor_llm_adapter import LLMCompletionRequest, set_completion_handler

  def cursor_complete(req: LLMCompletionRequest) -> str:
      ...  # Cursor generates answer from req.prompt / context / question
      return answer

  set_completion_handler(cursor_complete)
  # then run pipeline with LLM_ADAPTER=cursor
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

CompletionHandler = Callable[["LLMCompletionRequest"], str]

_handler: CompletionHandler | None = None


@dataclass
class LLMCompletionRequest:
    """Payload passed to the adapter when synthesis would call an external LLM."""

    context: str
    question: str
    mode: str = "general"
    patient_context_block: str = ""
    trial_matches_block: str = ""
    prompt: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if not self.prompt:
            self.prompt = build_synthesis_prompt(self)


def build_synthesis_prompt(req: LLMCompletionRequest) -> str:
    """Format the same synthesis prompt the pipeline sends to external LLMs."""
    from tools.llm_synthesis import SYNTHESIS_PROMPTS

    template = SYNTHESIS_PROMPTS.get(req.mode, SYNTHESIS_PROMPTS["general"])
    payload: dict[str, str] = {
        "context": req.context,
        "question": req.question,
        "patient_context_block": req.patient_context_block or "",
        "trial_matches_block": req.trial_matches_block or "No structured trial match data available.",
    }
    return template.format(**payload)


def is_adapter_enabled() -> bool:
    from config.settings import get_settings

    return get_settings().llm_adapter == "cursor"


def is_handler_registered() -> bool:
    return _handler is not None


def set_completion_handler(handler: CompletionHandler | None) -> None:
    """Register or clear the function that produces LLM text (e.g. Cursor-generated)."""
    global _handler
    _handler = handler
    logger.debug("[cursor_llm_adapter] handler %s", "set" if handler else "cleared")


def get_completion_handler() -> CompletionHandler | None:
    return _handler


def complete(
    context: str,
    question: str,
    *,
    mode: str = "general",
    patient_context_block: str = "",
    trial_matches_block: str = "",
) -> dict[str, Any]:
    """
    Run synthesis via the injected handler. Does not call .env providers.

    Raises CursorLLMAdapterError if adapter is enabled but no handler is registered.
    """
    if _handler is None:
        raise CursorLLMAdapterError(
            "LLM_ADAPTER=cursor but no completion handler registered. "
            "Call set_completion_handler() before running the pipeline."
        )

    req = LLMCompletionRequest(
        context=context,
        question=question,
        mode=mode,
        patient_context_block=patient_context_block,
        trial_matches_block=trial_matches_block,
    )
    answer = _handler(req).strip()
    return {
        "answer": answer,
        "llm_provider": "cursor",
        "llm_model": "cursor-session",
        "llm_error": None,
    }


def try_complete(
    context: str,
    question: str,
    *,
    mode: str = "general",
    patient_context_block: str = "",
    trial_matches_block: str = "",
) -> dict[str, Any] | None:
    """
    Delegate to the adapter when LLM_ADAPTER=cursor.

    Returns None when adapter is disabled (pipeline uses .env providers unchanged).
    When enabled but no handler is registered, returns an error result without
    calling external APIs.
    """
    if not is_adapter_enabled():
        return None
    if _handler is None:
        logger.warning("[cursor_llm_adapter] enabled but no handler registered")
        return {
            "answer": (
                "Sorry, I couldn't generate an answer right now. Please try again in a moment."
            ),
            "llm_provider": None,
            "llm_error": (
                "LLM_ADAPTER=cursor but no completion handler registered. "
                "Call set_completion_handler() before running the pipeline."
            ),
        }
    return complete(
        context,
        question,
        mode=mode,
        patient_context_block=patient_context_block,
        trial_matches_block=trial_matches_block,
    )


class CursorLLMAdapterError(RuntimeError):
    """Raised when cursor adapter mode is active but not ready."""
