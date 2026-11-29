"""OpenAI-compatible client for NVIDIA NIM hosted chat models."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from config.settings import Settings

_PLACEHOLDER_PREFIXES = ("your-", "nvapi-your", "sk-your")


def nvidia_configured(settings: Settings) -> bool:
    key = (settings.nvidia_api_key or "").strip()
    if not key:
        return False
    lower = key.lower()
    return not any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def nvidia_chat(
    settings: Settings,
    *,
    model: str,
    max_tokens: int | None = None,
    temperature: float = 0,
) -> ChatOpenAI:
    """Chat client for integrate.api.nvidia.com. Thinking is off so replies stay in content."""
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "api_key": settings.nvidia_api_key,
        "base_url": settings.nvidia_base_url,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return ChatOpenAI(**kwargs)


def helper_chat(settings: Settings, *, max_tokens: int) -> tuple[BaseChatModel | None, str]:
    """Fast model for routing, JSON extraction, and yes/no checks."""
    if nvidia_configured(settings):
        return (
            nvidia_chat(
                settings,
                model=settings.nvidia_fast_model,
                max_tokens=max_tokens,
            ),
            "nvidia",
        )

    if settings.anthropic_api_key and not settings.anthropic_api_key.lower().startswith("your-"):
        from langchain_anthropic import ChatAnthropic

        return (
            ChatAnthropic(
                model=settings.haiku_model,
                temperature=0,
                max_tokens=max_tokens,
                api_key=settings.anthropic_api_key,
            ),
            "anthropic",
        )

    if settings.openai_api_key and not settings.openai_api_key.startswith("sk-your"):
        return (
            ChatOpenAI(
                model=settings.openai_chat_model,
                temperature=0,
                max_tokens=max_tokens,
                api_key=settings.openai_api_key,
            ),
            "openai",
        )

    return None, "none"


def message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content or "").strip()
