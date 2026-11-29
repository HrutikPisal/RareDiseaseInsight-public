"""Contextual retrieval — LLM-generated chunk prefixes at ingestion time."""

from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings

logger = logging.getLogger(__name__)

STRUCTURED_SOURCES = frozenset({"clinicaltrials", "orphanet", "nord", "fda"})


def _generate_prefix(document_title: str, source: str, chunk_text: str) -> str:
    settings = get_settings()
    prompt = (
        "Write 1-2 sentences situating this chunk within its source document. "
        "Be factual and concise. Do not answer a question.\n\n"
        f"Source: {source}\n"
        f"Title: {document_title[:200]}\n"
        f"Chunk excerpt: {chunk_text[:600]}"
    )
    try:
        from tools.nvidia_chat import helper_chat, message_text

        llm, _provider = helper_chat(settings, max_tokens=120)
        if llm is not None:
            return message_text(llm.invoke(prompt))
        if settings.gemini_api_keys():
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=settings.gemini_model,
                google_api_key=settings.gemini_api_keys()[0],
                max_output_tokens=120,
                temperature=0,
            )
            return llm.invoke(prompt).content.strip()
    except Exception as exc:
        logger.warning("[contextualize] Prefix generation failed: %s", exc)
    return f"This chunk is from {source} document '{document_title[:80]}'."


def apply_contextual_prefixes(chunks: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """Add contextual_prefix and embed-ready text when flag enabled."""
    settings = get_settings()
    if not settings.contextual_retrieval_enabled:
        return chunks
    if source in STRUCTURED_SOURCES:
        return chunks

    out: list[dict] = []
    for chunk in chunks:
        title = chunk.get("title") or chunk.get("disease_name") or source
        text = chunk.get("text", "")
        prefix = _generate_prefix(title, source, text)
        embed_text = f"{prefix}\n\n{text}"
        updated = dict(chunk)
        updated["contextual_prefix"] = prefix
        updated["text"] = embed_text
        updated["raw_text"] = text
        out.append(updated)

    logger.info("[contextualize] Applied prefixes to %d chunks (%s)", len(out), source)
    return out
