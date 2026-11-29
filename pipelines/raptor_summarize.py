"""RAPTOR hierarchical summarization for long documents (flag-gated)."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from config.settings import get_settings

logger = logging.getLogger(__name__)

MAX_LEVELS = 3


def _estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return len(text) // 4


def _summarize_cluster(texts: list[str], title: str = "") -> str:
    settings = get_settings()
    combined = "\n\n".join(texts)[:6000]
    prompt = (
        "Summarize the following related text passages into a coherent paragraph "
        "preserving key medical facts, disease names, and treatments.\n\n"
        f"Document: {title[:120]}\n\n{combined}"
    )
    try:
        from tools.nvidia_chat import helper_chat, message_text

        llm, _provider = helper_chat(settings, max_tokens=400)
        if llm is not None:
            return message_text(llm.invoke(prompt))
    except Exception as exc:
        logger.warning("[raptor] Summarization failed: %s", exc)
    return combined[:1500]


def apply_raptor_hierarchy(chunks: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """
    Build summary nodes for long multi-chunk documents.
    Returns original leaf chunks plus summary_L1/L2 parent chunks.
    """
    settings = get_settings()
    if not settings.raptor_enabled or not chunks:
        return chunks
    min_tokens = settings.raptor_min_tokens
    if min_tokens <= 0:
        return chunks

    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        doc_id = chunk.get("doc_id") or chunk.get("chunk_id", "")
        by_doc[doc_id].append(chunk)

    output: list[dict[str, Any]] = []
    for doc_id, doc_chunks in by_doc.items():
        total_text = " ".join(c.get("raw_text") or c.get("text", "") for c in doc_chunks)
        if _estimate_tokens(total_text) < min_tokens:
            for c in doc_chunks:
                c.setdefault("raptor_level", "leaf")
            output.extend(doc_chunks)
            continue

        leaves = sorted(doc_chunks, key=lambda c: c.get("chunk_index", 0))
        for leaf in leaves:
            leaf["raptor_level"] = "leaf"
        output.extend(leaves)

        level_chunks = leaves
        for level in range(1, MAX_LEVELS + 1):
            if len(level_chunks) <= 1:
                break
            next_level: list[dict[str, Any]] = []
            cluster_size = 4
            for i in range(0, len(level_chunks), cluster_size):
                cluster = level_chunks[i : i + cluster_size]
                texts = [c.get("raw_text") or c.get("text", "") for c in cluster]
                title = cluster[0].get("title", doc_id)
                summary_text = _summarize_cluster(texts, title=title)
                summary_id = f"{doc_id}_raptor_L{level}_{i // cluster_size}"
                child_ids = [c.get("chunk_id", "") for c in cluster]
                summary_chunk = dict(cluster[0])
                summary_chunk.update(
                    {
                        "chunk_id": summary_id,
                        "text": summary_text,
                        "raptor_level": f"summary_L{level}",
                        "parent_chunk_id": doc_id,
                        "child_chunk_ids": child_ids,
                        "chunk_index": i // cluster_size,
                    }
                )
                next_level.append(summary_chunk)
                output.append(summary_chunk)
            level_chunks = next_level

        logger.info(
            "[raptor] Built hierarchy for %s: %d total nodes from %d leaves",
            doc_id,
            len([c for c in output if c.get("doc_id") == doc_id or doc_id in c.get("chunk_id", "")]),
            len(leaves),
        )

    return output
