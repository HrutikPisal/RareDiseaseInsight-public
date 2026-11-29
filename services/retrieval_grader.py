"""Corrective RAG — pre-synthesis retrieval relevance grading."""

from __future__ import annotations

import logging
import math
from typing import Any, Literal

from config.settings import get_settings
from services.crag_evidence import (
    evidence_weight,
    find_conflicting_chunk_ids,
    jev_chunk_relevant,
)
from services.rerank import rerank_chunks
from tools.embedding_tool import embed_query, embed_texts

logger = logging.getLogger(__name__)

CragAction = Literal["proceed", "corrective", "abstain"]

CRAG_LLM_GRADE_TOP_N = 4


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _trust_weight(tier: int | None) -> float:
    if tier is None:
        return 0.7
    return {1: 1.0, 2: 0.85, 3: 0.6}.get(int(tier), 0.7)


def _score_chunk(
    query_vec: list[float],
    chunk: dict[str, Any],
    chunk_vec: list[float] | None = None,
) -> float:
    if chunk_vec is None:
        chunk_vec = embed_query(chunk.get("text", "")[:2000])
    sim = _cosine_similarity(query_vec, chunk_vec)
    tier = chunk.get("trust_tier")
    if isinstance(tier, str) and tier.isdigit():
        tier = int(tier)
    return sim * _trust_weight(tier if isinstance(tier, int) else None)


def _llm_relevance(query: str, chunk_text: str) -> float | None:
    """Optional binary LLM relevance. Returns 0.0 or 1.0 boost."""
    settings = get_settings()
    if not settings.crag_llm_grade:
        return None

    prompt = (
        "Is this text chunk relevant to answering the user question? "
        "Reply with exactly YES or NO.\n\n"
        f"Question: {query[:500]}\n\n"
        f"Chunk: {chunk_text[:800]}"
    )
    try:
        from tools.nvidia_chat import helper_chat, message_text

        llm, _provider = helper_chat(settings, max_tokens=8)
        if llm is None:
            return None
        resp = message_text(llm.invoke(prompt)).upper()
        return 1.0 if resp.startswith("YES") else 0.0
    except Exception as exc:
        logger.debug("[retrieval_grader] LLM grade failed: %s", exc)
        return None


def resolve_crag_action(confidence: float, corrective_loops: int) -> CragAction:
    settings = get_settings()
    threshold = settings.crag_confidence_threshold
    margin = settings.crag_abstain_margin
    high = threshold + margin
    if confidence >= high:
        action: CragAction = "proceed"
    elif confidence >= threshold:
        # After corrective fetch, still at/above threshold → synthesize (do not abstain in thin band).
        action = "corrective" if corrective_loops == 0 else "proceed"
    elif corrective_loops < settings.crag_max_corrective_loops:
        action = "corrective"
    else:
        action = "abstain"
    return action


def grade_retrieval(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    corrective_loops: int = 0,
) -> dict[str, Any]:
    """
    Rerank, score retrieved chunks; return confidence, relevant subset, and action.

    Aggregate confidence = mean of top-3 per-chunk scores.
    """
    settings = get_settings()
    threshold = settings.crag_confidence_threshold

    if not chunks:
        return {
            "confidence": 0.0,
            "relevant_chunks": [],
            "action": resolve_crag_action(0.0, corrective_loops),
            "scores": [],
        }

    chunks = rerank_chunks(query, chunks, top_k=12)

    query_vec = embed_query(query)
    texts = [c.get("text", "")[:2000] for c in chunks]
    chunk_vecs = embed_texts(texts) if len(texts) > 1 else [embed_query(texts[0])]

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk, vec in zip(chunks, chunk_vecs):
        score = _score_chunk(query_vec, chunk, vec)
        score *= evidence_weight(chunk)
        scored.append((score, {**chunk, "crag_score": score}))

    scored.sort(key=lambda x: x[0], reverse=True)

    if settings.crag_llm_grade or settings.jev_crag_grade:
        boosted: list[tuple[float, dict[str, Any]]] = []
        for idx, (score, chunk) in enumerate(scored):
            if idx < CRAG_LLM_GRADE_TOP_N:
                llm_boost = _llm_relevance(query, chunk.get("text", ""))
                jev_boost = jev_chunk_relevant(query, chunk.get("text", ""))
                boost = jev_boost if jev_boost is not None else llm_boost
                if boost is not None:
                    score = 0.7 * score + 0.3 * boost
                    chunk = {**chunk, "crag_score": score}
            boosted.append((score, chunk))
        scored = boosted
        scored.sort(key=lambda x: x[0], reverse=True)

    top_scores = [s for s, _ in scored[:3]]
    confidence = sum(top_scores) / len(top_scores) if top_scores else 0.0
    relevant = [c for _, c in scored if c.get("crag_score", 0) >= threshold * 0.75]
    min_chunks = settings.crag_min_chunks
    if len(relevant) < min_chunks:
        confidence = min(confidence, threshold - 0.01)
    action = resolve_crag_action(confidence, corrective_loops)
    if len(relevant) < min_chunks and action == "proceed":
        action = resolve_crag_action(threshold - 0.02, corrective_loops)

    if action == "proceed" and not relevant:
        relevant = [c for _, c in scored[: max(3, len(scored))]]

    logger.info(
        "[retrieval_grader] confidence=%.3f threshold=%.3f action=%s chunks=%d",
        confidence,
        threshold,
        action,
        len(relevant),
    )

    ranked_chunks = [c for _, c in scored]
    conflict_ids = find_conflicting_chunk_ids(ranked_chunks)

    return {
        "confidence": confidence,
        "relevant_chunks": relevant if relevant else ranked_chunks,
        "action": action,
        "scores": top_scores,
        "conflicting_evidence": bool(conflict_ids),
        "crag_chunk_conflicts": conflict_ids,
    }
