"""Cross-encoder rerank for retrieved chunks (CPU, local)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_cross_encoder = None
_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is not None:
        return _cross_encoder
    try:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(_MODEL_NAME)
        logger.info("[rerank] Loaded cross-encoder %s", _MODEL_NAME)
        return _cross_encoder
    except Exception as exc:
        logger.warning("[rerank] Cross-encoder unavailable: %s", exc)
        return None


def rerank_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    *,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Score query–passage pairs and return top_k chunks by rerank score."""
    if not chunks or not query.strip():
        return chunks
    model = _get_cross_encoder()
    if model is None:
        return chunks[:top_k]
    pairs = [(query, (c.get("text") or "")[:2000]) for c in chunks]
    try:
        scores = model.predict(pairs)
    except Exception as exc:
        logger.warning("[rerank] predict failed: %s", exc)
        return chunks[:top_k]
    scored = list(zip(scores, chunks))
    scored.sort(key=lambda x: float(x[0]), reverse=True)
    out: list[dict[str, Any]] = []
    for score, chunk in scored[:top_k]:
        out.append({**chunk, "rerank_score": float(score)})
    return out
