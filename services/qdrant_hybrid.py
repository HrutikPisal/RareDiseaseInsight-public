"""Hybrid retrieval pilot: dense Qdrant + lexical RRF fusion."""

from __future__ import annotations

import logging
import re
from typing import Any

from config.settings import get_settings
from db.qdrant_client import QdrantStore
from services.qdrant_retrieval import _get_store, _hit_to_chunk
from tools.embedding_tool import embed_query

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _rrf_merge(
    dense: list[dict[str, Any]],
    sparse: list[dict[str, Any]],
    *,
    k: int = 60,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense):
        cid = str(hit.get("chunk_id") or hit.get("doc_id") or rank)
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        payloads[cid] = hit

    for rank, hit in enumerate(sparse):
        cid = str(hit.get("chunk_id") or hit.get("doc_id") or f"s{rank}")
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        payloads.setdefault(cid, hit)

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out: list[dict[str, Any]] = []
    for cid, fused in ordered:
        chunk = dict(payloads[cid])
        chunk["hybrid_score"] = fused
        chunk["score"] = fused
        out.append(chunk)
    return out


def _lexical_rank(query: str, hits: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    q_tokens = _tokens(query)
    if not q_tokens:
        return hits[:limit]
    scored: list[tuple[float, dict[str, Any]]] = []
    for hit in hits:
        text_tokens = _tokens(hit.get("text", "")[:2000])
        overlap = len(q_tokens & text_tokens) / max(len(q_tokens), 1)
        scored.append((overlap, hit))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in scored[:limit]]


def retrieve_literature_hybrid(
    query: str,
    disease_name: str,
    *,
    limit: int = 8,
    use_orpha_filter: bool = False,
) -> list[dict[str, Any]]:
    """
    Pilot hybrid search: dense vector retrieval fused with lexical re-rank (RRF).
    Uses QDRANT_HYBRID_COLLECTION when set, else default collection.
    """
    settings = get_settings()
    if not settings.qdrant_hybrid_enabled:
        from services.qdrant_retrieval import retrieve_literature

        return retrieve_literature(
            query, disease_name, limit=limit, use_orpha_filter=use_orpha_filter
        )

    from services.qdrant_retrieval import retrieve_literature as dense_fallback
    from services.seed_loader import canonicalize_seed_name, get_seed_by_name, is_seed_disease

    if not disease_name or not is_seed_disease(disease_name):
        return []

    filter_name = canonicalize_seed_name(disease_name)
    orpha_code: str | None = None
    if use_orpha_filter:
        seed = get_seed_by_name(filter_name)
        if seed:
            orpha_code = seed.get("orpha_code")

    store = _get_store()
    if settings.qdrant_hybrid_collection:
        store = QdrantStore()
        store.collection = settings.qdrant_hybrid_collection

    query_vec = embed_query(query)
    dense_hits = store.search(
        query_vector=query_vec,
        limit=max(limit * 3, 24),
        disease_filter=filter_name,
        orpha_code=orpha_code,
    )
    dense_chunks = [_hit_to_chunk(h) for h in dense_hits]
    sparse_chunks = _lexical_rank(query, dense_chunks, limit=max(limit * 2, 16))
    fused = _rrf_merge(dense_chunks, sparse_chunks)[:limit]
    logger.info(
        "[qdrant_hybrid] disease=%s dense=%d fused=%d",
        filter_name,
        len(dense_chunks),
        len(fused),
    )
    if not fused:
        return dense_fallback(query, disease_name, limit=limit, use_orpha_filter=use_orpha_filter)
    return fused
