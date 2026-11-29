"""Qdrant-first literature retrieval for seed corpus diseases."""

from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings
from db.qdrant_client import QdrantStore
from observability.instrumentation import traced_retriever
from services.seed_loader import canonicalize_seed_name, get_seed_by_name, is_seed_disease
from tools.embedding_tool import embed_query

logger = logging.getLogger(__name__)

_qdrant_store: QdrantStore | None = None


def _get_store() -> QdrantStore:
    global _qdrant_store
    if _qdrant_store is None:
        _qdrant_store = QdrantStore()
    return _qdrant_store


def _hit_to_chunk(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": hit.get("text", ""),
        "chunk_id": hit.get("chunk_id", ""),
        "disease_name": hit.get("disease_name", ""),
        "source": hit.get("source", "qdrant"),
        "title": hit.get("title", ""),
        "score": hit.get("score"),
        "trust_tier": hit.get("trust_tier", 2),
        "doc_type": hit.get("doc_type", ""),
        "orpha_codes": hit.get("orpha_codes", []),
    }


def retrieve_literature(
    query: str,
    disease_name: str,
    *,
    limit: int | None = None,
    use_orpha_filter: bool = False,
) -> list[dict[str, Any]]:
    """
    Semantic search over Qdrant literature corpus for a seed disease.

    Returns empty list if the disease is not in the seed list or Qdrant is empty.
    """
    if not disease_name or not is_seed_disease(disease_name):
        return []

    filter_name = canonicalize_seed_name(disease_name)

    settings = get_settings()
    if settings.qdrant_hybrid_enabled:
        from services.qdrant_hybrid import retrieve_literature_hybrid

        return retrieve_literature_hybrid(
            query,
            disease_name,
            limit=limit or settings.pubmed_max_results,
            use_orpha_filter=use_orpha_filter,
        )
    limit = limit or settings.pubmed_max_results
    orpha_code: str | None = None
    if use_orpha_filter:
        seed = get_seed_by_name(filter_name)
        if seed:
            orpha_code = seed.get("orpha_code")

    try:
        with traced_retriever(
            "qdrant_search",
            input_data={"disease_name": filter_name, "query_len": len(query)},
        ) as meta:
            store = _get_store()
            if store.count() == 0:
                logger.info("[qdrant_retrieval] Collection empty — skipping")
                meta["hit_count"] = 0
                return []

            vector = embed_query(query)
            if settings.raptor_min_tokens > 0:
                hits = store.search_with_raptor(
                    query_vector=vector,
                    limit=limit,
                    disease_filter=filter_name,
                    orpha_code=orpha_code,
                    include_summaries=True,
                )
            else:
                hits = store.search(
                    query_vector=vector,
                    limit=limit,
                    disease_filter=filter_name,
                    orpha_code=orpha_code,
                )
            chunks = [_hit_to_chunk(h) for h in hits if h.get("text")]
            meta["hit_count"] = len(chunks)
            if chunks:
                meta["top_scores"] = [c.get("score") for c in chunks[:3]]
            logger.info(
                "[qdrant_retrieval] %d hits for '%s' (filter='%s')",
                len(chunks),
                disease_name,
                filter_name,
            )
            return chunks
    except Exception as exc:
        logger.warning("[qdrant_retrieval] Search failed: %s", exc)
        return []
