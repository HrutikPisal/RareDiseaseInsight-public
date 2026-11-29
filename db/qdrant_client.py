"""
Qdrant vector store client for chunk storage and semantic search.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from config.settings import get_settings

logger = logging.getLogger(__name__)

PAYLOAD_INDEXES: list[tuple[str, qmodels.PayloadSchemaType]] = [
    ("disease_name", qmodels.PayloadSchemaType.KEYWORD),
    ("source", qmodels.PayloadSchemaType.KEYWORD),
    ("orpha_codes", qmodels.PayloadSchemaType.KEYWORD),
    ("clinical_category", qmodels.PayloadSchemaType.KEYWORD),
    ("trust_tier", qmodels.PayloadSchemaType.INTEGER),
    ("content_hash", qmodels.PayloadSchemaType.KEYWORD),
    ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
    ("source_id", qmodels.PayloadSchemaType.KEYWORD),
    ("raptor_level", qmodels.PayloadSchemaType.KEYWORD),
    ("parent_chunk_id", qmodels.PayloadSchemaType.KEYWORD),
]


def build_qdrant_client(settings=None) -> QdrantClient:
    """Create a QdrantClient for local Docker or Qdrant Cloud."""
    settings = settings or get_settings()
    kwargs: dict[str, Any] = {"timeout": 60, "check_compatibility": False}

    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key

    if settings.qdrant_url_override:
        kwargs["url"] = settings.qdrant_url_override
        logger.info(
            "[QdrantStore] Connecting via QDRANT_URL (%s)",
            "cloud" if settings.qdrant_is_cloud else "custom",
        )
    elif settings.qdrant_use_tls:
        kwargs["url"] = settings.qdrant_url
        logger.info("[QdrantStore] Connecting via HTTPS to %s", settings.qdrant_url)
    else:
        kwargs["host"] = settings.qdrant_host
        kwargs["port"] = settings.qdrant_port
        logger.info(
            "[QdrantStore] Connecting via HTTP to %s:%s",
            settings.qdrant_host,
            settings.qdrant_port,
        )

    return QdrantClient(**kwargs)


class QdrantStore:
    def __init__(self, client: QdrantClient | None = None):
        settings = get_settings()
        self.collection = settings.qdrant_collection
        self.client = client or build_qdrant_client(settings)
        self._indexes_created = False

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection):
            logger.info(
                "Creating Qdrant collection '%s' (dim=%d)", self.collection, vector_size
            )
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=qmodels.VectorParams(
                    size=vector_size, distance=qmodels.Distance.COSINE
                ),
            )
        if not self._indexes_created:
            self.create_payload_indexes()

    def create_payload_indexes(self) -> None:
        for field_name, schema in PAYLOAD_INDEXES:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception as exc:
                logger.debug("Payload index %s: %s", field_name, exc)
        self._indexes_created = True

    def ensure_collection(self, vector_size: int) -> None:
        self._ensure_collection(vector_size)

    def upsert_chunks(
        self,
        texts: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> int:
        if not texts:
            return 0

        self._ensure_collection(len(vectors[0]))
        points = []
        for text, vector, payload in zip(texts, vectors, payloads):
            chunk_id = payload.get("chunk_id", str(uuid.uuid4()))
            point_payload = {**payload, "text": text}
            points.append(
                qmodels.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id)),
                    vector=vector,
                    payload=point_payload,
                )
            )

        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        limit: int = 8,
        disease_filter: str | None = None,
        orpha_code: str | None = None,
        trust_tier_max: int | None = None,
    ) -> list[dict[str, Any]]:
        must: list[qmodels.FieldCondition] = []
        if disease_filter:
            must.append(
                qmodels.FieldCondition(
                    key="disease_name",
                    match=qmodels.MatchValue(value=disease_filter),
                )
            )
        if orpha_code:
            must.append(
                qmodels.FieldCondition(
                    key="orpha_codes",
                    match=qmodels.MatchValue(value=orpha_code),
                )
            )
        if trust_tier_max is not None:
            must.append(
                qmodels.FieldCondition(
                    key="trust_tier",
                    range=qmodels.Range(lte=trust_tier_max),
                )
            )

        query_filter = qmodels.Filter(must=must) if must else None
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        results = response.points
        return [
            {
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                **{k: v for k, v in hit.payload.items() if k != "text"},
            }
            for hit in results
        ]

    def search_by_source_ids(
        self,
        query_vector: list[float],
        source_ids: list[str],
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        if not source_ids:
            return []
        should = [
            qmodels.FieldCondition(
                key="source_id",
                match=qmodels.MatchValue(value=sid),
            )
            for sid in source_ids
        ]
        query_filter = qmodels.Filter(should=should)
        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return [
            {
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                **{k: v for k, v in hit.payload.items() if k != "text"},
            }
            for hit in response.points
        ]

    def search_with_raptor(
        self,
        query_vector: list[float],
        limit: int = 8,
        disease_filter: str | None = None,
        orpha_code: str | None = None,
        trust_tier_max: int | None = None,
        *,
        include_summaries: bool = True,
    ) -> list[dict[str, Any]]:
        """Search leaf + summary nodes; optionally expand summary hits to children."""
        hits = self.search(
            query_vector=query_vector,
            limit=limit,
            disease_filter=disease_filter,
            orpha_code=orpha_code,
            trust_tier_max=trust_tier_max,
        )
        if not include_summaries:
            return [h for h in hits if h.get("raptor_level", "leaf") == "leaf"]

        expanded: list[dict[str, Any]] = []
        seen: set[str] = set()
        for hit in hits:
            cid = hit.get("chunk_id", "")
            level = hit.get("raptor_level", "leaf")
            if cid and cid not in seen:
                seen.add(cid)
                expanded.append(hit)
            if level and str(level).startswith("summary") and hit.get("parent_chunk_id"):
                child_id = hit.get("child_chunk_ids") or []
                if isinstance(child_id, str):
                    child_id = [child_id]
                for child in child_id:
                    if child in seen:
                        continue
                    child_hits = self.search_by_source_ids(
                        query_vector, [child], limit=1
                    )
                    for ch in child_hits:
                        ccid = ch.get("chunk_id", child)
                        if ccid not in seen:
                            seen.add(ccid)
                            expanded.append(ch)
        return expanded[: limit * 2]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        info = self.client.get_collection(self.collection)
        return info.points_count or 0

    def get_existing_content_hashes(self, content_hashes: list[str]) -> set[str]:
        if not content_hashes or not self.client.collection_exists(self.collection):
            return set()

        existing: set[str] = set()
        import time

        now = int(time.time())
        for content_hash in content_hashes:
            try:
                results, _ = self.client.scroll(
                    collection_name=self.collection,
                    scroll_filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="content_hash",
                                match=qmodels.MatchValue(value=content_hash),
                            )
                        ]
                    ),
                    limit=1,
                    with_payload=True,
                )
                if results:
                    payload = results[0].payload or {}
                    expires_at = payload.get("expires_at", 0)
                    if expires_at == 0 or expires_at > now:
                        existing.add(content_hash)
            except Exception:
                continue
        return existing

    def get_existing_chunk_ids(self, chunk_ids: list[str]) -> set[str]:
        if not chunk_ids or not self.client.collection_exists(self.collection):
            return set()

        existing: set[str] = set()
        batch_size = 100
        for start in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[start : start + batch_size]
            point_ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, cid)) for cid in batch]
            try:
                points = self.client.retrieve(
                    collection_name=self.collection,
                    ids=point_ids,
                    with_payload=False,
                )
                found_ids = {p.id for p in points}
                for cid, pid in zip(batch, point_ids):
                    if pid in found_ids:
                        existing.add(cid)
            except Exception:
                continue
        return existing
