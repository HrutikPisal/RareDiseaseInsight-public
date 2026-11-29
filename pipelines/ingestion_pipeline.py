"""
ingestion_pipeline.py
---------------------
Offline pipeline: envelopes → chunks → SHA-256 dedup → embeddings → Qdrant.
"""

from __future__ import annotations

import logging

from langchain_core.documents import Document

from config.settings import get_settings
from db.qdrant_client import QdrantStore
from models.document_envelope import DocumentEnvelope
from pipelines.prevector_pipeline import build_prevector_chunks
from services.corpus_store import load_prevector_chunks
from tools.embedding_tool import embed_texts, get_vector_size

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Batch ingestion: envelopes → chunks → embeddings → Qdrant."""

    def __init__(self, qdrant_store: QdrantStore | None = None) -> None:
        self.qdrant = qdrant_store or QdrantStore()
        self.qdrant.ensure_collection(get_vector_size())
        self.embedding_model_name = get_settings().embedding_model

    def run(
        self,
        envelopes: list[DocumentEnvelope],
        disease_name: str = "",
        source: str = "pubmed",
        force_reembed: bool = False,
    ) -> int:
        if not envelopes:
            return 0

        logger.info(
            "[IngestionPipeline] Ingesting %d docs for '%s' from %s",
            len(envelopes),
            disease_name,
            source,
        )

        chunk_records = build_prevector_chunks(envelopes, disease_name, source)
        count = self.run_prevector_chunks(chunk_records, force_reembed=force_reembed)
        if disease_name:
            self._register_documents(disease_name, envelopes)
        return count

    def run_prevector_chunks(
        self,
        chunk_records: list[dict],
        force_reembed: bool = False,
        batch_size: int = 64,
    ) -> int:
        if not chunk_records:
            return 0

        chunks = [Document(page_content=r["text"], metadata={k: v for k, v in r.items() if k != "text"}) for r in chunk_records]
        if not force_reembed:
            chunks = self._filter_new_chunks(chunks)
        if not chunks:
            logger.info("[IngestionPipeline] All chunks unchanged (hash dedup).")
            return 0

        total = 0
        step = max(1, batch_size)
        for start in range(0, len(chunks), step):
            batch = chunks[start : start + step]
            vectors = embed_texts([c.page_content for c in batch])
            for chunk in batch:
                chunk.metadata["embedding_model_version"] = self.embedding_model_name

            count = self.qdrant.upsert_chunks(
                texts=[c.page_content for c in batch],
                vectors=vectors,
                payloads=[dict(c.metadata) for c in batch],
            )
            total += count
            logger.info(
                "[IngestionPipeline] Upserted batch %d–%d (%d chunks)",
                start + 1,
                start + len(batch),
                count,
            )

        logger.info("[IngestionPipeline] Upserted %d chunks into Qdrant", total)
        return total

    def run_from_prevector(
        self,
        disease_name: str,
        force_reembed: bool = False,
        batch_size: int = 64,
    ) -> int:
        """Embed + upsert chunks previously built by build_prevector_corpus.py."""
        records = load_prevector_chunks(disease_name)
        logger.info(
            "[IngestionPipeline] Loading %d prevector chunks for '%s'",
            len(records),
            disease_name,
        )
        return self.run_prevector_chunks(
            records, force_reembed=force_reembed, batch_size=batch_size
        )

    def _register_documents(
        self, disease_name: str, envelopes: list[DocumentEnvelope]
    ) -> None:
        try:
            from db.postgres_client import PostgresStore

            pg = PostgresStore()
            if not pg.ping():
                return
            pg.ensure_schema()
            for env in envelopes:
                ingested = env.ingested_at.isoformat() if env.ingested_at else None
                pg.upsert_document(
                    disease_name,
                    {
                        "source": env.source,
                        "source_id": env.source_id,
                        "title": env.title,
                        "content_hash": env.content_hash,
                        "doc_type": env.doc_type,
                        "trust_tier": env.trust_tier,
                        "url": env.url,
                        "ingested_at": ingested,
                    },
                )
        except Exception as exc:
            logger.warning("[IngestionPipeline] Postgres document registry skip: %s", exc)

    def register_prevector_documents(self, disease_name: str, chunk_records: list[dict]) -> None:
        """Upsert unique document rows inferred from prevector chunk metadata."""
        seen: set[tuple[str, str]] = set()
        docs: list[dict] = []
        for record in chunk_records:
            source = record.get("source", "")
            source_id = record.get("source_id", "")
            if not source or not source_id:
                continue
            key = (source, source_id)
            if key in seen:
                continue
            seen.add(key)
            docs.append(
                {
                    "source": source,
                    "source_id": source_id,
                    "title": record.get("title", ""),
                    "content_hash": record.get("content_hash", ""),
                    "doc_type": record.get("doc_type", ""),
                    "trust_tier": record.get("trust_tier"),
                    "url": record.get("url", ""),
                }
            )
        if not docs:
            return
        try:
            from db.postgres_client import PostgresStore

            pg = PostgresStore()
            if not pg.ping():
                return
            pg.ensure_schema()
            for doc in docs:
                pg.upsert_document(disease_name, doc)
        except Exception as exc:
            logger.warning("[IngestionPipeline] Postgres prevector registry skip: %s", exc)

    def _filter_new_chunks(self, chunks: list[Document]) -> list[Document]:
        """Skip chunks whose chunk_id is already stored in Qdrant."""
        chunk_ids = [c.metadata.get("chunk_id", "") for c in chunks if c.metadata.get("chunk_id")]
        existing = self.qdrant.get_existing_chunk_ids(chunk_ids)
        if not existing:
            return chunks
        return [c for c in chunks if c.metadata.get("chunk_id") not in existing]

    def _filter_by_content_hash(self, chunks: list[Document]) -> list[Document]:
        hashes = [c.metadata["content_hash"] for c in chunks]
        existing = self.qdrant.get_existing_content_hashes(hashes)
        return [c for c in chunks if c.metadata["content_hash"] not in existing]
