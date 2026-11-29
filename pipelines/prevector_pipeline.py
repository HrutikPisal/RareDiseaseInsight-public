"""Build pre-vector chunk records from DocumentEnvelopes (no embedding)."""

from __future__ import annotations

import logging
import time
from collections import defaultdict

from langchain_core.documents import Document

from models.document_envelope import DocumentEnvelope, compute_content_hash
from pipelines.contextualize import apply_contextual_prefixes
from pipelines.raptor_summarize import apply_raptor_hierarchy

logger = logging.getLogger(__name__)

SOURCE_TTL = {
    "pubmed": 7 * 24 * 3600,
    "clinicaltrials": 1 * 24 * 3600,
    "orphanet": 30 * 24 * 3600,
    "nord": 7 * 24 * 3600,
    "fda": 7 * 24 * 3600,
}


def envelopes_to_documents(
    envelopes: list[DocumentEnvelope],
    disease_name: str,
    source: str,
) -> list[Document]:
    ttl = SOURCE_TTL.get(source, 7 * 24 * 3600)
    now = int(time.time())
    docs: list[Document] = []
    for envelope in envelopes:
        meta = envelope.to_chunk_metadata(
            disease_name=disease_name or envelope.title,
            expires_at=now + ttl,
            chunk_index=0,
            chunk_count=1,
        )
        docs.append(Document(page_content=envelope.text, metadata=meta))
    return docs


def build_prevector_chunks(
    envelopes: list[DocumentEnvelope],
    disease_name: str,
    source: str,
) -> list[dict]:
    """Return serializable chunk dicts ready for embedding."""
    if not envelopes:
        return []

    docs = envelopes_to_documents(envelopes, disease_name, source)
    split = split_envelope_documents(docs, source)
    by_doc: dict[str, list[Document]] = defaultdict(list)
    for chunk in split:
        doc_id = chunk.metadata.get("doc_id", chunk.metadata.get("chunk_id", ""))
        by_doc[doc_id].append(chunk)

    out: list[dict] = []
    ttl = SOURCE_TTL.get(source, 7 * 24 * 3600)
    now = int(time.time())

    for doc_id, doc_chunks in by_doc.items():
        total = len(doc_chunks)
        for idx, chunk in enumerate(doc_chunks):
            content_hash = compute_content_hash(chunk.page_content)
            chunk_id = f"{doc_id}_c{idx}" if total > 1 else doc_id
            record = dict(chunk.metadata)
            record.update(
                {
                    "text": chunk.page_content,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "chunk_count": total,
                    "content_hash": content_hash,
                    "disease_name": disease_name,
                    "source": source,
                    "ingested_at": now,
                    "expires_at": record.get("expires_at") or now + ttl,
                }
            )
            out.append(record)

    out = apply_contextual_prefixes(out, source)
    out = apply_raptor_hierarchy(out, source)

    logger.info(
        "[PrevectorPipeline] %d envelopes -> %d chunks for '%s' (%s)",
        len(envelopes),
        len(out),
        disease_name,
        source,
    )
    return out


def build_prevector_for_disease(
    disease_name: str,
    envelope_sets: list[tuple[str, list[DocumentEnvelope]]],
) -> list[dict]:
    """Combine multiple sources into one pre-vector chunk list."""
    all_chunks: list[dict] = []
    seen_hashes: set[str] = set()
    for source, envelopes in envelope_sets:
        for chunk in build_prevector_chunks(envelopes, disease_name, source):
            h = chunk.get("content_hash", "")
            if h and h in seen_hashes:
                continue
            if h:
                seen_hashes.add(h)
            all_chunks.append(chunk)
    return all_chunks
