"""
Canonical metadata envelope for all documents entering the vector store.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from models.entity_models import (
    DiseaseEntity,
    DrugEntity,
    StudyMetadata,
    TrialMetadata,
)

SourceType = Literal[
    "pubmed",
    "clinicaltrials",
    "orphanet",
    "nord",
    "fda",
    "arxiv",
    "biorxiv",
    "medrxiv",
    "web",
    "disease_registry",
]
DocType = Literal[
    "paper", "trial", "registry_entry", "label", "web", "disease_profile", "journal_article"
]
TrustTier = Literal[1, 2, 3]


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


class DocumentEnvelope(BaseModel):
    source: SourceType
    source_id: str
    url: str = ""
    title: str = ""
    abstract_or_summary: str = ""
    full_text_available: bool = False
    published_date: date | None = None
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    content_hash: str = ""
    disease_entities: list[DiseaseEntity] = Field(default_factory=list)
    gene_entities: list[str] = Field(default_factory=list)
    drug_entities: list[DrugEntity] = Field(default_factory=list)
    clinical_category: list[str] = Field(default_factory=list)
    study_metadata: StudyMetadata | None = None
    trial_metadata: TrialMetadata | None = None
    doc_type: DocType = "paper"
    trust_tier: TrustTier = 2
    embedding_model_version: str = ""
    superseded_by: str | None = None
    text: str

    def model_post_init(self, __context) -> None:
        if not self.content_hash and self.text:
            self.content_hash = compute_content_hash(self.text)
        if not self.abstract_or_summary and self.text:
            self.abstract_or_summary = self.text[:2000]

    @property
    def doc_id(self) -> str:
        return f"{self.source}_{self.source_id}"

    def chunk_id(self, chunk_index: int = 0) -> str:
        if chunk_index == 0:
            return self.doc_id
        return f"{self.doc_id}_c{chunk_index}"

    def orpha_codes(self) -> list[str]:
        return [e.orpha_code for e in self.disease_entities if e.orpha_code]

    def disease_entity_dicts(self) -> list[dict[str, Any]]:
        return [e.model_dump() for e in self.disease_entities]

    def to_chunk_metadata(
        self,
        disease_name: str = "",
        expires_at: int = 0,
        chunk_index: int = 0,
        chunk_count: int = 1,
    ) -> dict[str, Any]:
        study = self.study_metadata.model_dump() if self.study_metadata else {}
        trial = self.trial_metadata.model_dump() if self.trial_metadata else {}
        pub_date = self.published_date.isoformat() if self.published_date else study.get("publication_date")

        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id(chunk_index),
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "source": self.source,
            "source_id": self.source_id,
            "source_url": self.url,
            "url": self.url,
            "title": self.title,
            "abstract_or_summary": self.abstract_or_summary,
            "full_text_available": self.full_text_available,
            "published_date": pub_date,
            "ingested_at": int(self.ingested_at.timestamp()),
            "content_hash": self.content_hash,
            "disease_entities": self.disease_entity_dicts(),
            "orpha_codes": self.orpha_codes(),
            "gene_entities": self.gene_entities,
            "drug_entities": [d.model_dump() for d in self.drug_entities],
            "clinical_category": self.clinical_category,
            "study_metadata": study,
            "trial_metadata": trial,
            "doc_type": self.doc_type,
            "trust_tier": self.trust_tier,
            "embedding_model_version": self.embedding_model_version,
            "superseded_by": self.superseded_by,
            "disease_name": disease_name,
            "expires_at": expires_at,
        }
