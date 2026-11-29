"""
Pluggable connector interface for ingestion sources.

Each connector implements:
  fetch(query) -> raw
  normalize(raw) -> list[DocumentEnvelope]
  dedup_key(envelope) -> str
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from models.document_envelope import DocumentEnvelope


@dataclass
class ConnectorQuery:
    disease_name: str
    intent: str = "treatment symptoms diagnosis"
    max_results: int = 10
    disease_entities: list[str] = field(default_factory=list)


class BaseConnector(ABC):
    source: str
    trust_tier: int = 2
    doc_type: str = "paper"

    @abstractmethod
    def fetch(self, query: ConnectorQuery) -> list[dict]:
        """Fetch raw records from the upstream API."""

    @abstractmethod
    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        """Convert raw API records into DocumentEnvelope instances."""

    def dedup_key(self, envelope: DocumentEnvelope) -> str:
        return envelope.content_hash or f"{envelope.source}:{envelope.source_id}"

    def run(self, query: ConnectorQuery) -> list[DocumentEnvelope]:
        raw = self.fetch(query)
        return self.normalize(raw, query)
