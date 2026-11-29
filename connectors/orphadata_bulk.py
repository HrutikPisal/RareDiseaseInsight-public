"""Orphanet registry records from seed list + local CSV descriptions."""

from __future__ import annotations

import logging

from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity
from services.clinical_classifier import classify_clinical_categories
from services.entity_normalizer import normalize_disease
from services.seed_loader import get_seed_by_name
from tools.disease_store import get_disease_from_csv

logger = logging.getLogger(__name__)


class OrphadataBulkConnector(BaseConnector):
    """Build Orphanet registry envelopes from seed metadata + CSV (Phase 1 backfill)."""

    source = "orphanet"
    trust_tier = 1
    doc_type = "registry_entry"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        seed = get_seed_by_name(query.disease_name)
        if not seed:
            logger.warning("[OrphadataBulk] No seed entry for '%s'", query.disease_name)
            return []
        csv_row = get_disease_from_csv(seed["canonical_name"]) or {}
        return [{"seed": seed, "csv": csv_row}]

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        for record in raw_records:
            seed = record.get("seed", {})
            csv_row = record.get("csv", {})
            name = seed.get("canonical_name", query.disease_name)
            orpha = seed.get("orpha_code", "")
            orpha_num = orpha.replace("ORPHA:", "")
            description = csv_row.get("description", "") or ""
            synonyms = csv_row.get("synonyms", "") or "|".join(seed.get("synonyms", []))
            category = seed.get("category", "")

            text = (
                f"Disease: {name}\n"
                f"ORPHA code: {orpha}\n"
                f"Category: {category}\n"
                f"Synonyms: {synonyms}\n"
                f"Definition: {description[:8000]}"
            )
            entity = normalize_disease(name)
            if orpha and not entity.orpha_code:
                entity = DiseaseEntity(name_raw=name, orpha_code=orpha)

            categories = classify_clinical_categories(
                text,
                title=name,
                source="orphanet",
                doc_type="registry_entry",
            )

            envelopes.append(
                DocumentEnvelope(
                    source="orphanet",
                    source_id=orpha_num or name.replace(" ", "_")[:40],
                    url=f"https://www.orpha.net/consor/cgi-bin/Disease_Search.php?lng=EN&data_id={orpha_num}"
                    if orpha_num
                    else "https://www.orpha.net/",
                    title=name,
                    abstract_or_summary=description[:2000] if description else text[:2000],
                    disease_entities=[entity],
                    gene_entities=[],
                    clinical_category=categories,
                    doc_type="registry_entry",
                    trust_tier=1,
                    text=text,
                )
            )
        return envelopes
