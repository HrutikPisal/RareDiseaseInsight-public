"""openFDA drug label search for disease-related indications."""

from __future__ import annotations

import logging
import re
from typing import Any

import requests

from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity, StudyMetadata

logger = logging.getLogger(__name__)

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"


class FdaOrphanConnector(BaseConnector):
    source = "fda"
    trust_tier = 1
    doc_type = "label"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        term = query.disease_name.strip()
        if not term:
            return []
        limit = min(query.max_results, 5)
        search = f'indications_and_usage:"{term}"'
        try:
            resp = requests.get(
                OPENFDA_LABEL_URL,
                params={"search": search, "limit": limit},
                timeout=25,
            )
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            return list(data.get("results") or [])[:limit]
        except Exception as exc:
            logger.warning("[FdaOrphanConnector] openFDA failed: %s", exc)
            return []

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        disease = query.disease_name
        for record in raw_records:
            try:
                openfda = record.get("openfda") or {}
                brand = (openfda.get("brand_name") or [""])[0]
                generic = (openfda.get("generic_name") or [""])[0]
                set_id = record.get("set_id") or record.get("id") or brand or generic
                indications = _field_text(record.get("indications_and_usage"))
                purpose = _field_text(record.get("purpose"))
                text = (
                    f"Drug label ({brand or generic or 'unknown'})\n"
                    f"Indications and usage: {indications}\n"
                    f"Purpose: {purpose}"
                ).strip()
                if disease.lower() not in text.lower() and disease.lower() not in (
                    brand + generic
                ).lower():
                    continue
                envelopes.append(
                    DocumentEnvelope(
                        source="fda",
                        source_id=str(set_id),
                        url=f"https://api.fda.gov/drug/label.json?search=set_id:{set_id}",
                        title=f"FDA label: {brand or generic or disease}",
                        abstract_or_summary=indications[:2000],
                        text=text[:8000],
                        doc_type="label",
                        trust_tier=1,
                        disease_entities=[DiseaseEntity(name_raw=disease)],
                        study_metadata=StudyMetadata(study_type="drug_label"),
                    )
                )
            except Exception as exc:
                logger.debug("[FdaOrphanConnector] normalize skip: %s", exc)
        return envelopes


def _field_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)
