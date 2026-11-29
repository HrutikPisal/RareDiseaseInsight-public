"""Europe PMC search for bioRxiv and medRxiv preprints."""

from __future__ import annotations

import logging
from typing import Literal

import requests

from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity, StudyMetadata

logger = logging.getLogger(__name__)

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

PreprintSource = Literal["biorxiv", "medrxiv"]


class PreprintsConnector(BaseConnector):
    """Fetches bioRxiv and medRxiv hits via Europe PMC (source field per hit)."""

    source = "biorxiv"
    trust_tier = 2
    doc_type = "paper"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        disease = query.disease_name.strip()
        if not disease:
            return []
        per_journal = min(query.max_results, 5)
        records: list[dict] = []
        for journal, psrc in (("bioRxiv", "biorxiv"), ("medRxiv", "medrxiv")):
            q = f'("{disease}") AND (JOURNAL:"{journal}")'
            try:
                resp = requests.get(
                    EUROPE_PMC_SEARCH,
                    params={
                        "query": q,
                        "format": "json",
                        "pageSize": per_journal,
                        "resultType": "core",
                    },
                    timeout=25,
                )
                resp.raise_for_status()
                results = (resp.json().get("resultList") or {}).get("result") or []
                for row in results[:per_journal]:
                    row["_preprint_source"] = psrc
                    records.append(row)
            except Exception as exc:
                logger.warning("[PreprintsConnector] %s failed: %s", journal, exc)
        return records

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        disease = query.disease_name
        for record in raw_records:
            psrc: PreprintSource = record.get("_preprint_source") or "biorxiv"
            pmid = str(record.get("pmid") or record.get("id") or "")
            title = (record.get("title") or "").strip()
            abstract = (record.get("abstractText") or record.get("abstract") or "").strip()
            if not title and not abstract:
                continue
            text = f"Title: {title}\nAbstract: {abstract}"
            doi = record.get("doi") or ""
            url = f"https://doi.org/{doi}" if doi else ""
            envelopes.append(
                DocumentEnvelope(
                    source=psrc,
                    source_id=pmid or title[:40],
                    url=url,
                    title=title,
                    abstract_or_summary=abstract[:2000],
                    text=text[:8000],
                    doc_type="paper",
                    trust_tier=2,
                    disease_entities=[DiseaseEntity(name_raw=disease)],
                    study_metadata=StudyMetadata(
                        study_type="preprint",
                        journal=record.get("journalTitle") or psrc,
                        publication_date=(record.get("firstPublicationDate") or "")[:10] or None,
                    ),
                )
            )
        return envelopes
