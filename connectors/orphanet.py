"""Orphanet connector — live API with on-disk corpus fallback."""

from __future__ import annotations

import logging

import asyncio

import requests

from connectors.async_http import async_get_json
from connectors.base import BaseConnector, ConnectorQuery
from models.document_envelope import DocumentEnvelope
from models.entity_models import DiseaseEntity
from services.corpus_store import load_envelopes
from services.entity_linker import link_disease_entity
from services.entity_normalizer import normalize_disease
from services.seed_loader import canonicalize_seed_name

logger = logging.getLogger(__name__)


class OrphanetConnector(BaseConnector):
    source = "orphanet"
    trust_tier = 1
    doc_type = "registry_entry"

    def fetch(self, query: ConnectorQuery) -> list[dict]:
        logger.info("[OrphanetConnector] Searching registry for: %s", query.disease_name)
        try:
            resp = requests.get(
                "https://api.orphadata.com/rd-classification/orphadata",
                params={"name": query.disease_name},
                timeout=30,
            )
            if resp.status_code == 404:
                return self._corpus_fallback_raw(query)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data:
                return data[: query.max_results]
            if isinstance(data, dict):
                results = data.get("results") or data.get("data") or [data]
                if results:
                    return results[: query.max_results]
            return self._corpus_fallback_raw(query)
        except Exception as exc:
            logger.warning("[OrphanetConnector] Live fetch failed: %s — trying corpus", exc)
            return self._corpus_fallback_raw(query)

    async def async_fetch(self, query: ConnectorQuery) -> list[dict]:
        try:
            data = await async_get_json(
                "https://api.orphadata.com/rd-classification/orphadata",
                params={"name": query.disease_name},
                timeout=30.0,
            )
            if isinstance(data, list) and data:
                return data[: query.max_results]
            if isinstance(data, dict):
                results = data.get("results") or data.get("data") or [data]
                if results:
                    return results[: query.max_results]
            return await asyncio.to_thread(self._corpus_fallback_raw, query)
        except Exception as exc:
            logger.warning("[OrphanetConnector] Async fetch failed: %s", exc)
            return await asyncio.to_thread(self._corpus_fallback_raw, query)

    def _corpus_fallback_raw(self, query: ConnectorQuery) -> list[dict]:
        canonical = canonicalize_seed_name(query.disease_name)
        envelopes = load_envelopes(canonical, "orphanet")
        if not envelopes:
            return []
        logger.info(
            "[OrphanetConnector] Corpus fallback: %d envelopes for %s",
            len(envelopes),
            canonical,
        )
        return [e.model_dump(mode="json") for e in envelopes[: query.max_results]]

    def normalize(self, raw_records: list[dict], query: ConnectorQuery) -> list[DocumentEnvelope]:
        envelopes: list[DocumentEnvelope] = []
        for record in raw_records:
            try:
                if record.get("source") == "orphanet" and record.get("text"):
                    envelopes.append(DocumentEnvelope.model_validate(record))
                    continue

                orpha_code = str(
                    record.get("OrphaCode")
                    or record.get("orphaCode")
                    or record.get("ORPHAcode")
                    or record.get("id", "")
                )
                name = (
                    record.get("Preferred term")
                    or record.get("preferredTerm")
                    or record.get("name")
                    or record.get("title")
                    or query.disease_name
                )
                definition = (
                    record.get("Definition")
                    or record.get("definition")
                    or record.get("description")
                    or record.get("abstract_or_summary")
                    or ""
                )
                synonyms_raw = record.get("Synonyms") or record.get("synonyms") or []
                if isinstance(synonyms_raw, list):
                    synonyms = ", ".join(str(s) for s in synonyms_raw)
                else:
                    synonyms = str(synonyms_raw)

                text = record.get("text") or (
                    f"Disease: {name}\nDefinition: {definition}\nSynonyms: {synonyms}"
                )
                orpha_normalized = f"ORPHA:{orpha_code}" if orpha_code and not str(orpha_code).startswith("ORPHA") else str(orpha_code)
                if orpha_code and not orpha_normalized.startswith("ORPHA:"):
                    orpha_normalized = f"ORPHA:{orpha_code}"

                entity = normalize_disease(name)
                if orpha_normalized and not entity.orpha_code:
                    crosswalk = link_disease_entity(name)
                    entity = DiseaseEntity(
                        name_raw=name,
                        orpha_code=orpha_normalized,
                        mondo_id=crosswalk.mondo_id,
                        umls_cui=crosswalk.umls_cui,
                    )

                envelopes.append(
                    DocumentEnvelope(
                        source="orphanet",
                        source_id=orpha_code or record.get("source_id") or name,
                        url=record.get("url")
                        or (
                            f"https://www.orpha.net/consor/cgi-bin/Disease_Search.php?lng=EN&data_id={orpha_code}"
                            if orpha_code
                            else "https://www.orpha.net/"
                        ),
                        title=name,
                        disease_entities=[entity] if entity.orpha_code or entity.name_raw else [],
                        doc_type="registry_entry",
                        trust_tier=1,
                        text=text,
                    )
                )
            except Exception as exc:
                logger.warning("[OrphanetConnector] Skipping malformed record: %s", exc)
        return envelopes
