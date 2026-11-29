"""
ResearchAgent — literature + trial research for 25 seed diseases.

Combines:
  - Qdrant seed corpus (offline chunks)
  - Live PubMed when corpus is thin or route needs fresh literature
  - Connector pulls (Orphanet, ClinicalTrials, PubMed API)
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from config.settings import get_settings
from connectors.base import ConnectorQuery
from connectors.arxiv import ArxivConnector
from connectors.clinicaltrials import ClinicalTrialsConnector
from connectors.fda_orphan import FdaOrphanConnector
from connectors.nord import NordConnector
from connectors.orphanet import OrphanetConnector
from connectors.preprints import PreprintsConnector
from connectors.pubmed import PubMedConnector
from models.document_envelope import DocumentEnvelope
from observability.instrumentation import traced_span
from observability.agent_metrics import instrument_agent_run
from services.entity_linker import link_disease, link_entities
from services.pubmed_live import fetch_live_pubmed
from services.qdrant_retrieval import retrieve_literature
from services.seed_loader import is_seed_disease
from services.seed_sources import require_resolved_disease

logger = logging.getLogger(__name__)

MIN_QDRANT_HITS = 2
MAX_CONNECTOR_ROUNDS = 2

REFORMULATIONS = [
    "treatment therapy drug",
    "symptoms diagnosis genetics",
    "clinical trial recruiting eligibility",
]

INTENT_QUERIES: dict[str, str] = {
    "drug_discovery": "{disease} drug discovery pipeline novel therapy gene therapy",
    "prevention": "{disease} prevention early intervention screening prophylaxis",
    "new_developments": "{disease} recent advances clinical trial breakthrough 2024 2025",
    "standard_of_care": "{disease} treatment guidelines enzyme replacement standard care",
    "treatment symptoms diagnosis": "treatment therapy drug symptoms diagnosis genetics",
}


class ResearchAgent:
    """Seed-scoped research agent with Qdrant + live API fetch."""

    def __init__(self) -> None:
        self._connectors = {
            "pubmed": PubMedConnector(),
            "clinicaltrials": ClinicalTrialsConnector(),
            "orphanet": OrphanetConnector(),
            "nord": NordConnector(),
            "fda": FdaOrphanConnector(),
            "arxiv": ArxivConnector(),
            "preprints": PreprintsConnector(),
        }

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        settings = get_settings()
        disease_name = state.get("disease_name", "") or state.get("query", "")
        canonical = require_resolved_disease(state)
        query_text = state.get("query", "")
        catalog_tier = state.get("catalog_tier") or "unknown"
        route = state.get("query_route", "needs_literature_retrieval")
        query_intent = state.get("query_intent", "treatment symptoms diagnosis")
        research_intents: list[str] = list(state.get("research_intents") or [])

        if not settings.research_agent_enabled:
            logger.info("[ResearchAgent] Disabled via RESEARCH_AGENT_ENABLED")
            with instrument_agent_run("ResearchAgent") as m:
                m["_skipped"] = True
            return {**state, "research_skipped": True}

        if not canonical:
            logger.info("[ResearchAgent] Skipping — disease not resolved: %s", disease_name)
            with instrument_agent_run("ResearchAgent") as m:
                m["_skipped"] = True
            return {**state, "research_skipped": True, "research_docs": []}

        with instrument_agent_run("ResearchAgent") as metrics_meta:
            with traced_span(
                "research_agent",
                input_data={"disease_name": canonical, "route": route},
            ) as agent_meta:
                qdrant_chunks: list[dict[str, Any]] = []
                pubmed_chunks: list[dict[str, Any]] = []
                connector_chunks: list[dict[str, Any]] = []
                pubmed_metadata_path = state.get("pubmed_metadata_path")

                use_qdrant = (
                    is_seed_disease(canonical)
                    and catalog_tier == "featured"
                    and settings.corpus_mode != "live_only"
                )
                qdrant_chunks = (
                    retrieve_literature(query_text, canonical) if use_qdrant else []
                )
                if (
                    route == "cached_disease_answer"
                    and settings.cached_route_light_research
                    and catalog_tier == "featured"
                ):
                    merged = self._merge_chunks(qdrant_chunks, [], [])
                    merged = self._filter_untrusted_sources(merged)
                    agent_meta.update(
                        {
                            "qdrant_count": len(qdrant_chunks),
                            "pubmed_live_count": 0,
                            "connector_count": 0,
                            "merged_count": len(merged),
                            "iterations": 0,
                            "used_live_pubmed": False,
                            "cached_light_path": True,
                        }
                    )
                    metrics_meta.update(agent_meta)
                    metrics_meta["route"] = route
                    chunk_map = dict(state.get("chunk_map") or {})
                    for chunk in merged:
                        chunk_map[chunk["chunk_id"]] = chunk["text"]
                    return {
                        **state,
                        "disease_name": canonical,
                        "research_docs": merged,
                        "qdrant_sources": qdrant_chunks,
                        "pubmed_sources": [],
                        "connector_sources": [],
                        "pubmed_metadata_path": None,
                        "research_iterations": 0,
                        "research_skipped": False,
                        "chunk_map": chunk_map,
                    }

                research_mode = state.get("research_mode", "full")
                use_live = settings.research_live_fetch and research_mode in (
                    "full",
                    "live_priority",
                )
                if research_mode == "live_priority":
                    use_live = True
                elif research_mode == "corpus_only":
                    use_live = False

                if use_live and (
                    research_mode == "live_priority"
                    or len(qdrant_chunks) < MIN_QDRANT_HITS
                    or route
                    in (
                        "needs_literature_retrieval",
                        "needs_treatment_soc",
                        "needs_trial_match_v2",
                        "needs_graph_retrieval",
                        "needs_patient_guidance",
                        "needs_drug_discovery",
                        "needs_prevention_options",
                    )
                ):
                    pubmed_chunks, pubmed_metadata_path = fetch_live_pubmed(
                        disease_name=canonical,
                        query=query_text,
                        query_intent=query_intent,
                    )

                linked = link_disease(canonical)
                entities = link_entities([canonical, disease_name])
                sources = self._plan_sources(route)
                intent_rounds = self._build_intent_rounds(canonical, research_intents, query_intent)
                all_envelopes: list[DocumentEnvelope] = []
                iteration = 0

                while iteration < MAX_CONNECTOR_ROUNDS:
                    iteration += 1
                    intent = intent_rounds[min(iteration - 1, len(intent_rounds) - 1)]
                    batch = self._fetch_connectors(sources, canonical, intent, entities)
                    all_envelopes = self._merge_envelopes(all_envelopes, batch)
                    if len(all_envelopes) >= MIN_QDRANT_HITS:
                        break

                connector_chunks = []
                for e in all_envelopes:
                    if e.trust_tier <= 2:
                        chunk = self._envelope_to_chunk(e)
                        intent_label = self._intent_for_envelope(e, intent_rounds)
                        chunk["research_intent"] = intent_label
                        connector_chunks.append(chunk)
                merged = self._merge_chunks(qdrant_chunks, pubmed_chunks, connector_chunks)
                merged = self._filter_untrusted_sources(merged)

                agent_meta.update(
                    {
                        "qdrant_count": len(qdrant_chunks),
                        "pubmed_live_count": len(pubmed_chunks),
                        "connector_count": len(connector_chunks),
                        "merged_count": len(merged),
                        "iterations": iteration,
                        "used_live_pubmed": bool(pubmed_chunks),
                    }
                )
                metrics_meta.update(agent_meta)
                metrics_meta["route"] = route
                logger.info(
                    "[ResearchAgent] %s — qdrant=%d live_pubmed=%d connectors=%d",
                    canonical,
                    len(qdrant_chunks),
                    len(pubmed_chunks),
                    len(connector_chunks),
                )

                chunk_map = dict(state.get("chunk_map") or {})
                for chunk in merged:
                    chunk_map[chunk["chunk_id"]] = chunk["text"]

                return {
                    **state,
                    "disease_name": canonical,
                    "research_docs": merged,
                    "qdrant_sources": qdrant_chunks,
                    "pubmed_sources": pubmed_chunks,
                    "connector_sources": connector_chunks,
                    "pubmed_metadata_path": str(pubmed_metadata_path) if pubmed_metadata_path else None,
                    "research_iterations": iteration,
                    "research_skipped": False,
                }

    def _build_intent_rounds(
        self,
        disease_name: str,
        research_intents: list[str],
        fallback_intent: str,
    ) -> list[str]:
        if research_intents:
            rounds: list[str] = []
            for intent_key in research_intents[:MAX_CONNECTOR_ROUNDS]:
                template = INTENT_QUERIES.get(intent_key, intent_key)
                rounds.append(template.format(disease=disease_name))
            return rounds or [fallback_intent]
        return REFORMULATIONS[:MAX_CONNECTOR_ROUNDS]

    @staticmethod
    def _intent_for_envelope(envelope: DocumentEnvelope, intent_rounds: list[str]) -> str:
        text = (envelope.text or "").lower()
        title = (envelope.title or "").lower()
        combined = f"{title} {text}"
        if any(w in combined for w in ("drug discovery", "pipeline", "gene therapy", "novel")):
            return "drug_discovery"
        if any(w in combined for w in ("prevent", "prophylaxis", "early intervention", "screening")):
            return "prevention"
        if any(w in combined for w in ("2024", "2025", "recent", "breakthrough", "advance")):
            return "new_developments"
        if any(w in combined for w in ("guideline", "standard", "enzyme replacement", "treatment")):
            return "standard_of_care"
        return "general"

    def _plan_sources(self, route: str) -> list[str]:
        if route == "cached_disease_answer":
            return ["orphanet", "nord", "fda"]
        if route in ("needs_trial_match_v2", "needs_patient_guidance"):
            return ["clinicaltrials", "fda", "orphanet"]
        if route == "needs_drug_discovery":
            return ["pubmed", "preprints", "fda", "clinicaltrials"]
        if route == "needs_prevention_options":
            return ["pubmed", "orphanet", "clinicaltrials"]
        if route == "needs_treatment_soc":
            return ["orphanet", "fda", "nord", "pubmed", "clinicaltrials"]
        if route == "needs_diagnosis_explanation":
            return ["orphanet", "nord", "pubmed", "fda"]
        if route in ("needs_symptom_explanation", "needs_literature_retrieval"):
            return ["pubmed", "orphanet", "preprints", "arxiv"]
        return ["orphanet", "pubmed", "clinicaltrials"]

    def _fetch_connectors(
        self,
        sources: list[str],
        disease_name: str,
        intent: str,
        entities: list[str],
    ) -> list[DocumentEnvelope]:
        settings = get_settings()
        if settings.research_async_connectors and len(sources) > 1:
            try:
                return asyncio.run(
                    self._fetch_connectors_async(sources, disease_name, intent, entities)
                )
            except RuntimeError:
                pass
        query = ConnectorQuery(
            disease_name=disease_name,
            intent=intent,
            max_results=5,
            disease_entities=entities,
        )
        results: list[DocumentEnvelope] = []
        for source_name in sources:
            connector = self._connectors.get(source_name)
            if not connector:
                continue
            try:
                with traced_span(
                    "research_connector_fetch",
                    input_data={"connector": source_name, "disease_name": disease_name},
                ) as meta:
                    envelopes = connector.run(query)
                    results.extend(envelopes)
                    meta["doc_count"] = len(envelopes)
            except Exception as exc:
                logger.warning("[ResearchAgent] %s failed: %s", source_name, exc)
        return results

    async def _fetch_connectors_async(
        self,
        sources: list[str],
        disease_name: str,
        intent: str,
        entities: list[str],
    ) -> list[DocumentEnvelope]:
        query = ConnectorQuery(
            disease_name=disease_name,
            intent=intent,
            max_results=5,
            disease_entities=entities,
        )

        async def _one(source_name: str) -> list[DocumentEnvelope]:
            connector = self._connectors.get(source_name)
            if not connector:
                return []
            try:
                with traced_span(
                    "research_connector_fetch",
                    input_data={"connector": source_name, "disease_name": disease_name},
                ) as meta:
                    if hasattr(connector, "async_fetch"):
                        raw = await connector.async_fetch(query)
                        envelopes = connector.normalize(raw, query)
                    else:
                        envelopes = await asyncio.to_thread(connector.run, query)
                    meta["doc_count"] = len(envelopes)
                    return envelopes
            except Exception as exc:
                logger.warning("[ResearchAgent] %s failed: %s", source_name, exc)
                return []

        batches = await asyncio.gather(*[_one(name) for name in sources])
        merged: list[DocumentEnvelope] = []
        for batch in batches:
            merged.extend(batch)
        return merged

    @staticmethod
    def _merge_envelopes(
        existing: list[DocumentEnvelope], new: list[DocumentEnvelope]
    ) -> list[DocumentEnvelope]:
        seen = {e.content_hash for e in existing}
        merged = list(existing)
        for envelope in new:
            if envelope.content_hash not in seen:
                seen.add(envelope.content_hash)
                merged.append(envelope)
        return merged

    @staticmethod
    def _envelope_to_chunk(envelope: DocumentEnvelope) -> dict[str, Any]:
        disease_label = ""
        if envelope.disease_entities:
            de = envelope.disease_entities[0]
            disease_label = de.orpha_code or de.name_raw
        return {
            "chunk_id": envelope.chunk_id(),
            "text": envelope.text,
            "disease_name": disease_label,
            "source": envelope.source,
            "source_id": envelope.source_id,
            "title": envelope.title,
            "url": envelope.url,
            "trust_tier": envelope.trust_tier,
            "doc_type": envelope.doc_type,
            "score": 0.0,
            "retrieval_path": "research_connector",
        }

    @staticmethod
    def _filter_untrusted_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        from observability.instrumentation import record_guardrail_event
        from tools.scrape_guard import is_allowed_scrape_url

        settings = get_settings()
        valid: list[dict[str, Any]] = []
        for c in chunks:
            tier = c.get("trust_tier", 99)
            if isinstance(tier, str) and tier.isdigit():
                tier = int(tier)
            if isinstance(tier, int) and tier > 2:
                record_guardrail_event("untrusted_tier_dropped", str(c.get("chunk_id", "")))
                continue
            url = c.get("url") or c.get("source_url") or ""
            if c.get("source") == "web" and url and not is_allowed_scrape_url(url, settings):
                record_guardrail_event("untrusted_scrape_dropped", url[:120])
                continue
            valid.append(c)
        return valid

    @staticmethod
    def _merge_chunks(*chunk_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for chunks in chunk_lists:
            for chunk in chunks:
                cid = chunk.get("chunk_id", "")
                if cid and cid not in seen:
                    seen.add(cid)
                    merged.append(chunk)
        return merged
