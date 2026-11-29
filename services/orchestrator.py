"""
LangGraph orchestrator — query router + conditional retrieval + CRAG + synthesis + QA.

Flow:
  route → parse_query → (clarify | retrieve | not_found) → grade_retrieval
       → (corrective_retrieve ↺ | synthesize) → evidence_verification

Agent allocation by route (25 seed diseases):
  latest research     → Scraper + ResearchAgent (live) + research_summary synthesis
  what is X           → Chroma + Scraper + definitional synthesis
  symptoms of X       → Chroma + Scraper + ResearchAgent (corpus) + symptoms synthesis
  unclear / generic   → clarification follow-up (no retrieval)
"""

from __future__ import annotations

import logging
import math
import re
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agents.clinical_agent import ClinicalAgent
from agents.evidence_verification_agent import EvidenceVerificationAgent
from agents.research_agent import ResearchAgent
from agents.scraper_agent import ScraperAgent
from config.settings import get_settings
from observability.instrumentation import langgraph_config, traced_span
from observability.langfuse_client import get_client
from observability.trace_context import get_trace_id, set_trace_id
from observability.agent_metrics import (
    clear_pipeline_metrics,
    get_pipeline_metrics,
    instrument_agent_run,
    start_pipeline_metrics,
)
from services.agent_allocator import allocate_agents
from services.clarification_service import build_clarification_response, query_has_symptom_hints
from services.corrective_retrieve import corrective_retrieve
from services.disease_resolver import NOT_FOUND_MESSAGE, resolve_disease
from services.entity_linker import link_disease
from services.graph_retrieval import answer_relationship_query
from services.intent_planner import resolve_intent
from services.patient_context import (
    extract_patient_context_from_query,
    merge_patient_context,
)
from services.pubmed_live import fetch_live_pubmed
from services.query_router import RouteType
from services.retrieval_grader import grade_retrieval
from services.seed_loader import is_seed_disease
from config.agent_models import get_agent_model_config
from tools.disease_store import search_diseases
from tools.citation_guard import normalize_citations
from tools.llm_synthesis import synthesize_answer

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficient evidence in the retrieved context to write a "
    "fully cited answer. Review the sources and trial matches below, or try a "
    "more specific question."
)


def _trial_abstain_fallback(trial_matches: list[dict[str, Any]]) -> str:
    if not trial_matches:
        return INSUFFICIENT_EVIDENCE_MESSAGE
    lines = [
        "Retrieval confidence was too low for a fully cited narrative. "
        "These trials were surfaced from our index — confirm eligibility on ClinicalTrials.gov:",
        "",
    ]
    for trial in trial_matches[:6]:
        nct = trial.get("nct_id") or "NCT —"
        title = (trial.get("title") or "Untitled trial")[:140]
        status = trial.get("status") or "unknown"
        fit = trial.get("fit_label") or "unclear"
        lines.append(f"• **{nct}** — {title}")
        lines.append(f"  Status: {status}; fit: {fit.replace('_', ' ')}")
    return "\n".join(lines)

THIN_COVERAGE_MESSAGE = (
    "We could not find strong offline corpus for this disease. "
    "The answer below uses live PubMed and registry sources only — verify critical details "
    "against primary literature."
)


class PipelineState(TypedDict, total=False):
    query: str
    disease_filter: str | None
    query_route: RouteType
    disease_name: str
    synonyms: str
    match_score: float | None
    match_method: str
    query_intent: str
    csv_fallback_match: dict[str, Any] | None
    retrieved_chunks: list[dict[str, Any]]
    research_docs: list[dict[str, Any]]
    chunk_map: dict[str, str]
    synthesis_output: str
    verified_output: str
    llm_provider: str | None
    llm_error: str | None
    citations: list[dict[str, str]]
    hallucination_flags: list[str]
    hallucination_rate: float
    evidence_verification_skipped: bool
    retrieval_iterations: int
    pubmed_metadata_path: str | None
    chroma_sources: list[dict[str, Any]]
    qdrant_sources: list[dict[str, Any]]
    pubmed_sources: list[dict[str, Any]]
    graph_sources: list[dict[str, Any]]
    scraped_chunks: list[dict[str, Any]]
    scraper_called: bool
    connector_sources: list[dict[str, Any]]
    verification_flags: list[str]
    crag_confidence: float
    crag_action: str
    crag_corrective_loops: int
    conflicting_evidence: bool
    crag_chunk_conflicts: list[str]
    research_mode: str
    synthesis_mode: str
    run_scraper: bool
    run_research: bool
    run_graph: bool
    run_crag: bool
    run_clinical: bool
    force_evidence_verification: bool
    agent_plan: list[str]
    agent_contributions: dict[str, int]
    research_intents: list[str]
    patient_context: dict[str, Any]
    patient_document_text: str
    patient_mode: bool
    intent_planner_used: bool
    route_confidence: float
    trial_matches: list[dict[str, Any]]
    unsupported_claims: list[str]
    verified_claim_count: int
    verification_check_results: list[dict[str, Any]]
    verification_status: str
    status: str


def _route_query(state: PipelineState) -> PipelineState:
    query = state.get("query", "").strip()
    has_document = bool(state.get("patient_document_text"))
    with traced_span("route_query", input_data={"query_len": len(query)}) as meta:
        intent = resolve_intent(
            query,
            state.get("disease_filter"),
            has_document=has_document,
            patient_mode=bool(state.get("patient_mode")),
        )
        logger.info(
            "[orchestrator] Query route: %s (planner=%s confidence=%.2f)",
            intent.route,
            intent.planner_used,
            intent.confidence,
        )
        meta.update(
            {
                "query_route": intent.route,
                "intent_planner_used": intent.planner_used,
                "route_confidence": intent.confidence,
                "research_intents": intent.research_intents,
            }
        )
    return {
        **state,
        "query_route": intent.route,
        "research_intents": intent.research_intents,
        "intent_planner_used": intent.planner_used,
        "route_confidence": intent.confidence,
    }


def _parse_query(state: PipelineState) -> PipelineState:
    query = state.get("query", "").strip()
    route = state.get("query_route", "needs_literature_retrieval")

    with traced_span("parse_query", input_data={"query_len": len(query)}) as meta:
        orpha_code = ""
        catalog_tier = "unknown"
        if route == "needs_clarification":
            resolution_disease = ""
            match_method = "clarification"
            match_score = 0.0
            synonyms = ""
            query_intent = query
            fallback = None
        else:
            resolution = resolve_disease(
                query,
                state.get("disease_filter"),
                skip_llm=bool(state.get("skip_llm")),
            )
            resolution_disease = resolution.disease_name
            match_method = resolution.match_method
            match_score = resolution.match_score
            synonyms = resolution.synonyms
            query_intent = resolution.query_intent
            fallback = resolution.fallback_match
            orpha_code = resolution.orpha_code or ""
            catalog_tier = resolution.catalog_tier or "unknown"
            if orpha_code:
                from services.graph_registry import ensure_disease_graph_node

                ensure_disease_graph_node(
                    disease_name=resolution_disease,
                    orpha_code=orpha_code,
                )
            logger.info(
                "[orchestrator] Detected disease='%s' method=%s score=%.2f",
                resolution_disease,
                match_method,
                match_score,
            )
            # The resolver uses inf as "no match" (worst distance). inf is not valid
            # JSON, so expose None downstream. QA routing treats None and inf alike.
            if not math.isfinite(match_score):
                match_score = None

        disease_resolved = bool(resolution_disease) and match_method not in (
            "not_found",
            "clarification",
        )

        patient_ctx = merge_patient_context(
            state.get("patient_context") or {},
            extract_patient_context_from_query(query, skip_llm=bool(state.get("skip_llm"))),
        )
        if state.get("patient_document_text"):
            doc_ctx = extract_patient_context_from_query(
                state["patient_document_text"],
                skip_llm=True,
            )
            doc_ctx["document_text"] = state["patient_document_text"][:8000]
            patient_ctx = merge_patient_context(patient_ctx, doc_ctx)

        plan = allocate_agents(route, disease_resolved=disease_resolved)
        research_mode = plan.research_mode
        if catalog_tier == "catalog":
            research_mode = "live_priority"

        # Symptom-only query with no resolved disease → ask clarifying questions
        if (
            route != "needs_clarification"
            and not disease_resolved
            and query_has_symptom_hints(query)
        ):
            plan = allocate_agents("needs_clarification", disease_resolved=False)
            route = "needs_clarification"
            match_method = "clarification_symptoms"

        meta.update(
            {
                "disease_name": resolution_disease,
                "match_method": match_method,
                "match_score": match_score,
                "query_route": route,
                "agent_plan": plan.active_agents(),
                "synthesis_mode": plan.synthesis_mode,
            }
        )

    return {
        **state,
        "query_route": route,
        "disease_name": resolution_disease,
        "synonyms": synonyms,
        "match_score": match_score,
        "match_method": match_method,
        "query_intent": query_intent,
        "csv_fallback_match": fallback,
        "agent_plan": plan.active_agents(),
        "research_mode": research_mode,
        "synthesis_mode": plan.synthesis_mode,
        "orpha_code": orpha_code,
        "catalog_tier": catalog_tier,
        "retrieval_mode": "live" if catalog_tier == "catalog" else "hybrid",
        "run_scraper": plan.run_scraper,
        "run_research": plan.run_research,
        "run_graph": plan.run_graph,
        "run_crag": plan.run_crag,
        "run_clinical": plan.run_clinical,
        "force_evidence_verification": plan.force_evidence_verification,
        "patient_context": patient_ctx,
    }


def _after_parse(state: PipelineState) -> Literal["clarify", "retrieve", "not_found"]:
    route = state.get("query_route", "")
    match_method = state.get("match_method", "")

    if route == "needs_clarification" or match_method.startswith("clarification"):
        return "clarify"

    if match_method == "not_found" or not state.get("disease_name"):
        return "not_found"

    settings = get_settings()
    if settings.seed_only_mode and not is_seed_disease(state.get("disease_name", "")):
        return "not_found"

    return "retrieve"


def _clarify(state: PipelineState) -> PipelineState:
    query = state.get("query", "")
    with traced_span("clarify", input_data={"query_len": len(query)}) as meta:
        message = build_clarification_response(query)
        meta["agent_plan"] = state.get("agent_plan", [])
    return {
        **state,
        "synthesis_output": message,
        "verified_output": message,
        "retrieved_chunks": [],
        "research_docs": [],
        "chunk_map": {},
        "citations": [],
        "llm_provider": None,
        "llm_error": None,
        "status": "needs_clarification",
        "evidence_verification_skipped": True,
    }


def _should_retrieve(state: PipelineState) -> Literal["retrieve", "not_found"]:
    """Legacy alias — use _after_parse in graph."""
    branch = _after_parse(state)
    return "not_found" if branch == "not_found" else "retrieve"


def _disease_not_found(state: PipelineState) -> PipelineState:
    settings = get_settings()
    disease_name = state.get("disease_name", "")
    message = NOT_FOUND_MESSAGE
    if (
        settings.seed_only_mode
        and disease_name
        and state.get("match_method") != "not_found"
        and not is_seed_disease(disease_name)
    ):
        message = THIN_COVERAGE_MESSAGE

    return {
        **state,
        "synthesis_output": message,
        "verified_output": message,
        "retrieved_chunks": [],
        "research_docs": [],
        "chroma_sources": [],
        "qdrant_sources": [],
        "pubmed_sources": [],
        "chunk_map": {},
        "citations": [],
        "llm_provider": None,
        "llm_error": None,
        "status": "not_found",
    }


def _match_to_chunk(match: dict[str, Any]) -> dict[str, Any]:
    name = match["disease_name"]
    chunk_id = re.sub(r"[^\w]+", "_", name)[:60]
    desc = match.get("description", "")
    text = (
        f"Disease: {name}\n"
        f"Synonyms: {match.get('synonyms', '')}\n"
        f"Description: {desc[:4000]}"
    )
    return {
        "text": text,
        "chunk_id": chunk_id,
        "disease_name": name,
        "synonyms": match.get("synonyms", ""),
        "source": match.get("source", "chroma_db"),
        "title": name,
        "score": match.get("score"),
        "trust_tier": 1,
        "doc_type": "disease_profile",
    }


def _retrieve_disease_index(state: PipelineState) -> PipelineState:
    """Retrieve from Chroma disease index; CSV record used only if Chroma empty."""
    disease_name = state.get("disease_name", "")
    search_query = disease_name or state.get("query", "")

    matches = search_diseases(search_query, k=3, exact_name=disease_name or None)

    if not matches:
        csv_match = state.get("csv_fallback_match")
        if csv_match:
            matches = [csv_match]

    chunks: list[dict[str, Any]] = []
    chunk_map: dict[str, str] = {}
    for match in matches:
        chunk = _match_to_chunk(match)
        chunks.append(chunk)
        chunk_map[chunk["chunk_id"]] = chunk["text"]

    return {**state, "retrieved_chunks": chunks, "chunk_map": chunk_map}


def _merge_chunks_into_state(
    merged_chunks: list[dict[str, Any]],
    chunk_map: dict[str, str],
    new_chunks: list[dict[str, Any]],
) -> None:
    for chunk in new_chunks:
        cid = chunk.get("chunk_id", "")
        if cid and cid not in chunk_map:
            merged_chunks.append(chunk)
            chunk_map[cid] = chunk["text"]


def _retrieve_literature_extras(state: PipelineState) -> dict[str, Any]:
    """Run ResearchAgent for seed diseases (Qdrant + live + connectors)."""
    agent_result = ResearchAgent().run(dict(state))
    return {
        "extra_chunks": agent_result.get("research_docs", []),
        "retrieval_iterations": agent_result.get("research_iterations", 0),
        "qdrant_chunks": agent_result.get("qdrant_sources", []),
        "pubmed_chunks": agent_result.get("pubmed_sources", []),
        "connector_chunks": agent_result.get("connector_sources", []),
        "pubmed_metadata_path": agent_result.get("pubmed_metadata_path"),
    }


def _aggregate_agent_outputs(
    merged_chunks: list[dict[str, Any]],
    chunk_map: dict[str, str],
    *,
    chroma_count: int,
    scraper_count: int,
    research_count: int,
    graph_count: int,
    patient_doc_count: int,
    clinical_count: int,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    """Build unified chunk_map and agent contribution metadata."""
    contributions = {
        "chroma": chroma_count,
        "scraper": scraper_count,
        "research": research_count,
        "graph": graph_count,
        "patient_doc": patient_doc_count,
        "clinical": clinical_count,
    }
    return merged_chunks, chunk_map, contributions


def _trial_to_chunk(trial: dict[str, Any], index: int) -> dict[str, Any]:
    nct = trial.get("nct_id", f"trial_{index}")
    chunk_id = re.sub(r"[^\w]+", "_", nct)[:60]
    text = (
        f"Clinical Trial: {trial.get('title', '')}\n"
        f"NCT ID: {nct}\n"
        f"Status: {trial.get('status', '')}\n"
        f"Phase: {trial.get('phase', '')}\n"
        f"Eligibility: {str(trial.get('eligibility', ''))[:2000]}"
    )
    return {
        "text": text,
        "chunk_id": chunk_id,
        "title": trial.get("title", nct),
        "source": "clinical_trials",
        "trust_tier": 1,
        "doc_type": "clinical_trial",
        "url": trial.get("url", ""),
    }


def _retrieve(state: PipelineState) -> PipelineState:
    """Chroma index + ScraperAgent + ResearchAgent + graph path for seed diseases."""
    state = _retrieve_disease_index(state)
    chroma_sources = list(state.get("retrieved_chunks", []))
    chunk_map = dict(state.get("chunk_map", {}))
    merged_chunks = list(chroma_sources)

    disease_name = state.get("disease_name", "") or state.get("query", "")
    query_text = state.get("query", "")

    scraped_chunks: list[dict[str, Any]] = []
    qdrant_chunks: list[dict[str, Any]] = []
    pubmed_chunks: list[dict[str, Any]] = []
    connector_chunks: list[dict[str, Any]] = []
    graph_chunks: list[dict[str, Any]] = []
    patient_doc_chunks: list[dict[str, Any]] = []
    clinical_chunks: list[dict[str, Any]] = []
    json_path = None
    scraper_called = False
    trial_matches: list[dict[str, Any]] = []

    patient_ctx = state.get("patient_context") or {}
    doc_text = patient_ctx.get("document_text") or state.get("patient_document_text", "")
    if doc_text:
        doc_chunk_id = "patient_document_0"
        patient_doc_chunks = [{
            "text": doc_text[:8000],
            "chunk_id": doc_chunk_id,
            "title": "Patient-provided document",
            "source": "patient_document",
            "trust_tier": 3,
            "doc_type": "patient_document",
        }]
        _merge_chunks_into_state(merged_chunks, chunk_map, patient_doc_chunks)

    if is_seed_disease(disease_name):
        run_scraper = state.get("run_scraper", True)
        run_research = state.get("run_research", False)
        run_graph = state.get("run_graph", False)
        run_clinical = state.get("run_clinical", False)

        if run_scraper:
            scraper_result = ScraperAgent().run(dict(state))
            scraped_chunks = scraper_result.get("scraped_chunks") or []
            scraper_called = bool(scraper_result.get("scraper_called"))
            _merge_chunks_into_state(merged_chunks, chunk_map, scraped_chunks)
        else:
            scraper_result = dict(state)

        if run_research:
            extras = _retrieve_literature_extras(
                {
                    **state,
                    **scraper_result,
                    "research_mode": state.get("research_mode", "full"),
                }
            )
            qdrant_chunks = extras.get("qdrant_chunks") or []
            pubmed_chunks = extras.get("pubmed_chunks") or []
            connector_chunks = extras.get("connector_chunks") or []
            json_path = extras.get("pubmed_metadata_path")
            extra_chunks = extras.get("extra_chunks") or []
            _merge_chunks_into_state(merged_chunks, chunk_map, extra_chunks)
            retrieval_iterations = extras.get("retrieval_iterations", 0)
        else:
            retrieval_iterations = 0

        if run_graph:
            linked = link_disease(disease_name)
            orpha = linked.get("orpha_code", "")
            if orpha and get_settings().graph_retrieval_enabled:
                try:
                    graph_chunks, _graph_meta = answer_relationship_query(
                        query_text, orpha, hops=2
                    )
                    _merge_chunks_into_state(merged_chunks, chunk_map, graph_chunks)
                except Exception as exc:
                    logger.warning("[orchestrator] Graph retrieval failed: %s", exc)

        if run_clinical:
            clinical_result = ClinicalAgent().run({**state, "patient_context": patient_ctx})
            trial_matches = clinical_result.get("trial_matches") or []
            clinical_chunks = [
                _trial_to_chunk(t, i) for i, t in enumerate(trial_matches[:5])
            ]
            _merge_chunks_into_state(merged_chunks, chunk_map, clinical_chunks)
    else:
        pubmed_chunks, json_path = fetch_live_pubmed(
            disease_name=disease_name,
            query=query_text,
            query_intent=state.get("query_intent", ""),
        )
        _merge_chunks_into_state(merged_chunks, chunk_map, pubmed_chunks)
        retrieval_iterations = 0

    research_doc_count = len(qdrant_chunks) + len(pubmed_chunks) + len(connector_chunks)
    merged_chunks, chunk_map, agent_contributions = _aggregate_agent_outputs(
        merged_chunks,
        chunk_map,
        chroma_count=len(chroma_sources),
        scraper_count=len(scraped_chunks),
        research_count=research_doc_count,
        graph_count=len(graph_chunks),
        patient_doc_count=len(patient_doc_chunks),
        clinical_count=len(clinical_chunks),
    )

    return {
        **state,
        "retrieved_chunks": merged_chunks,
        "research_docs": merged_chunks,
        "chunk_map": chunk_map,
        "chroma_sources": chroma_sources,
        "qdrant_sources": qdrant_chunks,
        "pubmed_sources": pubmed_chunks,
        "connector_sources": connector_chunks,
        "scraped_chunks": scraped_chunks,
        "scraper_called": scraper_called,
        "graph_sources": graph_chunks,
        "pubmed_metadata_path": str(json_path) if json_path else None,
        "retrieval_iterations": retrieval_iterations,
        "agent_contributions": agent_contributions,
        "trial_matches": trial_matches,
    }


def _retrieve_with_trace(state: PipelineState) -> PipelineState:
    with traced_span("retrieve") as meta:
        result = _retrieve(state)
        meta.update(
            {
                "chroma_count": len(result.get("chroma_sources") or []),
                "qdrant_count": len(result.get("qdrant_sources") or []),
                "pubmed_live_count": len(result.get("pubmed_sources") or []),
                "extra_count": len(result.get("research_docs") or [])
                - len(result.get("qdrant_sources") or [])
                - len(result.get("pubmed_sources") or []),
                "retrieval_agent_iterations": result.get("retrieval_iterations", 0),
                "used_live_pubmed": len(result.get("pubmed_sources") or []) > 0,
                "used_qdrant": len(result.get("qdrant_sources") or []) > 0,
                "graph_count": len(result.get("graph_sources") or []),
                "scraper_count": len(result.get("scraped_chunks") or []),
                "scraper_agent_called": result.get("scraper_called", False),
            }
        )
    return result


def _grade_retrieval(state: PipelineState) -> PipelineState:
    settings = get_settings()
    chunks = state.get("retrieved_chunks") or []
    query = state.get("query", "")

    if not settings.crag_enabled or not state.get("run_crag", True):
        return {
            **state,
            "crag_confidence": 1.0,
            "crag_action": "proceed",
            "crag_corrective_loops": state.get("crag_corrective_loops", 0),
        }

    with traced_span("grade_retrieval", input_data={"chunk_count": len(chunks)}) as meta:
        result = grade_retrieval(
            query,
            chunks,
            corrective_loops=int(state.get("crag_corrective_loops") or 0),
        )
        meta.update(
            {
                "confidence": result["confidence"],
                "action": result["action"],
                "top_scores": result.get("scores", []),
                "corrective_loops": state.get("crag_corrective_loops", 0),
            }
        )

    relevant = result.get("relevant_chunks") or chunks
    chunk_map = {c["chunk_id"]: c["text"] for c in relevant}

    return {
        **state,
        "retrieved_chunks": relevant,
        "chunk_map": chunk_map,
        "crag_confidence": result["confidence"],
        "crag_action": result["action"],
        "crag_corrective_loops": state.get("crag_corrective_loops", 0),
        "conflicting_evidence": bool(result.get("conflicting_evidence")),
        "crag_chunk_conflicts": result.get("crag_chunk_conflicts") or [],
    }


def _should_after_grade(
    state: PipelineState,
) -> Literal["synthesize", "corrective_retrieve", "abstain"]:
    settings = get_settings()
    if not settings.crag_enabled or not state.get("run_crag", True):
        return "synthesize"
    action = state.get("crag_action")
    if action == "abstain":
        return "abstain"
    if action == "proceed":
        return "synthesize"
    loops = int(state.get("crag_corrective_loops") or 0)
    if loops >= settings.crag_max_corrective_loops:
        return "abstain"
    return "corrective_retrieve"


def _crag_abstain(state: PipelineState) -> PipelineState:
    trials = state.get("trial_matches") or []
    message = _trial_abstain_fallback(trials) if trials else INSUFFICIENT_EVIDENCE_MESSAGE
    with traced_span(
        "crag_abstain",
        input_data={
            "confidence": state.get("crag_confidence"),
            "trial_fallback": bool(trials),
        },
    ):
        pass
    return {
        **state,
        "synthesis_output": message,
        "verified_output": message,
        "llm_provider": None,
        "llm_error": "crag_abstain",
        "citations": [],
        "evidence_verification_skipped": True,
    }


def _corrective_retrieve_node(state: PipelineState) -> PipelineState:
    with traced_span("corrective_retrieve") as meta:
        result = corrective_retrieve(dict(state))
        meta["new_chunks"] = result.get("corrective_chunks_added", 0)
        meta["corrective_loop"] = result.get("crag_corrective_loops", 0)
    return result  # type: ignore[return-value]


def _synthesize(state: PipelineState) -> PipelineState:
    chunks = state.get("retrieved_chunks", [])
    question = state.get("query", "")

    if not chunks:
        return {
            **state,
            "synthesis_output": NOT_FOUND_MESSAGE,
            "llm_provider": None,
            "llm_error": None,
            "citations": [],
        }

    context_parts = [
        f"[CHUNK:{chunk['chunk_id']}]\n{chunk['text']}" for chunk in chunks
    ]
    context = "\n\n".join(context_parts)
    if state.get("conflicting_evidence"):
        conflict_ids = state.get("crag_chunk_conflicts") or []
        conflict_note = (
            "[CONFLICTING EVIDENCE] Retrieved sources may disagree. "
            "Call out uncertainty explicitly and cite both sides where applicable."
        )
        if conflict_ids:
            conflict_note += f" Flagged chunk ids: {', '.join(conflict_ids[:8])}."
        context = conflict_note + "\n\n" + context
    chunk_map = {c["chunk_id"]: c["text"] for c in chunks}

    with traced_span("synthesize", input_data={"chunk_count": len(chunks), "mode": state.get("synthesis_mode")}) as meta:
        with instrument_agent_run("Synthesis") as synth_metrics:
            result = synthesize_answer(
                context,
                question,
                mode=state.get("synthesis_mode", "general"),
                patient_context=state.get("patient_context"),
                trial_matches=state.get("trial_matches"),
            )
            synth_metrics.update(
                {
                    "synthesis_mode": state.get("synthesis_mode", "general"),
                    "chunk_count": len(chunks),
                    "llm_provider": result.get("llm_provider"),
                    "answer_chars": len(result.get("answer") or ""),
                }
            )
            meta.update(
                {
                    "llm_provider": result.get("llm_provider"),
                    "llm_error": result.get("llm_error"),
                }
            )

    answer = normalize_citations(result.get("answer") or "", chunk_map)

    citations = [
        {
            "chunk_id": str(c.get("chunk_id", "")),
            "title": c.get("title", c.get("disease_name", "")),
            "source": c.get("source", ""),
            "score": str(c.get("score", "")),
        }
        for c in chunks
    ]

    return {
        **state,
        "synthesis_output": answer,
        "chunk_map": chunk_map,
        "llm_provider": result.get("llm_provider"),
        "llm_error": result.get("llm_error"),
        "citations": citations,
    }


def _should_run_evidence_verification(
    state: PipelineState,
) -> Literal["evidence_verification", "skip_evidence_verification"]:
    if state.get("status") in ("not_found", "needs_clarification"):
        return "skip_evidence_verification"

    settings = get_settings()
    if (
        settings.cached_route_skip_evidence_verification
        and state.get("query_route") == "cached_disease_answer"
    ):
        return "skip_evidence_verification"
    if state.get("force_evidence_verification") or state.get("query_route") == "needs_patient_guidance":
        return "evidence_verification"
    if settings.evidence_verification_always_on:
        return "evidence_verification"
    if state.get("match_method") == "user_override":
        return "skip_evidence_verification"
    score = state.get("match_score")
    if score is not None and score < settings.evidence_verification_confidence_threshold:
        return "skip_evidence_verification"
    return "evidence_verification"


def _run_evidence_verification(state: PipelineState) -> PipelineState:
    with traced_span("evidence_verification", input_data={"agent": "EvidenceVerificationAgent"}) as meta:
        result = EvidenceVerificationAgent().run(dict(state))
        meta.update(
            {
                "hallucination_flags": len(result.get("hallucination_flags") or []),
                "hallucination_rate": result.get("hallucination_rate", 0),
                "verification_flags": result.get("verification_flags") or [],
            }
        )
    return {
        **state,
        "verified_output": result.get("verified_output", state.get("synthesis_output", "")),
        "hallucination_flags": result.get("hallucination_flags", []),
        "hallucination_rate": result.get("hallucination_rate", 0.0),
        "evidence_verification_skipped": False,
        "verification_flags": result.get("verification_flags", []),
        "unsupported_claims": result.get("unsupported_claims", []),
        "verified_claim_count": result.get("verified_claim_count", 0),
        "verification_check_results": result.get("verification_check_results", []),
        "verification_status": result.get("verification_status", "fail"),
    }


def _skip_evidence_verification(state: PipelineState) -> PipelineState:
    with traced_span("evidence_verification_skipped", input_data={"reason": "verification_gate"}):
        pass
    return {
        **state,
        "verified_output": state.get("synthesis_output", ""),
        "hallucination_flags": [],
        "hallucination_rate": 0.0,
        "evidence_verification_skipped": True,
        "verification_check_results": [],
        "verification_status": "skipped",
    }


def build_graph():
    graph = StateGraph(PipelineState)
    graph.add_node("route", _route_query)
    graph.add_node("parse_query", _parse_query)
    graph.add_node("clarify", _clarify)
    graph.add_node("not_found", _disease_not_found)
    graph.add_node("retrieve", _retrieve_with_trace)
    graph.add_node("grade_retrieval", _grade_retrieval)
    graph.add_node("corrective_retrieve", _corrective_retrieve_node)
    graph.add_node("crag_abstain", _crag_abstain)
    graph.add_node("synthesize", _synthesize)
    graph.add_node("evidence_verification", _run_evidence_verification)
    graph.add_node("skip_evidence_verification", _skip_evidence_verification)

    graph.set_entry_point("route")
    graph.add_edge("route", "parse_query")
    graph.add_conditional_edges(
        "parse_query",
        _after_parse,
        {"clarify": "clarify", "retrieve": "retrieve", "not_found": "not_found"},
    )
    graph.add_edge("clarify", END)
    graph.add_edge("not_found", END)
    graph.add_edge("retrieve", "grade_retrieval")
    graph.add_conditional_edges(
        "grade_retrieval",
        _should_after_grade,
        {
            "synthesize": "synthesize",
            "corrective_retrieve": "corrective_retrieve",
            "abstain": "crag_abstain",
        },
    )
    graph.add_edge("corrective_retrieve", "grade_retrieval")
    graph.add_edge("crag_abstain", "evidence_verification")
    graph.add_conditional_edges(
        "synthesize",
        _should_run_evidence_verification,
        {
            "evidence_verification": "evidence_verification",
            "skip_evidence_verification": "skip_evidence_verification",
        },
    )
    graph.add_edge("evidence_verification", END)
    graph.add_edge("skip_evidence_verification", END)

    return graph.compile()


def build_initial_pipeline_state(
    query: str,
    *,
    disease_filter: str | None = None,
    patient_context: dict[str, Any] | None = None,
    patient_document_text: str | None = None,
    patient_mode: bool = False,
) -> dict[str, Any]:
    initial_state: dict[str, Any] = {
        "query": query,
        "disease_filter": disease_filter,
    }
    if patient_context:
        initial_state["patient_context"] = patient_context
    if patient_document_text:
        initial_state["patient_document_text"] = patient_document_text
    if patient_mode:
        initial_state["patient_mode"] = True
    return initial_state


def finalize_pipeline_response(
    result: dict[str, Any],
    *,
    started: float,
    trace_id: str | None,
) -> dict[str, Any]:
    answer = result.get("verified_output") or result.get("synthesis_output", "")
    chunks = result.get("retrieved_chunks", [])
    if result.get("llm_error") == "crag_abstain":
        pipeline_status = "ok"
    else:
        pipeline_status = result.get("status") or (
            "ok"
            if chunks and result.get("llm_provider")
            else ("no_matches" if not chunks else "llm_failed")
        )

    duration_ms = int((time.perf_counter() - started) * 1000)
    agent_metrics = get_pipeline_metrics()
    with traced_span("pipeline_summary") as meta:
        meta.update(
            {
                "duration_ms": duration_ms,
                "scraper_agent_called": result.get("scraper_called", False),
                "agent_plan": result.get("agent_plan", []),
                "synthesis_mode": result.get("synthesis_mode"),
                "evidence_verification_skipped": result.get("evidence_verification_skipped"),
                "llm_provider": result.get("llm_provider"),
                "query_route": result.get("query_route"),
                "qdrant_sources": len(result.get("qdrant_sources") or []),
                "pubmed_sources": len(result.get("pubmed_sources") or []),
                "graph_sources": len(result.get("graph_sources") or []),
                "crag_confidence": result.get("crag_confidence"),
                "crag_corrective_loops": result.get("crag_corrective_loops", 0),
                "status": pipeline_status,
                "agent_metrics_count": len(agent_metrics),
            }
        )

    return {
        "answer": answer,
        "disease_name": result.get("disease_name", ""),
        "synonyms": result.get("synonyms", ""),
        "match_score": result.get("match_score"),
        "match_method": result.get("match_method", ""),
        "query_route": result.get("query_route", ""),
        "agent_plan": result.get("agent_plan", []),
        "synthesis_mode": result.get("synthesis_mode", ""),
        "llm_provider": result.get("llm_provider"),
        "llm_error": result.get("llm_error"),
        "citations": result.get("citations", []),
        "sources": chunks,
        "doc_count": len(chunks),
        "hallucination_flags": result.get("hallucination_flags", []),
        "hallucination_rate": result.get("hallucination_rate", 0.0),
        "verification_flags": result.get("verification_flags", []),
        "evidence_verification_skipped": result.get("evidence_verification_skipped", False),
        "retrieval_iterations": result.get("retrieval_iterations", 0),
        "pubmed_metadata_path": result.get("pubmed_metadata_path"),
        "chroma_sources": result.get("chroma_sources", []),
        "qdrant_sources": result.get("qdrant_sources", []),
        "pubmed_sources": result.get("pubmed_sources", []),
        "connector_sources": result.get("connector_sources", []),
        "scraped_chunks": result.get("scraped_chunks", []),
        "graph_sources": result.get("graph_sources", []),
        "crag_confidence": result.get("crag_confidence"),
        "crag_corrective_loops": result.get("crag_corrective_loops", 0),
        "status": pipeline_status,
        "is_seed_disease": is_seed_disease(result.get("disease_name", "")),
        "orpha_code": result.get("orpha_code", ""),
        "catalog_tier": result.get("catalog_tier", "unknown"),
        "retrieval_mode": result.get("retrieval_mode", ""),
        "is_catalog_disease": result.get("catalog_tier") in ("featured", "catalog"),
        "trace_id": trace_id or get_trace_id(),
        "agent_contributions": result.get("agent_contributions", {}),
        "research_intents": result.get("research_intents", []),
        "patient_context": result.get("patient_context", {}),
        "intent_planner_used": result.get("intent_planner_used", False),
        "route_confidence": result.get("route_confidence"),
        "trial_matches": result.get("trial_matches", []),
        "unsupported_claims": result.get("unsupported_claims", []),
        "verified_claim_count": result.get("verified_claim_count", 0),
        "verification_check_results": result.get("verification_check_results", []),
        "verification_status": result.get("verification_status")
        or ("skipped" if result.get("evidence_verification_skipped") else "applied"),
        "agent_metrics": agent_metrics,
        "pipeline_duration_ms": duration_ms,
        "agent_model_config": get_agent_model_config(),
        "conflicting_evidence": bool(result.get("conflicting_evidence")),
    }


def stream_pipeline_events(
    query: str,
    disease_filter: str | None = None,
    date_from: str | None = None,
    trace_id: str | None = None,
    patient_context: dict[str, Any] | None = None,
    patient_document_text: str | None = None,
    patient_mode: bool = False,
):
    """
    Sync generator: LangGraph stream updates plus final API payload.

    Yields dicts: {type: node_start|node_end|result, ...}
    """
    _ = date_from
    if trace_id:
        set_trace_id(trace_id)

    started = time.perf_counter()
    start_pipeline_metrics()
    try:
        initial_state = build_initial_pipeline_state(
            query,
            disease_filter=disease_filter,
            patient_context=patient_context,
            patient_document_text=patient_document_text,
            patient_mode=patient_mode,
        )
        app = build_graph()
        config = langgraph_config()
        graph_nodes = {
            "route",
            "parse_query",
            "clarify",
            "not_found",
            "retrieve",
            "grade_retrieval",
            "corrective_retrieve",
            "crag_abstain",
            "synthesize",
            "evidence_verification",
            "skip_evidence_verification",
        }
        final_state: dict[str, Any] | None = None

        for mode, chunk in app.stream(
            initial_state,
            config=config,
            stream_mode=["updates", "values"],
        ):
            if mode == "updates" and isinstance(chunk, dict):
                for node_name in chunk:
                    if node_name in graph_nodes:
                        yield {"type": "node_end", "node": node_name}
            elif mode == "values" and isinstance(chunk, dict):
                final_state = chunk

        if final_state is None:
            final_state = app.invoke(initial_state, config=config)

        payload = finalize_pipeline_response(
            final_state,
            started=started,
            trace_id=trace_id,
        )
        yield {"type": "result", "payload": payload}
    finally:
        clear_pipeline_metrics()


def run_pipeline(
    query: str,
    disease_filter: str | None = None,
    date_from: str | None = None,
    trace_id: str | None = None,
    patient_context: dict[str, Any] | None = None,
    patient_document_text: str | None = None,
    patient_mode: bool = False,
) -> dict[str, Any]:
    """Run the RAG pipeline synchronously."""
    _ = date_from
    if trace_id:
        set_trace_id(trace_id)

    started = time.perf_counter()
    langfuse = get_client()
    active_trace_id = trace_id or get_trace_id()
    trace_ctx = {"trace_id": active_trace_id} if active_trace_id else None
    start_pipeline_metrics()

    try:
        initial_state = build_initial_pipeline_state(
            query,
            disease_filter=disease_filter,
            patient_context=patient_context,
            patient_document_text=patient_document_text,
            patient_mode=patient_mode,
        )

        def _invoke_graph() -> dict[str, Any]:
            app = build_graph()
            config = langgraph_config()
            return app.invoke(initial_state, config=config)

        if langfuse and trace_ctx:
            from observability.redact import redact_payload

            with langfuse.start_as_current_observation(
                as_type="chain",
                name="run_pipeline",
                trace_context=trace_ctx,
                input=redact_payload(
                    {
                        "query_chars": len(query),
                        "patient_mode": patient_mode,
                        "has_patient_context": bool(patient_context),
                    }
                ),
            ) as pipeline_obs:
                result = _invoke_graph()
                pipeline_obs.update(
                    output=redact_payload(
                        {
                            "status": result.get("status"),
                            "query_route": result.get("query_route"),
                            "doc_count": len(result.get("retrieved_chunks") or []),
                            "llm_error": result.get("llm_error"),
                        }
                    )
                )
        else:
            result = _invoke_graph()

        return finalize_pipeline_response(
            result,
            started=started,
            trace_id=trace_id,
        )
    finally:
        clear_pipeline_metrics()
