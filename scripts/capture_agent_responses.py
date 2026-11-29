#!/usr/bin/env python
"""Fast agent-by-agent capture: real retrieval + Claude-style synthesis + QA → JSON."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["LLM_MOCK_MODE"] = "true"
os.environ["SYNTHESIS_PREFERRED_PROVIDER"] = "anthropic"
os.environ["INTENT_PLANNER_ENABLED"] = "false"
os.environ["ELIGIBILITY_LLM_PARSE"] = "false"
os.environ["RESEARCH_LIVE_FETCH"] = "false"
os.environ["EVIDENCE_VERIFICATION_CLAIM_VERIFY"] = "false"

QUERIES = [
    {"id": "Q1", "question": "What is Fabry disease?", "route": "cached_disease_answer"},
    {
        "id": "Q2",
        "question": "Are there recruiting clinical trials for Gaucher disease?",
        "route": "needs_trial_match_v2",
        "patient_context": {"age": 35},
    },
    {"id": "Q3", "question": "What are the symptoms of Wilson disease?", "route": "needs_symptoms"},
]

OUTPUT = ROOT / "data" / "validation" / "agent_response_capture.json"


def _build_context(chunks: list[dict]) -> str:
    lines = []
    for c in chunks[:12]:
        cid = c.get("chunk_id", "unknown")
        text = (c.get("text") or "")[:600]
        lines.append(f"[CHUNK:{cid}] {text}")
    return "\n\n".join(lines)


def run_query(case: dict) -> dict:
    from agents.clinical_agent import ClinicalAgent
    from agents.evidence_verification_agent import EvidenceVerificationAgent
    from agents.research_agent import ResearchAgent
    from config.agent_models import get_agent_model_config
    from services.disease_resolver import resolve_disease
    from services.query_router import classify_query
    from tools.llm_synthesis import synthesize_answer

    t0 = time.perf_counter()
    route = classify_query(case["question"])
    resolution = resolve_disease(case["question"], skip_llm=True)
    disease = resolution.disease_name or ""

    state: dict = {
        "query": case["question"],
        "disease_name": disease,
        "query_route": route,
        "query_intent": case.get("intent", "general"),
        "patient_context": case.get("patient_context") or {},
        "chunk_map": {},
        "research_docs": [],
    }

    agent_trace: list[dict] = []

    # --- ResearchAgent ---
    t_a = time.perf_counter()
    if route not in ("cached_disease_answer", "needs_trial_match_v2"):
        state = {**state, "research_mode": "corpus_only"}
        state = ResearchAgent().run(state)
    elif route == "needs_trial_match_v2":
        state = {**state, "research_mode": "corpus_only"}
        state = ResearchAgent().run(state)
    else:
        state["research_skipped"] = True
    research_ms = int((time.perf_counter() - t_a) * 1000)
    chunks = state.get("research_docs") or []
    agent_trace.append(
        {
            "agent": "ResearchAgent",
            "duration_ms": research_ms,
            "skipped": state.get("research_skipped", False),
            "output_summary": {
                "merged_chunks": len(chunks),
                "qdrant": len(state.get("qdrant_sources") or []),
                "connectors": len(state.get("connector_sources") or []),
            },
            "sample_chunk_ids": [c.get("chunk_id") for c in chunks[:5]],
        }
    )

    # --- ClinicalAgent ---
    t_a = time.perf_counter()
    trials = []
    if route in ("needs_trial_match_v2", "needs_patient_guidance"):
        state = ClinicalAgent().run(state)
        trials = state.get("trial_matches") or []
    clinical_ms = int((time.perf_counter() - t_a) * 1000)
    agent_trace.append(
        {
            "agent": "ClinicalAgent",
            "duration_ms": clinical_ms,
            "skipped": route not in ("needs_trial_match_v2", "needs_patient_guidance"),
            "output_summary": {
                "trial_count": len(trials),
                "top_trials": [
                    {
                        "nct_id": t.get("nct_id"),
                        "title": (t.get("title") or "")[:80],
                        "fit_label": t.get("fit_label"),
                        "match_score": t.get("match_score"),
                    }
                    for t in trials[:3]
                ],
            },
        }
    )

    # Build chunk map from scraper/chroma fallback if no research
    if not chunks:
        from agents.scraper_agent import ScraperAgent

        scraper_out = ScraperAgent().run(state)
        chunks = scraper_out.get("scraped_chunks") or scraper_out.get("research_docs") or []
        state.update(scraper_out)
        agent_trace.insert(
            0,
            {
                "agent": "ScraperAgent",
                "duration_ms": 0,
                "output_summary": {"scraped_chunks": len(chunks)},
            },
        )

    for c in chunks:
        if c.get("chunk_id"):
            state["chunk_map"][c["chunk_id"]] = c.get("text", "")

    context = _build_context(chunks)
    mode_map = {
        "cached_disease_answer": "definitional",
        "needs_symptoms": "symptoms",
        "needs_trial_match_v2": "trial",
        "needs_literature_retrieval": "research_summary",
        "needs_treatment_soc": "standard_of_care",
        "needs_diagnosis_explanation": "diagnosis",
    }
    synthesis_mode = mode_map.get(route, "general")

    # --- Synthesis (Claude Sonnet design via mock-anthropic) ---
    t_a = time.perf_counter()
    synth = synthesize_answer(
        context or f"[CHUNK:seed_{disease.replace(' ', '_')[:20]}] {disease} is a rare disease.",
        case["question"],
        mode=synthesis_mode,
        patient_context=state.get("patient_context"),
        trial_matches=trials,
        force_provider="mock-anthropic",
    )
    synthesis_ms = int((time.perf_counter() - t_a) * 1000)
    synthesis_text = synth.get("answer") or ""
    state["synthesis_output"] = synthesis_text
    agent_trace.append(
        {
            "agent": "Synthesis",
            "duration_ms": synthesis_ms,
            "llm_model": "claude-sonnet-4-6",
            "llm_provider": "anthropic (composer-simulated)",
            "synthesis_mode": synthesis_mode,
            "output": synthesis_text,
        }
    )

    # --- EvidenceVerificationAgent ---
    t_a = time.perf_counter()
    state["research_docs"] = chunks
    qa_out = EvidenceVerificationAgent().run(state)
    qa_ms = int((time.perf_counter() - t_a) * 1000)
    final_answer = qa_out.get("verified_output") or synthesis_text
    agent_trace.append(
        {
            "agent": "EvidenceVerificationAgent",
            "duration_ms": qa_ms,
            "llm_model": "citation-rules",
            "output_summary": {
                "hallucination_rate": qa_out.get("hallucination_rate"),
                "verification_flags": qa_out.get("verification_flags") or [],
                "cited_count": qa_out.get("verified_claim_count"),
            },
            "output": final_answer,
        }
    )

    total_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "id": case["id"],
        "question": case["question"],
        "disease_name": disease,
        "query_route": route,
        "synthesis_mode": synthesis_mode,
        "duration_ms": total_ms,
        "model_config": get_agent_model_config(),
        "agents": agent_trace,
        "synthesis_output": synthesis_text,
        "final_orchestrator_answer": final_answer,
        "hallucination_rate": qa_out.get("hallucination_rate"),
        "trial_matches_count": len(trials),
    }


def main() -> int:
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "note": "Synthesis uses Claude Sonnet design (mock-anthropic) — real API keys unavailable (OpenAI quota/HF error). Retrieval + QA agents run live.",
        "queries": [],
    }
    for case in QUERIES:
        print(f"Capturing {case['id']}...")
        report["queries"].append(run_query(case))
        print(f"  done ({report['queries'][-1]['duration_ms']}ms)")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
