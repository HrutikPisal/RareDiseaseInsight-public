"""Canonical LLM / compute model assignment per pipeline agent."""

from __future__ import annotations

from config.settings import get_settings


def get_agent_model_config() -> dict[str, dict[str, str | None]]:
    """Return configured model for each agent (None = no generative LLM)."""
    s = get_settings()
    from tools.nvidia_chat import nvidia_configured

    use_nvidia = nvidia_configured(s)
    fast_model = s.nvidia_fast_model if use_nvidia else s.haiku_model
    fast_provider = "nvidia" if use_nvidia else "anthropic"
    eligibility_model = fast_model if s.eligibility_llm_parse else "regex-rules"
    eligibility_provider = fast_provider if s.eligibility_llm_parse else "rules"
    ev_model = (
        fast_model if s.evidence_verification_claim_verify else "citation-rules"
    )
    ev_provider = fast_provider if s.evidence_verification_claim_verify else "rules"
    planner_model = fast_model if s.intent_planner_enabled else "regex-router"
    planner_provider = fast_provider if s.intent_planner_enabled else "rules"
    synthesis_model = s.nvidia_synthesis_model if use_nvidia else s.claude_model
    synthesis_provider = "nvidia" if use_nvidia else s.synthesis_preferred_provider

    return {
        "ResearchAgent": {
            "llm_model": None,
            "llm_provider": None,
            "embedding_model": s.embedding_model,
            "notes": "Qdrant + connectors; embeddings only",
        },
        "ClinicalAgent": {
            "llm_model": eligibility_model,
            "llm_provider": eligibility_provider,
            "embedding_model": None,
            "notes": "Eligibility parse + rule-based fit scoring",
        },
        "EvidenceVerificationAgent": {
            "llm_model": ev_model,
            "llm_provider": ev_provider,
            "embedding_model": None,
            "notes": "Citation guard; optional Haiku claim verify",
        },
        "Synthesis": {
            "llm_model": synthesis_model,
            "llm_provider": synthesis_provider,
            "embedding_model": None,
            "notes": "Mode-specific answer generation",
        },
        "IntentPlanner": {
            "llm_model": planner_model,
            "llm_provider": planner_provider,
            "embedding_model": None,
            "notes": "Hybrid regex + optional Haiku",
        },
    }


def model_for_agent(agent_name: str) -> tuple[str | None, str | None]:
    cfg = get_agent_model_config().get(agent_name, {})
    return cfg.get("llm_model"), cfg.get("llm_provider")
