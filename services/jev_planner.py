"""Jev-backed intent planner (low-confidence routes only)."""

from __future__ import annotations

import logging
from typing import Any

from config.settings import get_settings
from services.query_router import RouteType
from tools.jev_client import decide, choice_value, noul_yes

logger = logging.getLogger(__name__)

ROUTE_CRITERIA = [
    "cached_disease_answer",
    "needs_symptom_explanation",
    "needs_diagnosis_explanation",
    "needs_literature_retrieval",
    "needs_treatment_soc",
    "needs_trial_match_v2",
    "needs_graph_retrieval",
    "needs_clarification",
    "needs_patient_guidance",
    "needs_drug_discovery",
    "needs_prevention_options",
]


def try_jev_planner(query: str, regex_route: str) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.jev_enabled or not settings.jev_planner:
        return None

    resp = decide(
        {"query": query[:800], "regex_route": regex_route},
        {
            "route": {
                "type": "choice",
                "criteria": {k: k for k in ROUTE_CRITERIA},
                "instructions": "Best query route for this rare-disease question.",
            },
            "urgent": {
                "type": "noul",
                "instructions": "Does the query describe a likely medical emergency needing immediate care?",
            },
        },
    )
    if not resp:
        return None

    answers = resp.get("answers") or {}
    route = choice_value(answers.get("route"))
    if route not in ROUTE_CRITERIA:
        logger.warning("[jev_planner] invalid route %s", route)
        return None

    urgent = noul_yes(answers.get("urgent"), min_prob=settings.jev_emergency_abstain_threshold)
    if urgent:
        route = "needs_clarification"

    return {
        "route": route,
        "research_intents": [],
        "patient_context_detected": "patient" in query.lower(),
        "confidence": 0.82,
        "route_confidence": 0.82,
        "intent_planner_used": True,
        "jev_planner_used": True,
    }
