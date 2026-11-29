"""Hybrid LLM intent planner — used when regex routing is uncertain or patient context is present."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from config.settings import get_settings
from observability.instrumentation import invoke_with_trace
from services.query_router import (
    RouteType,
    classify_query,
    has_definitional_cues,
    has_symptom_cues,
)

logger = logging.getLogger(__name__)

ResearchIntent = Literal[
    "drug_discovery",
    "prevention",
    "new_developments",
    "standard_of_care",
    "treatment symptoms diagnosis",
]

VALID_ROUTES: set[str] = {
    "cached_disease_answer",
    "needs_symptom_explanation",
    "needs_literature_retrieval",
    "needs_treatment_soc",
    "needs_diagnosis_explanation",
    "needs_trial_match_v2",
    "needs_graph_retrieval",
    "needs_clarification",
    "needs_patient_guidance",
    "needs_drug_discovery",
    "needs_prevention_options",
}

PATIENT_CUE_PATTERNS = [
    r"\bmy (child|son|daughter|patient|self|husband|wife)\b",
    r"\bi was diagnosed\b",
    r"\bi am diagnosed\b",
    r"\bi have been diagnosed\b",
    r"\bcurrently on\b",
    r"\btaking (ert|enzyme|medication|treatment)\b",
    r"\bmy progress\b",
    r"\bdisease stage\b",
    r"\bwhat stage\b",
    r"\bam i getting better\b",
    r"\bshould i stop\b",
    r"\bwhat should i expect\b",
    r"\bprognosis for me\b",
    r"\bfor my case\b",
    r"\bas a patient\b",
    r"\byears ago i\b",
    r"\bnerve pain\b.*\bnormal\b",
]

DRUG_DISCOVERY_PATTERNS = [
    r"\bdrug discovery\b",
    r"\bnovel (drug|therapy|treatment)\b",
    r"\bpipeline\b",
    r"\bgene therapy\b",
    r"\bnew drug develop",
]

PREVENTION_PATTERNS = [
    r"\bprevention\b",
    r"\bprevent(ion|ive)?\b",
    r"\bearly intervention\b",
    r"\bprophylaxis\b",
    r"\bscreening\b",
]


@dataclass
class IntentPlanResult:
    route: RouteType
    synthesis_mode: str | None = None
    research_intents: list[str] = field(default_factory=list)
    patient_context_detected: bool = False
    confidence: float = 0.8
    planner_used: bool = False
    route_confidence: float = 0.8


def has_patient_cues(query: str) -> bool:
    q = query.strip().lower()
    return any(re.search(p, q) for p in PATIENT_CUE_PATTERNS)


def regex_route_confidence(query: str, route: RouteType) -> float:
    """Heuristic confidence for regex-only classification."""
    q = query.strip().lower()
    if route == "needs_clarification":
        return 0.9
    if route == "needs_graph_retrieval":
        return 0.85
    if route == "needs_trial_match_v2":
        return 0.85
    if route == "needs_patient_guidance" or has_patient_cues(q):
        return 0.75
    if route == "needs_drug_discovery":
        return 0.8
    if route == "needs_prevention_options":
        return 0.8
    if route == "needs_symptom_explanation":
        return 0.85
    if route == "needs_diagnosis_explanation":
        return 0.88
    if route == "needs_treatment_soc":
        return 0.88
    if route == "needs_literature_retrieval":
        if any(re.search(p, q) for p in (r"\blatest\b", r"\brecent\b", r"\btreatment\b", r"\bresearch\b")):
            return 0.85
        return 0.55
    if route == "cached_disease_answer":
        if any(re.search(p, q) for p in (r"\bwhat is\b", r"\bdefine\b", r"\btell me about\b")):
            return 0.9
        return 0.6
    return 0.5


def should_use_planner(
    query: str,
    route: RouteType,
    route_confidence: float,
    *,
    has_document: bool = False,
) -> bool:
    settings = get_settings()
    if not settings.intent_planner_enabled:
        return False
    if has_document or has_patient_cues(query):
        return True
    if route_confidence < settings.intent_planner_confidence_threshold:
        return True
    return False


def _try_haiku_planner(query: str, regex_route: str) -> dict[str, Any] | None:
    settings = get_settings()
    from tools.nvidia_chat import helper_chat

    llm, provider = helper_chat(settings, max_tokens=256)
    if llm is None:
        return None

    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate

        prompt = PromptTemplate.from_template("""
Classify this rare-disease user query. Reply with JSON only (no markdown):
{{"route": "<route>", "research_intents": ["..."], "patient_context_detected": true/false, "confidence": 0.0-1.0}}

Valid routes: cached_disease_answer, needs_symptom_explanation, needs_literature_retrieval,
needs_treatment_soc, needs_diagnosis_explanation, needs_trial_match_v2, needs_graph_retrieval,
needs_clarification, needs_patient_guidance, needs_drug_discovery, needs_prevention_options

research_intents (0-3): drug_discovery, prevention, new_developments, standard_of_care

Regex suggestion: {regex_route}

Query: {query}

JSON:
""")
        raw = invoke_with_trace(prompt | llm | StrOutputParser(), {
            "query": query,
            "regex_route": regex_route,
        }).strip()
        return _parse_planner_json(raw)
    except Exception as exc:
        logger.warning("[intent_planner] %s planner failed: %s", provider, exc)
        if provider != "openai":
            return _try_openai_planner(query, regex_route)
        return None


def _try_openai_planner(query: str, regex_route: str) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your"):
        return None
    try:
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_openai import ChatOpenAI

        prompt = PromptTemplate.from_template("""
Classify this rare-disease query. JSON only:
{{"route": "<route>", "research_intents": [], "patient_context_detected": false, "confidence": 0.8}}
Routes: cached_disease_answer, needs_symptom_explanation, needs_literature_retrieval,
needs_treatment_soc, needs_diagnosis_explanation, needs_trial_match_v2, needs_graph_retrieval,
needs_clarification, needs_patient_guidance, needs_drug_discovery, needs_prevention_options
Regex hint: {regex_route}
Query: {query}
""")
        llm = ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=0,
            api_key=settings.openai_api_key,
        )
        raw = invoke_with_trace(prompt | llm | StrOutputParser(), {
            "query": query,
            "regex_route": regex_route,
        }).strip()
        return _parse_planner_json(raw)
    except Exception as exc:
        logger.warning("[intent_planner] OpenAI planner failed: %s", exc)
        return None


def _parse_planner_json(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict) and data.get("route") in VALID_ROUTES:
            return data
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                if data.get("route") in VALID_ROUTES:
                    return data
            except json.JSONDecodeError:
                pass
    return None


def resolve_intent(
    query: str,
    disease_filter: str | None = None,
    *,
    has_document: bool = False,
    patient_mode: bool = False,
) -> IntentPlanResult:
    """Regex route first; optionally refine with LLM planner."""
    initial_regex = classify_query(query, disease_filter)
    regex_route = initial_regex
    confidence = regex_route_confidence(query, regex_route)
    patient_detected = has_patient_cues(query) or has_document or patient_mode
    research_intents: list[str] = []

    if any(re.search(p, query.lower()) for p in DRUG_DISCOVERY_PATTERNS):
        if regex_route not in ("needs_patient_guidance", "needs_prevention_options"):
            if not re.search(r"\b(latest|recent|new)\b", query.lower()):
                regex_route = "needs_drug_discovery"  # type: ignore[assignment]
                confidence = max(confidence, 0.75)
        research_intents = ["drug_discovery", "new_developments"]

    if any(re.search(p, query.lower()) for p in PREVENTION_PATTERNS):
        if regex_route not in ("needs_drug_discovery",):
            if patient_detected:
                regex_route = "needs_patient_guidance"  # type: ignore[assignment]
            else:
                regex_route = "needs_prevention_options"  # type: ignore[assignment]
            confidence = max(confidence, 0.75)
        research_intents = ["prevention", "standard_of_care"]

    if patient_detected and regex_route not in (
        "needs_clarification",
        "needs_graph_retrieval",
        "needs_drug_discovery",
        "needs_prevention_options",
        "needs_trial_match_v2",
    ):
        regex_route = "needs_patient_guidance"  # type: ignore[assignment]
        research_intents = list(dict.fromkeys(
            research_intents + ["standard_of_care", "prevention", "new_developments"]
        ))

    graph_route_locked = initial_regex == "needs_graph_retrieval"

    planner_used = False
    if should_use_planner(query, regex_route, confidence, has_document=has_document):
        from services.jev_planner import try_jev_planner

        planned = try_jev_planner(query, regex_route) or _try_haiku_planner(
            query, regex_route
        )
        if planned and not graph_route_locked:
            planner_used = True
            regex_route = planned["route"]  # type: ignore[assignment]
            confidence = float(planned.get("confidence", 0.75))
            patient_detected = bool(planned.get("patient_context_detected", patient_detected))
            research_intents = planned.get("research_intents") or research_intents

    if graph_route_locked:
        regex_route = "needs_graph_retrieval"  # type: ignore[assignment]
        confidence = max(confidence, 0.85)

    if (
        not has_symptom_cues(query)
        and regex_route == "needs_symptom_explanation"
        and (has_definitional_cues(query) or initial_regex == "cached_disease_answer")
    ):
        regex_route = initial_regex  # type: ignore[assignment]

    if patient_mode and regex_route not in (
        "needs_clarification",
        "needs_graph_retrieval",
        "needs_drug_discovery",
        "needs_prevention_options",
        "needs_trial_match_v2",
    ):
        regex_route = "needs_patient_guidance"  # type: ignore[assignment]
        research_intents = list(dict.fromkeys(
            research_intents + ["standard_of_care", "prevention", "new_developments"]
        ))

    if regex_route == "needs_treatment_soc" and not research_intents:
        research_intents = ["standard_of_care", "treatment symptoms diagnosis"]
    elif regex_route == "needs_diagnosis_explanation" and not research_intents:
        research_intents = ["standard_of_care", "treatment symptoms diagnosis"]
    elif regex_route == "needs_symptom_explanation" and not research_intents:
        research_intents = ["treatment symptoms diagnosis", "standard_of_care"]
    elif regex_route == "needs_literature_retrieval" and not research_intents:
        research_intents = ["new_developments", "standard_of_care"]
    elif regex_route == "needs_drug_discovery" and not research_intents:
        research_intents = ["drug_discovery", "new_developments"]
    elif regex_route == "needs_prevention_options" and not research_intents:
        research_intents = ["prevention", "standard_of_care"]
    elif regex_route == "needs_patient_guidance" and not research_intents:
        research_intents = ["standard_of_care", "prevention", "new_developments"]
    elif regex_route == "needs_trial_match_v2" and not research_intents:
        research_intents = ["standard_of_care", "new_developments"]

    return IntentPlanResult(
        route=regex_route,
        research_intents=research_intents,
        patient_context_detected=patient_detected,
        confidence=confidence,
        planner_used=planner_used,
        route_confidence=regex_route_confidence(query, regex_route),
    )
