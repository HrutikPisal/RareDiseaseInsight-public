"""Generate follow-up questions when disease context is unclear."""

from __future__ import annotations

import logging
import re

from services.seed_loader import load_seed_diseases

logger = logging.getLogger(__name__)

SYMPTOM_HINTS = re.compile(
    r"\b(pain|weakness|fatigue|seizure|ataxia|neuropathy|cardiomyopathy|"
    r"vision|hearing|developmental|delay|muscle|joint|skin|rash|fever|"
    r"vomiting|diarrhea|shortness of breath|breath)\b",
    re.I,
)


def query_has_symptom_hints(query: str) -> bool:
    return bool(SYMPTOM_HINTS.search(query))


def build_clarification_response(query: str, *, partial_symptoms: str = "") -> str:
    """
    Ask targeted follow-up questions to narrow to one of the 25 seed diseases.
    """
    seeds = load_seed_diseases()
    examples = [s["canonical_name"] for s in seeds[:8]]
    example_str = ", ".join(examples)

    lines = [
        "I'd like to help, but I need a clearer picture of which rare disease you're asking about.",
        "",
        "This prototype covers **25 curated seed diseases** (e.g. "
        f"{example_str}, …). To give an accurate, cited answer, please tell me:",
        "",
        "1. **Which disease** are you asking about? (Use the full name if you know it.)",
        "2. **What you want to know** — definition, symptoms, latest research, or clinical trials?",
    ]

    if query_has_symptom_hints(query) or partial_symptoms:
        symptom_text = partial_symptoms or query
        lines.extend(
            [
                "",
                "You mentioned symptoms or clinical features. To narrow the diagnosis context:",
                "",
                "3. **Age of onset** — when did symptoms start (childhood, teens, adulthood)?",
                "4. **Main symptoms** — which are most severe or distinctive?",
                "5. **Family history** — any known genetic or rare disease in the family?",
                "",
                f"From your message I noticed: *{symptom_text[:200]}*",
            ]
        )

    if re.search(r"\brare\b|\bdefinition\b|\bdifference between\b", query, re.I):
        lines.extend(
            [
                "",
                "**About rare diseases in general:** In the US/EU a disease is typically "
                "considered *rare* when it affects fewer than 1 in 2,000 people. "
                "A *disease definition* describes the condition (cause, signs, diagnosis); "
                "once you name a specific disease, I can explain that condition in detail "
                "from our seed corpus and live sources.",
            ]
        )

    lines.extend(
        [
            "",
            "Reply with the disease name and your question — for example:",
            '- *"What is Fabry disease?"*',
            '- *"What are the symptoms of Wilson disease?"*',
            '- *"What is the latest research on enzyme replacement for Fabry disease?"*',
        ]
    )

    logger.info("[clarification] Generated follow-up for ambiguous query")
    return "\n".join(lines)
