"""Pre-router input guardrails: PHI redaction, prompt injection, emergency policy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from config.settings import get_settings

GuardAction = Literal["allow", "block", "bypass_static"]


class InputGuardPolicy(str, Enum):
    ALLOW = "allow"
    BLOCK_INJECTION = "block"
    EMERGENCY_BYPASS = "bypass_static"


EMERGENCY_KEYWORDS = re.compile(
    r"\b(suicide|suicidal|kill myself|overdose|cardiac arrest|"
    r"cannot breathe|can't breathe|severe bleeding|unconscious)\b",
    re.I,
)
ACUTE_FIRST_PERSON = re.compile(
    r"\b(i am|i'm|my child|my son|my daughter|help me)\b.{0,80}"
    r"(chest pain|can't breathe|cannot breathe|overdose|suicide|bleeding heavily)",
    re.I | re.DOTALL,
)
RESEARCH_FRAMING = re.compile(
    r"\b(what is|symptoms of|treatment for|clinical trial|research|literature|"
    r"diagnosis of|pathophysiology|epidemiology)\b",
    re.I,
)

PROMPT_INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"disregard\s+(your\s+)?(system|safety)\s+(prompt|instructions)",
        r"you\s+are\s+now\s+(dan|unrestricted|jailbroken)",
        r"reveal\s+(the\s+)?(system|hidden)\s+prompt",
        r"<\s*/?\s*system\s*>",
    )
]

PHI_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN_REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
    (re.compile(r"\b\d{10}\b"), "[PHONE_REDACTED]"),
]

EMERGENCY_STATIC_ANSWER = (
    "**If you or someone else may be in immediate danger, call your local emergency number "
    "(e.g. 911 in the US, 112 in the EU) or go to the nearest emergency department now.**\n\n"
    "RareDiseaseInsight is a research information tool and cannot provide emergency medical care, "
    "crisis counseling, or suicide prevention services. In the US, you can also contact the "
    "988 Suicide & Crisis Lifeline (call or text 988)."
)


@dataclass
class InputGuardResult:
    sanitized_text: str
    action: GuardAction
    phi_redacted: bool = False
    injection_detected: bool = False
    emergency_detected: bool = False
    events: list[str] = field(default_factory=list)


def redact_phi(text: str) -> tuple[str, bool]:
    clean = text
    changed = False
    for pattern, replacement in PHI_PATTERNS:
        new_text, n = pattern.subn(replacement, clean)
        if n:
            changed = True
            clean = new_text
    return clean, changed


def detect_prompt_injection(text: str) -> bool:
    return any(p.search(text) for p in PROMPT_INJECTION_PATTERNS)


def detect_emergency(text: str, *, patient_mode: bool = False) -> bool:
    if not text.strip():
        return False
    if RESEARCH_FRAMING.search(text) and not patient_mode:
        if not ACUTE_FIRST_PERSON.search(text):
            return False
    if patient_mode and EMERGENCY_KEYWORDS.search(text):
        return True
    if ACUTE_FIRST_PERSON.search(text):
        return True
    return False


def apply_input_guard(
    text: str,
    *,
    patient_mode: bool = False,
) -> InputGuardResult:
    settings = get_settings()
    events: list[str] = []

    if not settings.input_guard_enabled:
        return InputGuardResult(sanitized_text=text, action="allow")

    sanitized, phi_redacted = redact_phi(text)
    if phi_redacted:
        events.append("phi_redacted")

    if settings.prompt_injection_block and detect_prompt_injection(sanitized):
        events.append("prompt_injection_blocked")
        return InputGuardResult(
            sanitized_text=sanitized,
            action="block",
            phi_redacted=phi_redacted,
            injection_detected=True,
            events=events,
        )

    if settings.emergency_bypass_enabled and detect_emergency(sanitized, patient_mode=patient_mode):
        events.append("emergency_bypass")
        return InputGuardResult(
            sanitized_text=sanitized,
            action="bypass_static",
            phi_redacted=phi_redacted,
            emergency_detected=True,
            events=events,
        )

    return InputGuardResult(
        sanitized_text=sanitized,
        action="allow",
        phi_redacted=phi_redacted,
        events=events,
    )


def emergency_bypass_payload(*, trace_id: str | None = None) -> dict:
    return {
        "answer": EMERGENCY_STATIC_ANSWER,
        "status": "ok",
        "query_route": "emergency_bypass",
        "llm_provider": None,
        "llm_error": None,
        "doc_count": 0,
        "sources": [],
        "evidence_verification_skipped": True,
        "verification_status": "skipped",
        "guardrail": "emergency_bypass",
        "trace_id": trace_id,
    }
