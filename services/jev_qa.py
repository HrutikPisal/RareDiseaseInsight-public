"""Batched Jev claim entailment for QA."""

from __future__ import annotations

import re
from typing import Any

from config.settings import get_settings
from tools.citation_guard import extract_cited_ids
from tools.jev_client import decide, noul_yes


def verify_claims_with_jev(
    synthesis: str,
    chunk_map: dict[str, str],
    *,
    max_sentences: int = 12,
) -> list[str] | None:
    """
    Return unsupported sentence strings, or None if Jev skipped/unavailable.
    """
    settings = get_settings()
    if not settings.jev_evidence_verification_entailment:
        return None

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", synthesis) if s.strip()]
    cited_sentences = [s for s in sentences if extract_cited_ids(s)][:max_sentences]
    if not cited_sentences:
        return []

    questions: dict[str, dict[str, Any]] = {}
    states: list[dict[str, str]] = []
    for idx, sentence in enumerate(cited_sentences):
        cited = extract_cited_ids(sentence)
        chunk_text = ""
        for cid in cited:
            chunk_text = chunk_map.get(cid, "")[:1200]
            if chunk_text:
                break
        if not chunk_text:
            continue
        key = f"c{idx}"
        states.append({"claim": sentence[:400], "source": chunk_text})
        questions[key] = {
            "type": "noul",
            "instructions": (
                "Does the source fairly support the clinical claim without overstating "
                "approval, dosing, or urgency?"
            ),
        }

    if not questions:
        return []

    resp = decide({"claims": states}, questions)
    if not resp:
        return None

    answers = resp.get("answers") or {}
    issues: list[str] = []
    for idx, sentence in enumerate(cited_sentences):
        key = f"c{idx}"
        block = answers.get(key)
        if block is None:
            continue
        supported = noul_yes(block, min_prob=0.55)
        if supported is False:
            issues.append(sentence)
    return issues
