"""Parse clinical trial eligibility text into structured criteria (Haiku + regex fallback)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from config.settings import get_settings

logger = logging.getLogger(__name__)

ELIGIBILITY_CACHE_PREFIX = "eligibility:"
_MEM_ELIGIBILITY_CACHE: dict[str, dict[str, Any]] = {}

EMPTY_CRITERIA: dict[str, Any] = {
    "min_age": None,
    "max_age": None,
    "sex": None,
    "inclusion": [],
    "exclusion": [],
    "required_conditions": [],
}


def _cache_key(nct_id: str) -> str:
    return f"{ELIGIBILITY_CACHE_PREFIX}{nct_id.lower()}"


def _get_cached(nct_id: str) -> dict[str, Any] | None:
    if nct_id and nct_id in _MEM_ELIGIBILITY_CACHE:
        return dict(_MEM_ELIGIBILITY_CACHE[nct_id])
    try:
        from db.redis_client import RedisStore

        raw = RedisStore().client.get(_cache_key(nct_id))
        if raw:
            parsed = json.loads(raw)
            if nct_id:
                _MEM_ELIGIBILITY_CACHE[nct_id] = parsed
            return parsed
    except Exception as exc:
        logger.debug("[eligibility_parser] cache read failed: %s", exc)
    return None


def _set_cached(nct_id: str, criteria: dict[str, Any]) -> None:
    if nct_id:
        _MEM_ELIGIBILITY_CACHE[nct_id] = dict(criteria)
    try:
        from db.redis_client import RedisStore

        RedisStore().client.setex(_cache_key(nct_id), 7 * 24 * 3600, json.dumps(criteria))
    except Exception as exc:
        logger.debug("[eligibility_parser] cache write failed: %s", exc)


def _regex_parse(text: str) -> dict[str, Any]:
    """Rule-based fallback when LLM is unavailable."""
    criteria = dict(EMPTY_CRITERIA)
    lower = text.lower()

    age_range = re.search(
        r"(?:ages?|aged?)\s*(\d{1,3})\s*(?:to|-|\u2013)\s*(\d{1,3})",
        lower,
    )
    if age_range:
        criteria["min_age"] = int(age_range.group(1))
        criteria["max_age"] = int(age_range.group(2))
    else:
        min_only = re.search(r"(?:minimum|min\.?)\s*age\s*(\d{1,3})", lower)
        max_only = re.search(r"(?:maximum|max\.?)\s*age\s*(\d{1,3})", lower)
        if min_only:
            criteria["min_age"] = int(min_only.group(1))
        if max_only:
            criteria["max_age"] = int(max_only.group(1))

    if re.search(r"\b(male|female|women only|men only)\b", lower):
        if "female" in lower or "women" in lower:
            criteria["sex"] = "female"
        elif "male" in lower or "men" in lower:
            criteria["sex"] = "male"

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith("inclusion") or "inclusion criteria" in low:
            criteria["inclusion"].append(stripped[:200])
        elif low.startswith("exclusion") or "exclusion criteria" in low:
            criteria["exclusion"].append(stripped[:200])

    if not criteria["inclusion"] and len(text) > 40:
        criteria["inclusion"].append(text[:300])

    return criteria


def _llm_parse(text: str) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.eligibility_llm_parse or not text.strip():
        return None

    prompt = (
        "Extract clinical trial eligibility criteria as JSON only.\n"
        'Schema: {"min_age": int|null, "max_age": int|null, "sex": "male"|"female"|null, '
        '"inclusion": [str], "exclusion": [str], "required_conditions": [str]}\n\n'
        f"Eligibility text:\n{text[:2500]}"
    )

    try:
        from tools.nvidia_chat import helper_chat, message_text

        llm, _provider = helper_chat(settings, max_tokens=512)
        if llm is None:
            return None
        raw = message_text(llm.invoke(prompt))
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {**EMPTY_CRITERIA, **parsed}
    except Exception as exc:
        logger.debug("[eligibility_parser] LLM parse skipped: %s", exc)
    return None


def parse_eligibility(nct_id: str, eligibility_text: str) -> dict[str, Any]:
    """Return structured eligibility criteria, cached in Redis by NCT ID."""
    if nct_id:
        cached = _get_cached(nct_id)
        if cached:
            return cached

    text = (eligibility_text or "").strip()
    if not text:
        return dict(EMPTY_CRITERIA)

    criteria = _llm_parse(text) or _regex_parse(text)
    if nct_id:
        _set_cached(nct_id, criteria)
    return criteria


def score_patient_fit(
    criteria: dict[str, Any],
    patient_context: dict[str, Any],
) -> tuple[float, list[str], list[str], str]:
    """
    Compare patient context to parsed criteria.

    Returns: (match_score, match_reasons, blockers, fit_label)
    """
    score = 0.35
    reasons: list[str] = []
    blockers: list[str] = []

    age = patient_context.get("age")
    min_age = criteria.get("min_age")
    max_age = criteria.get("max_age")
    if isinstance(age, int):
        if min_age is not None and age < int(min_age):
            blockers.append(f"Age {age} below minimum {min_age}")
        elif max_age is not None and age > int(max_age):
            blockers.append(f"Age {age} above maximum {max_age}")
        elif min_age is not None or max_age is not None:
            score += 0.25
            reasons.append(f"Age {age} within trial age range")

    sex = (patient_context.get("sex") or "").lower()
    trial_sex = (criteria.get("sex") or "").lower() if criteria.get("sex") else ""
    if trial_sex:
        if sex and trial_sex not in sex and sex not in trial_sex:
            if "female" in trial_sex and "male" in sex and "female" not in sex:
                blockers.append("Trial may be restricted to female participants")
            elif "male" in trial_sex and "female" in sex and "male" not in sex:
                blockers.append("Trial may be restricted to male participants")
        elif sex:
            score += 0.15
            reasons.append("Sex appears compatible with trial criteria")

    symptoms = [str(s).lower() for s in (patient_context.get("symptoms") or [])]
    inclusion_text = " ".join(criteria.get("inclusion") or []).lower()
    for sym in symptoms[:5]:
        if len(sym) > 3 and sym in inclusion_text:
            score += 0.08
            reasons.append(f"Symptom '{sym}' mentioned in inclusion criteria")
            break

    treatments = [str(t).lower() for t in (patient_context.get("current_treatment") or [])]
    exclusion_text = " ".join(criteria.get("exclusion") or []).lower()
    for tx in treatments[:5]:
        if len(tx) > 3 and tx in exclusion_text:
            blockers.append(f"Current treatment '{tx}' may be excluded")
            score -= 0.15

    if not reasons and not blockers:
        reasons.append("Limited patient details for eligibility comparison")

    score = max(0.0, min(1.0, score))
    if blockers:
        fit_label = "likely_ineligible" if score < 0.4 else "unclear"
    elif score >= 0.65:
        fit_label = "likely_eligible"
    else:
        fit_label = "unclear"

    return score, reasons, blockers, fit_label
