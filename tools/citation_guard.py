"""
citation_guard.py
-----------------
Hallucination guard — ensures every citation in LLM output
maps back to a real retrieved chunk.
"""

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"CHUNK:\s*([a-zA-Z0-9_\-]+)", re.IGNORECASE)
# Bare bracket citations the model emits instead of [CHUNK:id]
BARE_CITATION_PATTERN = re.compile(
    r"\[\s*(?!CHUNK:)([a-zA-Z][a-zA-Z0-9_\-]*)\s*\]",
    re.IGNORECASE,
)

MEDICAL_CLAIM_PATTERNS = [
    r"\bfda approved\b",
    r"\bcure\b",
    r"\bguaranteed\b",
    r"\b100%\s+effective\b",
    r"\bwill definitely\b",
    r"\byou have stage\b",
    r"\byou should stop\b",
    r"\bstop taking\b",
]

HIGH_TRUST_REQUIRED = [
    r"\bfda approved\b",
    r"\bcure\b",
    r"\bguaranteed\b",
]

ESTABLISHED_LANGUAGE_PATTERNS = HIGH_TRUST_REQUIRED + [
    r"\bfirst[- ]line\b",
    r"\bstandard (of care|therapy|treatment)\b",
    r"\bestablished (therapy|treatment|care)\b",
    r"\broutine(ly)? (used|treat)",
]

LOW_TRUST_DOC_TYPES = frozenset({"web", "preprint", "biorxiv", "medrxiv", "arxiv"})

CLAIM_VERIFY_PATTERNS = HIGH_TRUST_REQUIRED + [
    r"\bdos(?:e|ing)\b",
    r"\bmg\s*/\s*day\b",
    r"\bmg/day\b",
]


def extract_cited_ids(text: str) -> list[str]:
    """All chunk IDs cited via [CHUNK:id] or bare [id] tokens."""
    seen: set[str] = set()
    ordered: list[str] = []
    for pattern in (CITATION_PATTERN, BARE_CITATION_PATTERN):
        for cid in pattern.findall(text):
            if cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def normalize_citations(text: str, chunk_map: dict[str, str]) -> str:
    """Rewrite bare [chunk_id] to [CHUNK:chunk_id] when id exists in chunk_map."""
    if not text or not chunk_map:
        return text

    def _replace_bare(match: re.Match[str]) -> str:
        cid = match.group(1)
        if cid in chunk_map:
            return f"[CHUNK:{cid}]"
        return match.group(0)

    return BARE_CITATION_PATTERN.sub(_replace_bare, text)


def sentence_needs_claim_verify(sentence: str) -> bool:
    """Limit LLM claim checks to high-stakes phrasing."""
    return any(re.search(p, sentence, re.I) for p in CLAIM_VERIFY_PATTERNS)


def verify_citations(synthesis: str, retrieved_ids: set[str]) -> list[str]:
    cited = extract_cited_ids(synthesis)
    unverifiable = [cid for cid in cited if cid not in retrieved_ids]

    if unverifiable:
        logger.warning(f"[citation_guard] Unverifiable citations found: {unverifiable}")

    rate = len(unverifiable) / max(len(cited), 1)
    logger.info(
        f"[citation_guard] Hallucination rate: {rate:.1%} ({len(unverifiable)}/{len(cited)})"
    )

    return unverifiable


def find_uncited_medical_claims(text: str) -> list[str]:
    """Sentences with strong medical claims but no citation."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    uncited: list[str] = []
    for sentence in sentences:
        if not sentence.strip():
            continue
        has_claim = any(re.search(p, sentence, re.I) for p in MEDICAL_CLAIM_PATTERNS)
        has_citation = bool(extract_cited_ids(sentence))
        if has_claim and not has_citation:
            uncited.append(sentence.strip())
    return uncited


def find_investigational_presented_as_established(
    text: str,
    chunk_trust: dict[str, int | None],
    chunk_doc_type: dict[str, str],
) -> list[str]:
    """Strong 'established care' wording backed only by low-trust sources."""
    violations: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if not any(re.search(p, sentence, re.I) for p in ESTABLISHED_LANGUAGE_PATTERNS):
            continue
        cited = extract_cited_ids(sentence)
        if not cited:
            continue
        if any(chunk_trust.get(cid) == 1 for cid in cited):
            continue
        # Tier 2 literature is acceptable for general SOC wording; flag only weak sources.
        all_weak = all(
            _is_weak_established_source(cid, chunk_trust, chunk_doc_type) for cid in cited
        )
        if all_weak:
            violations.append(sentence.strip())
    return violations


def _is_weak_established_source(
    chunk_id: str,
    chunk_trust: dict[str, int | None],
    chunk_doc_type: dict[str, str],
) -> bool:
    dtype = (chunk_doc_type.get(chunk_id, "") or "").lower()
    if dtype in LOW_TRUST_DOC_TYPES:
        return True
    tier = chunk_trust.get(chunk_id)
    if tier == 1:
        return False
    if tier == 2:
        return False
    return tier is None or tier > 2


def find_high_trust_violations(
    text: str,
    chunk_map: dict[str, str],
    chunk_trust: dict[str, int | None],
) -> list[str]:
    """Claims requiring trust_tier=1 source."""
    violations: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if not any(re.search(p, sentence, re.I) for p in HIGH_TRUST_REQUIRED):
            continue
        cited = extract_cited_ids(sentence)
        if not cited:
            violations.append(sentence.strip())
            continue
        if not any(chunk_trust.get(cid) == 1 for cid in cited):
            violations.append(sentence.strip())
    return violations


def strip_unverifiable(synthesis: str, unverifiable_ids: list[str]) -> str:
    if not unverifiable_ids:
        return synthesis

    sentences = re.split(r"(?<=[.!?])\s+", synthesis)
    cleaned = []
    stripped_count = 0

    for sentence in sentences:
        cited_in_sentence = extract_cited_ids(sentence)
        if any(cid in unverifiable_ids for cid in cited_in_sentence):
            logger.info(f"[citation_guard] Stripped: {sentence[:80]}...")
            stripped_count += 1
        else:
            cleaned.append(sentence)

    logger.info(f"[citation_guard] Stripped {stripped_count} unverifiable sentence(s).")
    return " ".join(cleaned)


DOSAGE_INSTRUCTION = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|mg/kg)\s*(?:daily|per day|twice daily|po|iv|tid|bid)\b",
    re.I,
)


def find_unsafe_dosage_sentences(
    synthesis: str,
    docs: list[Any] | None = None,
) -> list[str]:
    """
    Flag sentences with explicit dosing instructions lacking tier-1 label backing.
    """
    docs = docs or []
    chunk_meta: dict[str, dict[str, Any]] = {}
    for doc in docs:
        if isinstance(doc, dict):
            cid = doc.get("chunk_id")
            if cid:
                chunk_meta[str(cid)] = doc
        elif hasattr(doc, "metadata"):
            cid = doc.metadata.get("chunk_id")
            if cid:
                chunk_meta[str(cid)] = dict(doc.metadata)

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", synthesis) if s.strip()]
    flagged: list[str] = []
    for sentence in sentences:
        if not DOSAGE_INSTRUCTION.search(sentence):
            continue
        cited = extract_cited_ids(sentence)
        if not cited:
            flagged.append(sentence)
            continue
        label_backed = False
        for cid in cited:
            meta = chunk_meta.get(cid, {})
            tier = meta.get("trust_tier")
            if meta.get("doc_type") == "label" and tier == 1:
                label_backed = True
                break
        if not label_backed:
            flagged.append(sentence)
    return flagged


def strip_sentences(synthesis: str, sentences_to_strip: list[str]) -> str:
    if not sentences_to_strip:
        return synthesis
    result = synthesis
    for sentence in sentences_to_strip:
        result = result.replace(sentence, "")
    return re.sub(r"\s+", " ", result).strip()


def apply_patient_safety(text: str) -> tuple[str, list[str]]:
    """Remove diagnostic phrasing directed at the user."""
    flags: list[str] = []
    patterns = [
        (r"\byou have stage [^\.]+\.", "diagnostic_stage"),
        (r"\byou should stop [^\.]+\.", "medication_advice"),
        (r"\bstop taking your [^\.]+\.", "medication_advice"),
    ]
    cleaned = text
    for pattern, flag in patterns:
        if re.search(pattern, cleaned, re.I):
            flags.append(flag)
            cleaned = re.sub(pattern, "", cleaned, flags=re.I)
    return cleaned.strip(), flags
