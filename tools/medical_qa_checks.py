"""
Six-check medical QA helpers for post-synthesis answers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from tools.citation_guard import extract_cited_ids

CLINICAL_ROUTES = frozenset(
    {
        "needs_treatment_soc",
        "needs_symptom_explanation",
        "needs_diagnosis_explanation",
        "needs_patient_guidance",
    }
)

CHECK_IDS = (
    "claim_entailment",
    "guideline_consistency",
    "contradiction",
    "treatment_status",
    "urgency_safety",
    "redundancy_readability",
)

QA_RISK_FLAGS = frozenset(
    {
        "missing_citations",
        "high_hallucination_rate",
        "uncited_medical_claims",
        "high_trust_violation",
        "claim_source_mismatch",
        "low_retrieval_confidence",
        "investigational_presented_as_established",
        "guideline_conflict",
        "internal_contradiction",
        "treatment_status_misclassified",
        "missing_urgency_language",
    }
)

GUIDELINE_DOC_TYPES = frozenset({"registry_entry", "label"})
TIER1_GUIDELINE = 1

DRUG_ALIASES: dict[str, list[str]] = {
    "penicillamine": ["penicillamine", "d-penicillamine", "d penicillamine"],
    "trientine": ["trientine", "trientine dihydrochloride"],
    "ttm": ["tetrathiomolybdate", "bis-choline tetrathiomolybdate"],
    "zinc": ["zinc", "zinc acetate", "zinc sulfate"],
    "transplant": ["transplant", "transplantation", "liver transplant"],
}

ESTABLISHED_MARKERS = re.compile(
    r"\b(first[- ]line|standard of care|established|routine|preferred initial)\b",
    re.I,
)
INVESTIGATIONAL_MARKERS = re.compile(
    r"\b(investigational|experimental|pipeline|under study|not (yet )?approved)\b",
    re.I,
)

URGENCY_MARKERS = re.compile(
    r"\b(urgent|emergency|immediately|without delay|specialist assessment|life[- ]threatening)\b",
    re.I,
)
ALF_TRANSPLANT_TRIGGERS = re.compile(
    r"\b(acute liver failure|fulminant|liver transplantation|liver transplant)\b",
    re.I,
)

SOC_URGENCY_INJECT = (
    "\n\n**Urgent presentation:** Acute liver failure or fulminant hepatic failure in Wilson disease "
    "requires urgent specialist and transplant-center assessment; this is not routine outpatient management."
)

_RULES_DIR = Path(__file__).resolve().parents[1] / "data" / "qa_qualification_rules"


class QaCheckResult(TypedDict):
    id: str
    passed: bool
    detail: str | None


def compute_verification_status(
    check_results: list[QaCheckResult],
    verification_flags: list[str],
    *,
    verification_skipped: bool,
) -> str:
    if verification_skipped:
        return "skipped"
    if any(not r["passed"] for r in check_results):
        return "fail"
    if any(f in QA_RISK_FLAGS for f in verification_flags):
        return "fail"
    return "pass"


def make_claim_entailment_result(passed: bool, detail: str | None = None) -> QaCheckResult:
    return {
        "id": "claim_entailment",
        "passed": passed,
        "detail": detail or (None if passed else "one_or_more_cited_claims_not_entailed"),
    }


def dedupe_answer_text(text: str) -> tuple[str, bool]:
    """Merge duplicate ## sections and near-duplicate sentences."""
    if not text.strip():
        return text, False

    changed = False
    sections = _split_markdown_sections(text)
    if len(sections) > 1:
        merged: list[tuple[str, str]] = []
        by_title: dict[str, int] = {}
        for title, body in sections:
            key = _normalize_title(title)
            if key in by_title:
                idx = by_title[key]
                prev_title, prev_body = merged[idx]
                merged[idx] = (prev_title, _merge_bodies(prev_body, body))
                changed = True
            else:
                by_title[key] = len(merged)
                merged.append((title, body))
        if changed:
            text = _join_sections(merged)

    deduped, sent_changed = _dedupe_sentences(text)
    return deduped, changed or sent_changed


def check_redundancy_readability(text: str) -> tuple[str, QaCheckResult]:
    cleaned, changed = dedupe_answer_text(text)
    return cleaned, {
        "id": "redundancy_readability",
        "passed": True,
        "detail": "deduped_sections" if changed else None,
    }


def check_contradictions(text: str) -> tuple[str, QaCheckResult, list[str]]:
    """Rule-based cross-section treatment contradictions."""
    flags: list[str] = []
    sections = _split_markdown_sections(text)
    if len(sections) < 2:
        return text, {"id": "contradiction", "passed": True, "detail": None}, flags

    drug_section_tone: dict[str, list[tuple[str, str]]] = {}
    for title, body in sections:
        tone = _section_tone(title, body)
        for drug in _drugs_in_text(f"{title} {body}"):
            drug_section_tone.setdefault(drug, []).append((title, tone))

    sentences_to_strip: list[str] = []
    for drug, entries in drug_section_tone.items():
        tones = {t for _, t in entries}
        if "established" in tones and "investigational" in tones:
            flags.append("internal_contradiction")
            for title, tone in entries:
                if tone == "established":
                    for sent in re.split(r"(?<=[.!?])\s+", _section_body_for_title(sections, title)):
                        if drug in sent.lower() and INVESTIGATIONAL_MARKERS.search(sent):
                            continue
                        if drug in sent.lower() and ESTABLISHED_MARKERS.search(sent):
                            sentences_to_strip.append(sent.strip())

    result_text = text
    for sent in sentences_to_strip:
        if sent:
            result_text = result_text.replace(sent, "")
    result_text = _tidy_answer_spacing(result_text)

    passed = "internal_contradiction" not in flags
    return (
        result_text,
        {
            "id": "contradiction",
            "passed": passed,
            "detail": "cross_section_drug_conflict" if not passed else None,
        },
        flags,
    )


def check_guideline_consistency(
    text: str,
    docs: list[Any],
    chunk_map: dict[str, str],
) -> tuple[str, QaCheckResult, list[str], list[str]]:
    """Prefer tier-1 registry/label wording over paper-only treatment claims."""
    flags: list[str] = []
    strips: list[str] = []
    tier1_text = _tier1_corpus(docs, chunk_map)
    if not tier1_text:
        return text, {
            "id": "guideline_consistency",
            "passed": True,
            "detail": "no_guideline_chunk_in_context",
        }, flags, strips

    chunk_trust = _chunk_trust_map(docs)
    chunk_doc_type = _chunk_doc_type_map(docs)

    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not sentence.strip() or not extract_cited_ids(sentence):
            continue
        if not ESTABLISHED_MARKERS.search(sentence) and "treatment" not in sentence.lower():
            continue
        cited = extract_cited_ids(sentence)
        if any(chunk_trust.get(cid) == TIER1_GUIDELINE for cid in cited):
            continue
        if not all(_is_paper_only(cid, chunk_trust, chunk_doc_type) for cid in cited):
            continue
        drugs = _drugs_in_text(sentence)
        for drug in drugs:
            if _tier1_conflicts_with_sentence(drug, sentence, tier1_text):
                flags.append("guideline_conflict")
                strips.append(sentence.strip())
                break

    result = text
    for sent in strips:
        result = result.replace(sent, "")
    result = _tidy_answer_spacing(result)
    passed = "guideline_conflict" not in flags
    return (
        result,
        {
            "id": "guideline_consistency",
            "passed": passed,
            "detail": "paper_vs_registry_conflict" if not passed else None,
        },
        flags,
        strips,
    )


def check_treatment_status(
    text: str,
    disease_name: str,
    docs: list[Any],
) -> tuple[str, QaCheckResult, list[str], list[str]]:
    flags: list[str] = []
    strips: list[str] = []
    rules = _load_disease_rules(disease_name)
    forbidden = rules.get("forbidden_unless_cited") or []
    chunk_map_text = " ".join(_chunk_texts(docs))

    for pattern in forbidden:
        if re.search(pattern, text, re.I):
            if not _pattern_supported_by_cited_chunks(text, pattern, docs):
                flags.append("treatment_status_misclassified")
                for sent in re.split(r"(?<=[.!?])\s+", text):
                    if re.search(pattern, sent, re.I):
                        strips.append(sent.strip())

    established_block = _extract_section(text, "established")
    if established_block:
        trial_only_drugs = _trial_only_therapies(docs)
        for drug in trial_only_drugs:
            if drug in established_block.lower() and "investigational" not in established_block.lower():
                flags.append("treatment_status_misclassified")
                for sent in re.split(r"(?<=[.!?])\s+", established_block):
                    if drug in sent.lower():
                        strips.append(sent.strip())

    zinc_bad = re.search(
        r"zinc.{0,80}(acute|severe|fulminant).{0,40}(first[- ]line|preferred initial|initial therapy)",
        text,
        re.I,
    ) or re.search(
        r"(acute|severe|fulminant).{0,80}zinc.{0,40}(first[- ]line|preferred initial|initial therapy)",
        text,
        re.I,
    )
    if zinc_bad and not re.search(r"zinc.{0,120}explicitly supports", chunk_map_text, re.I):
        flags.append("treatment_status_misclassified")
        for sent in re.split(r"(?<=[.!?])\s+", text):
            if re.search(r"zinc", sent, re.I) and re.search(
                r"(acute|severe|fulminant|first[- ]line|preferred initial)", sent, re.I
            ):
                strips.append(sent.strip())

    result = text
    for sent in strips:
        result = result.replace(sent, "")
    result = _tidy_answer_spacing(result)
    passed = "treatment_status_misclassified" not in flags
    return (
        result,
        {
            "id": "treatment_status",
            "passed": passed,
            "detail": "misleading_therapy_status" if not passed else None,
        },
        flags,
        strips,
    )


def check_urgency_safety(
    text: str,
    route: str,
    disease_name: str,
) -> tuple[str, QaCheckResult, list[str]]:
    flags: list[str] = []
    if route != "needs_treatment_soc":
        return text, {"id": "urgency_safety", "passed": True, "detail": "not_soc_route"}, flags

    discusses = bool(ALF_TRANSPLANT_TRIGGERS.search(text))
    if not discusses:
        return text, {"id": "urgency_safety", "passed": True, "detail": None}, flags

    if URGENCY_MARKERS.search(text):
        return text, {"id": "urgency_safety", "passed": True, "detail": None}, flags

    # Wilson and generic hepatic emergency contexts: inject educational urgency line.
    if "wilson" in disease_name.lower() or ALF_TRANSPLANT_TRIGGERS.search(text):
        if SOC_URGENCY_INJECT.strip() not in text:
            text = text.rstrip() + SOC_URGENCY_INJECT
        return text, {"id": "urgency_safety", "passed": True, "detail": "urgency_language_injected"}, flags

    flags.append("missing_urgency_language")
    return (
        text,
        {"id": "urgency_safety", "passed": False, "detail": "alf_transplant_without_urgency"},
        flags,
    )


def _tidy_answer_spacing(text: str) -> str:
    """Collapse stray spaces/tabs but keep paragraph and section line breaks."""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _load_disease_rules(disease_name: str) -> dict[str, Any]:
    slug = re.sub(r"[^a-z0-9]+", "_", disease_name.lower()).strip("_")
    path = _RULES_DIR / f"{slug}.json"
    if not path.exists() and "wilson" in disease_name.lower():
        path = _RULES_DIR / "wilson_treatment.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _pattern_supported_by_cited_chunks(text: str, pattern: str, docs: list[Any]) -> bool:
    chunk_by_id: dict[str, str] = {}
    for doc in docs:
        if isinstance(doc, dict):
            cid = doc.get("chunk_id", "")
            chunk_by_id[cid] = doc.get("text", "")
        else:
            cid = doc.metadata.get("chunk_id", "")
            chunk_by_id[cid] = doc.page_content

    for sent in re.split(r"(?<=[.!?])\s+", text):
        if not re.search(pattern, sent, re.I):
            continue
        cited = extract_cited_ids(sent)
        if not cited:
            return False
        for cid in cited:
            if re.search(pattern, chunk_by_id.get(cid, ""), re.I):
                return True
        return False
    return False


def _chunk_texts(docs: list[Any]) -> list[str]:
    out: list[str] = []
    for doc in docs:
        if isinstance(doc, dict):
            out.append(doc.get("text", ""))
        else:
            out.append(doc.page_content)
    return out


def _trial_only_therapies(docs: list[Any]) -> list[str]:
    trial_chunks: list[str] = []
    other: list[str] = []
    for doc in docs:
        if isinstance(doc, dict):
            dtype = str(doc.get("doc_type", "")).lower()
            text = doc.get("text", "")
        else:
            dtype = str(doc.metadata.get("doc_type", "")).lower()
            text = doc.page_content
        if dtype == "trial":
            trial_chunks.append(text.lower())
        else:
            other.append(text.lower())
    if not trial_chunks:
        return []
    found: list[str] = []
    for drug, aliases in DRUG_ALIASES.items():
        in_trial = any(any(a in c for a in aliases) for c in trial_chunks)
        in_other = any(any(a in c for a in aliases) for c in other)
        if in_trial and not in_other:
            found.append(drug)
    return found


def _extract_section(text: str, keyword: str) -> str:
    for title, body in _split_markdown_sections(text):
        if keyword in title.lower():
            return body
    return ""


def _tier1_corpus(docs: list[Any], chunk_map: dict[str, str]) -> str:
    parts: list[str] = []
    for doc in docs:
        if isinstance(doc, dict):
            tier = doc.get("trust_tier")
            dtype = str(doc.get("doc_type", "")).lower()
            text = doc.get("text", "")
        else:
            tier = doc.metadata.get("trust_tier")
            dtype = str(doc.metadata.get("doc_type", "")).lower()
            text = doc.page_content
        if tier == TIER1_GUIDELINE or dtype in GUIDELINE_DOC_TYPES:
            parts.append(text)
    if not parts and chunk_map:
        return ""
    return "\n".join(parts)


def _tier1_conflicts_with_sentence(drug: str, sentence: str, tier1_text: str) -> bool:
    aliases = DRUG_ALIASES.get(drug, [drug])
    if not any(a in tier1_text.lower() for a in aliases):
        return False
    sent_low = sentence.lower()
    if "zinc" in drug and re.search(r"zinc.{0,60}(maintenance|asymptomatic)", tier1_text, re.I):
        if re.search(r"zinc.{0,40}(first[- ]line|preferred initial|acute|severe)", sent_low):
            return True
    if ESTABLISHED_MARKERS.search(sentence):
        if re.search(rf"{drug}.{{0,80}}(investigational|experimental)", tier1_text, re.I):
            return True
    return False


def _is_paper_only(cid: str, trust: dict[str, int | None], doc_type: dict[str, str]) -> bool:
    if trust.get(cid) == TIER1_GUIDELINE:
        return False
    dtype = (doc_type.get(cid) or "").lower()
    if dtype in GUIDELINE_DOC_TYPES:
        return False
    return dtype in ("paper", "preprint", "") or trust.get(cid) == 2


def _chunk_trust_map(docs: list[Any]) -> dict[str, int | None]:
    trust: dict[str, int | None] = {}
    for doc in docs:
        if isinstance(doc, dict):
            cid = doc.get("chunk_id", "")
            tier = doc.get("trust_tier")
        else:
            cid = doc.metadata.get("chunk_id", "")
            tier = doc.metadata.get("trust_tier")
        if cid:
            trust[cid] = tier
    return trust


def _chunk_doc_type_map(docs: list[Any]) -> dict[str, str]:
    types: dict[str, str] = {}
    for doc in docs:
        if isinstance(doc, dict):
            cid = doc.get("chunk_id", "")
            dtype = doc.get("doc_type", "")
        else:
            cid = doc.metadata.get("chunk_id", "")
            dtype = doc.metadata.get("doc_type", "")
        if cid:
            types[cid] = str(dtype or "")
    return types


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    if "## " not in text:
        return [("", text)]
    parts = re.split(r"\s##\s+", text)
    sections: list[tuple[str, str]] = []
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        if i == 0 and not part.startswith("##"):
            sections.append(("", part))
            continue
        if part.startswith("##"):
            part = part[2:].lstrip()
        if " - " in part[:120]:
            title, body = part.split(" - ", 1)
        elif "\n" in part:
            title, body = part.split("\n", 1)
        else:
            title, body = part, ""
        sections.append((title.strip(), body.strip()))
    return sections or [("", text)]


def _join_sections(sections: list[tuple[str, str]]) -> str:
    blocks: list[str] = []
    for title, body in sections:
        if not title:
            blocks.append(body)
        else:
            line = f"## {title}"
            if body:
                line += f" - {body}" if " - " not in body[:3] else f"\n{body}"
            blocks.append(line)
    return "\n\n".join(blocks)


def _normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.lower()).strip()


def _merge_bodies(a: str, b: str) -> str:
    lines_a = [ln.strip() for ln in a.splitlines() if ln.strip()]
    lines_b = [ln.strip() for ln in b.splitlines() if ln.strip()]
    seen = set()
    merged: list[str] = []
    for ln in lines_a + lines_b:
        key = _normalize_title(ln)
        if key in seen:
            continue
        seen.add(key)
        merged.append(ln)
    return "\n".join(merged)


def _dedupe_sentences(text: str, overlap: float = 0.85) -> tuple[str, bool]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    changed = False
    for sent in sentences:
        if not sent.strip():
            continue
        norm = _token_set(sent)
        if any(_jaccard(norm, _token_set(prev)) >= overlap for prev in kept):
            changed = True
            continue
        kept.append(sent)
    return " ".join(kept), changed


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _drugs_in_text(text: str) -> list[str]:
    low = text.lower()
    found: list[str] = []
    for drug, aliases in DRUG_ALIASES.items():
        if any(a in low for a in aliases):
            found.append(drug)
    return found


def _section_tone(title: str, body: str) -> str:
    combined = f"{title} {body}".lower()
    if "emerging" in combined or "investigational" in combined:
        return "investigational"
    if "established" in combined or ESTABLISHED_MARKERS.search(combined):
        return "established"
    return "neutral"


def _section_body_for_title(sections: list[tuple[str, str]], title: str) -> str:
    for t, b in sections:
        if t == title:
            return b
    return ""


MIN_MEANINGFUL_CLAIM_CHARS = 20
MIN_MEANINGFUL_CLAIM_WORDS = 4
_CHUNK_CITE_RE = re.compile(r"\[CHUNK:[^\]]+\]", re.I)
_HEADING_RE = re.compile(r"^#+\s*")
_PUNCT_ONLY_CLAIM = re.compile(r"^[\.\-–—…\u2026\s]+$")


def normalize_claim_snippet(raw: str) -> str:
    t = _CHUNK_CITE_RE.sub(" ", raw).replace("**", "")
    t = _HEADING_RE.sub("", t)
    dash = re.match(r"^(.{0,120}?)\s+-\s+(.+)$", t)
    if dash and dash.group(2).strip():
        t = dash.group(2)
    t = re.sub(r"^[\s\-–—*•]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if re.match(r"^#+\s", raw.strip()) and re.search(r"[\-–—]\s*$", t):
        return ""
    return t


def is_meaningful_claim_snippet(text: str) -> bool:
    t = normalize_claim_snippet(text)
    if not t or _PUNCT_ONLY_CLAIM.match(t):
        return False
    if not re.search(r"[a-zA-Z]", t):
        return False
    words = t.split()
    if len(t) >= MIN_MEANINGFUL_CLAIM_CHARS:
        return True
    return len(words) >= MIN_MEANINGFUL_CLAIM_WORDS


def extend_meaningful_claims(target: list[str], items: list[str]) -> None:
    for item in items:
        if is_meaningful_claim_snippet(item):
            target.append(item)
