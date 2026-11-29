"""
query_router.py
---------------
Lightweight query classifier — route before agent fan-out.

Routes drive agent allocation (see services/agent_allocator.py):
  needs_literature_retrieval  → ResearchAgent (live PubMed + corpus)
  needs_treatment_soc         → Standard-of-care synthesis + full research
  cached_disease_answer       → Chroma + Scraper (definition from existing data)
  needs_symptom_explanation   → Chroma + Scraper + corpus research
  needs_diagnosis_explanation → Diagnostic workup synthesis + corpus research
  needs_clarification         → follow-up questions (no retrieval)
  needs_trial_match_v2        → trials connectors + research
  needs_graph_retrieval       → graph + corpus
"""

from __future__ import annotations

import re
from typing import Literal

from services.disease_registry import match_registry_disease
from services.query_normalize import normalize_user_query
from services.seed_loader import match_seed_in_query

RouteType = Literal[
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

DEFINITIONAL_PATTERNS = [
    r"\bwhat\s+is\b(?!\s+(?:the\s+)?(?:latest|recent|new)\b)",
    r"\bwhat\s+are\b(?!\s+(?:the\s+)?(?:symptoms|signs|latest|recent)\b)",
    r"\bdefine\b",
    r"\bdefinition of\b",
    r"\btell me about\b(?!\s+.*\b(?:research|trial|treatment)\b)",
    r"\boverview of\b",
    r"\bdescribe\b(?!\s+.*\bsymptoms\b)",
    r"\bcauses of\b",
    r"\bgenetics of\b",
    r"\bexplain\b.*\bdisease\b",
]

DIAGNOSIS_PATTERNS = [
    r"\bhow is .+ diagnosed\b",
    r"\bhow do you diagnose\b",
    r"\bdiagnostic (workup|criteria|tests)\b",
    r"\bdiagnosis of\b",
    r"\btested for\b",
    r"\bbiochemical\b",
    r"\bgenetic test",
    r"\bkayser[- ]?fleischer\b",
    r"\bceruloplasmin\b",
    r"\burine copper\b",
    r"\b24[- ]hour urine\b",
    r"\bslit[- ]lamp\b",
]

SYMPTOM_PATTERNS = [
    r"\bsymptoms?\b",
    r"\bsigns of\b",
    r"\bclinical features\b",
    r"\bmanifestations\b",
    r"\bhow does .+ present\b",
    r"\bpresent with\b",
    r"\bwhat are the signs\b",
]

TREATMENT_SOC_PATTERNS = [
    r"\btreatment options\b",
    r"\bhow is .+ treated\b",
    r"\bstandard of care\b",
    r"\bmanagement of\b",
    r"\btreated with\b",
    r"\btherapies for\b",
    r"\bcurrent treatment\b",
    r"\bmedical treatment\b",
    r"\brole of .+ in .+ treatment\b",
    r"\benzyme replacement\b",
]

LITERATURE_PATTERNS = [
    r"\brecent\b",
    r"\blatest\b",
    r"\bnew\b",
    r"\bdrug\b",
    r"\bresearch\b",
    r"\bpaper\b",
    r"\bstudy\b",
    r"\bstudies\b",
    r"\bclinical\b",
    r"\badvance\b",
    r"\b202[0-9]\b",
    r"\benzyme replacement\b",
    r"\bfindings\b",
]

TRIAL_PATTERNS = [
    r"\btrial\b",
    r"\btrials\b",
    r"\btrails\b(?=.*\b(fit|might|may|eligible|recruiting)\b)",
    r"\bwhat trails\b",
    r"\brecruiting\b",
    r"\beligibility\b",
    r"\bnct[0-9]+\b",
    r"\bclinicaltrials\b",
]

GRAPH_PATTERNS = [
    r"share[s]?\s+(this|the)\s+\w+\s+gene",
    r"share[s]?\s+(this|the)\s+gene",
    r"share[s]?\s+(the\s+)?[A-Z0-9]{2,10}\s+gene",
    r"\bdiseases?\s+share[s]?\s+(the\s+)?[A-Z0-9]{2,10}\s+gene",
    r"other\s+diseases?\s+(with|sharing|share)",
    r"related\s+(diseases?|conditions?)",
    r"gene.*associated",
    r"diseases?\s+sharing\s+(the\s+)?[A-Z0-9]{2,10}\s+gene",
    r"same\s+gene",
]

PATIENT_GUIDANCE_PATTERNS = [
    r"\bmy progress\b",
    r"\bwhat stage\b",
    r"\bdisease stage\b",
    r"\bwhat should i expect\b",
    r"\bam i getting better\b",
    r"\bfor my case\b",
    r"\bas a patient\b",
    r"\bi was diagnosed\b",
    r"\bmy (child|son|daughter) has\b",
    r"\bcurrently on\b.*\b(treatment|ert|therapy)\b",
    r"\bnormal progression\b",
    r"\bshould i stop\b",
]

DRUG_DISCOVERY_PATTERNS = [
    r"\bdrug discovery\b",
    r"\bnovel (drug|therapy)\b",
    r"\bnew drug develop",
    r"\bgene therapy pipeline\b",
    r"\bdrug pipeline\b",
]

PREVENTION_PATTERNS = [
    r"\bprevention options\b",
    r"\bprevent(ion|ive)\b",
    r"\bearly intervention\b",
    r"\bprophylaxis\b",
    r"\bscreening for\b",
]

EDUCATIONAL_PATTERNS = [
    r"\bwhat makes .* rare\b",
    r"\bwhat is a rare disease\b",
    r"\bwhat are rare diseases\b",
    r"\btell me about rare diseases\b",
    r"\bdifference between\b.*\b(disease|definition|condition)\b",
    r"\brare disease.*definition\b",
    r"\bhow common is\b",
    r"\bprevalence of rare\b",
]


def needs_graph_retrieval(query: str) -> bool:
    q = query.strip().lower()
    graph_patterns_lower = [
        r"share[s]?\s+(this|the)\s+\w+\s+gene",
        r"share[s]?\s+(this|the)\s+gene",
        r"share[s]?\s+(the\s+)?[a-z0-9]{2,10}\s+gene",
        r"\bdiseases?\s+share[s]?\s+(the\s+)?[a-z0-9]{2,10}\s+gene",
        r"other\s+diseases?\s+(with|sharing|share)",
        r"related\s+(diseases?|conditions?)",
        r"gene.*associated",
        r"diseases?\s+sharing\s+(the\s+)?[a-z0-9]{2,10}\s+gene",
        r"same\s+gene",
        r"which gene is associated",
        r"linked\s+to\s+(the\s+)?[a-z0-9]{2,15}\s+gene",
        r"diseases?\s+linked\s+to\s+(the\s+)?[a-z0-9]{2,15}\s+gene",
        r"which\s+rare\s+diseases?.*\bgene\b",
        r"genes?\s+linked\s+to",
        r"\b[a-z0-9]{2,15}\s+gene\s+related\b",
        r"\bgene\s+related\s+(rare\s+)?diseases?\b",
        r"\brelated\s+rare\s+diseases?\b",
        r"\bdiseases?\s+related\s+to\s+(the\s+)?[a-z0-9]{2,15}\s+gene\b",
    ]
    return any(re.search(p, q) for p in graph_patterns_lower)


def is_recent_research_query(q: str) -> bool:
    """Latest/new/recent research framing — not standard-of-care overview."""
    if re.search(r"\b(latest|recent|new)\b", q):
        return True
    if re.search(r"\b202[0-9]\b", q) and re.search(
        r"\b(research|study|studies|findings|advance|paper)\b", q
    ):
        return True
    return False


def has_symptom_cues(query: str) -> bool:
    q = query.strip().lower()
    return any(re.search(p, q) for p in SYMPTOM_PATTERNS)


def has_definitional_cues(query: str) -> bool:
    q = query.strip().lower()
    return any(re.search(p, q) for p in DEFINITIONAL_PATTERNS)


def is_treatment_soc_query(q: str) -> bool:
    """Guideline-style treatment / management questions (not latest-research news)."""
    if is_recent_research_query(q):
        return False
    if any(re.search(p, q) for p in TREATMENT_SOC_PATTERNS):
        return True
    if re.search(r"\btreatments?\b", q) and not re.search(
        r"\b(research|paper|study|studies|findings|trial)\b", q
    ):
        return True
    if re.search(r"\btherapy\b", q) and not re.search(
        r"\b(research|pipeline|discovery|trial|study)\b", q
    ):
        return True
    return False


def _query_names_catalog_disease(query: str) -> bool:
    """True only when the user explicitly names a disease (not synonym overlap like FA in fatigue)."""
    q = normalize_user_query(query).lower()
    if not q:
        return False
    from services.seed_loader import load_seed_diseases

    for seed in load_seed_diseases():
        name = (seed.get("canonical_name") or "").strip().lower()
        if len(name) >= 8 and name in q:
            return True
    hit = match_registry_disease(query)
    if not hit:
        return False
    name = (hit.get("canonical_name") or "").strip().lower()
    return len(name) >= 8 and name in q


def needs_clarification(query: str) -> bool:
    """Generic / educational queries with no catalog disease clearly named."""
    q = query.strip().lower()
    if _query_names_catalog_disease(query):
        return False
    if any(re.search(p, q) for p in EDUCATIONAL_PATTERNS):
        return True
    # Vague symptom-only query without a disease name
    if any(re.search(p, q) for p in SYMPTOM_PATTERNS) and len(q.split()) < 14:
        return True
    vague_cause_patterns = [
        r"\bwhat causes\b",
        r"\bwhat can cause\b",
        r"\bwhy do i (?:have|feel|get)\b",
        r"\bwhy am i\b",
    ]
    common_symptoms = r"\b(fatigue|tiredness|weakness|pain|headache|fever|nausea|dizziness)\b"
    if any(re.search(p, q) for p in vague_cause_patterns):
        return True
    if re.search(common_symptoms, q) and len(q.split()) <= 12:
        return True
    return False


def classify_query(query: str, disease_filter: str | None = None) -> RouteType:
    """
    Classify a user query into a routing bucket.

    Priority: clarification (no disease) > graph > trial > literature >
              symptoms > definitional > default literature.
    """
    query = normalize_user_query(query)
    q = query.lower()

    if not disease_filter and needs_clarification(query):
        return "needs_clarification"

    if needs_graph_retrieval(q):
        return "needs_graph_retrieval"

    if any(re.search(p, q) for p in TRIAL_PATTERNS):
        return "needs_trial_match_v2"

    if any(re.search(p, q) for p in PATIENT_GUIDANCE_PATTERNS):
        return "needs_patient_guidance"

    # Latest/recent research beats gene-therapy drug-discovery overlap
    if re.search(r"\b(latest|recent)\b", q) and re.search(
        r"\b(research|findings|studies)\b", q
    ):
        return "needs_literature_retrieval"

    if any(re.search(p, q) for p in DRUG_DISCOVERY_PATTERNS):
        return "needs_drug_discovery"

    if any(re.search(p, q) for p in PREVENTION_PATTERNS):
        return "needs_prevention_options"

    if is_treatment_soc_query(q):
        return "needs_treatment_soc"

    if any(re.search(p, q) for p in LITERATURE_PATTERNS):
        return "needs_literature_retrieval"

    if any(re.search(p, q) for p in DIAGNOSIS_PATTERNS):
        return "needs_diagnosis_explanation"

    if any(re.search(p, q) for p in SYMPTOM_PATTERNS):
        return "needs_symptom_explanation"

    if any(re.search(p, q) for p in DEFINITIONAL_PATTERNS):
        return "cached_disease_answer"

    if disease_filter and len(q.split()) <= 12:
        return "cached_disease_answer"

    if match_seed_in_query(query) or match_registry_disease(query):
        return "cached_disease_answer"

    return "needs_literature_retrieval"
