"""Rule-based clinical category classification for corpus metadata."""

from __future__ import annotations

import re
from typing import Literal

ClinicalCategory = Literal[
    "treatment",
    "symptom",
    "genetic_cause",
    "diagnosis",
    "epidemiology",
    "trial_eligibility",
    "prognosis",
    "pathophysiology",
]

ALL_CATEGORIES: tuple[str, ...] = (
    "treatment",
    "symptom",
    "genetic_cause",
    "diagnosis",
    "epidemiology",
    "trial_eligibility",
    "prognosis",
    "pathophysiology",
)

# (category, compiled pattern)
_TEXT_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "treatment",
        re.compile(
            r"\b(treat(ment|ed|ing|s)?|therapy|therapeutic|drug|medication|"
            r"intervention|chemotherapy|radiotherapy|transplant|enzyme replacement|"
            r"clinical trial|randomi[sz]ed|placebo|efficacy|dose|administration)\b",
            re.I,
        ),
    ),
    (
        "symptom",
        re.compile(
            r"\b(symptom|signs?|manifestation|presentation|clinical feature|"
            r"muscle weakness|seizure|pain|fatigue|dysphagia|ataxia)\b",
            re.I,
        ),
    ),
    (
        "genetic_cause",
        re.compile(
            r"\b(gene|genetic|mutation|variant|inherit(ed|ance)?|chromosom(e|al)|"
            r"autosomal|x-linked|genotype|allele|deletion|duplication|"
            r"pathogenic|missense|nonsense|splicing)\b",
            re.I,
        ),
    ),
    (
        "diagnosis",
        re.compile(
            r"\b(diagnos(is|e|ed|tic)|biomarker|screen(ing)?|test|imaging|mri|"
            r"ultrasound|histolog(y|ical)|assay|detection|differential diagnosis|"
            r"el escorial|criteria)\b",
            re.I,
        ),
    ),
    (
        "epidemiology",
        re.compile(
            r"\b(epidemiolog(y|ical)|prevalence|incidence|population|cohort|"
            r"registry|natural history|demographic|morbidity|mortality rate)\b",
            re.I,
        ),
    ),
    (
        "trial_eligibility",
        re.compile(
            r"\b(eligibility|inclusion criteria|exclusion criteria|recruit(ment|ing)|"
            r"enroll(ment|ing)|participants?|subjects?|nct\d+|phase [i1-4])\b",
            re.I,
        ),
    ),
    (
        "prognosis",
        re.compile(
            r"\b(prognos(is|tic)|survival|outcome|progression|mortality|"
            r"life expectancy|quality of life|longitudinal|follow-up)\b",
            re.I,
        ),
    ),
    (
        "pathophysiology",
        re.compile(
            r"\b(pathophysiolog(y|ical)|mechanism|molecular|cellular|"
            r"biochemical|metabolic|pathway|etiology|aetiology|onset)\b",
            re.I,
        ),
    ),
]

_STUDY_TYPE_HINTS: dict[str, list[str]] = {
    "review": ["treatment", "diagnosis", "epidemiology"],
    "meta_analysis": ["treatment", "epidemiology", "prognosis"],
    "clinical_trial": ["treatment", "trial_eligibility"],
    "case_report": ["symptom", "diagnosis"],
}

_SOURCE_DEFAULTS: dict[str, list[str]] = {
    "orphanet": ["epidemiology", "genetic_cause"],
    "clinicaltrials": ["trial_eligibility", "treatment"],
    "pubmed": [],
    "nord": ["symptom", "treatment"],
    "fda": ["treatment"],
}


def classify_clinical_categories(
    text: str,
    *,
    title: str = "",
    source: str = "",
    doc_type: str = "",
    study_type: str = "",
) -> list[str]:
    """Return ordered unique clinical categories for a document."""
    combined = f"{title}\n{text}".strip()
    if not combined:
        return list(_SOURCE_DEFAULTS.get(source, ["treatment"]))

    matched: list[str] = []
    for category, pattern in _TEXT_RULES:
        if pattern.search(combined):
            matched.append(category)

    if study_type:
        for cat in _STUDY_TYPE_HINTS.get(study_type, []):
            if cat not in matched:
                matched.append(cat)

    for cat in _SOURCE_DEFAULTS.get(source, []):
        if cat not in matched:
            matched.append(cat)

    if doc_type == "trial" and "trial_eligibility" not in matched:
        matched.insert(0, "trial_eligibility")
    if doc_type == "registry_entry" and "epidemiology" not in matched:
        matched.append("epidemiology")

    return matched or ["treatment"]
