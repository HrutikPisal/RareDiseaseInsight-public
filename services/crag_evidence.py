"""CRAG evidence weighting: recency, study hierarchy, optional Jev gates."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from config.settings import get_settings

STUDY_TYPE_WEIGHT: dict[str, float] = {
    "meta_analysis": 1.15,
    "systematic_review": 1.12,
    "registry_entry": 1.08,
    "trial": 1.05,
    "journal_article": 1.0,
    "case_report": 0.92,
    "preprint": 0.88,
    "web": 0.85,
}

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _parse_year(text: str, metadata: dict[str, Any]) -> int | None:
    for key in ("published_date", "publication_date", "ingested_at"):
        raw = metadata.get(key) or text
        if not raw:
            continue
        if isinstance(raw, str):
            m = _YEAR_RE.search(raw)
            if m:
                try:
                    return int(m.group(0))
                except ValueError:
                    pass
    m = _YEAR_RE.search(text[:400])
    if m:
        try:
            return int(m.group(0))
        except ValueError:
            return None
    return None


def temporal_decay_multiplier(year: int | None, *, half_life_years: float = 8.0) -> float:
    if year is None:
        return 0.95
    age = max(0, date.today().year - year)
    return 0.5 ** (age / half_life_years) if half_life_years > 0 else 1.0


def evidence_weight(chunk: dict[str, Any]) -> float:
    doc_type = str(chunk.get("doc_type") or "journal_article").lower()
    base = STUDY_TYPE_WEIGHT.get(doc_type, 1.0)
    tier = chunk.get("trust_tier")
    tier_mult = 1.0
    if isinstance(tier, int):
        tier_mult = {1: 1.05, 2: 1.0, 3: 0.9}.get(tier, 1.0)
    year = _parse_year(chunk.get("text", ""), chunk)
    return base * tier_mult * temporal_decay_multiplier(year)


def jev_chunk_relevant(query: str, chunk_text: str) -> float | None:
    settings = get_settings()
    if not settings.jev_crag_grade:
        return None
    from tools.jev_client import decide, noul_yes

    resp = decide(
        {"question": query[:500], "passage": chunk_text[:1200]},
        {
            "relevant": {
                "type": "noul",
                "instructions": "Is this passage relevant to answering the question?",
            }
        },
    )
    if not resp:
        return None
    answers = resp.get("answers") or {}
    if noul_yes(answers.get("relevant")):
        return 1.0
    if noul_yes(answers.get("relevant"), min_prob=0.0) is False:
        return 0.0
    return None


def jev_detect_contradiction(passage_a: str, passage_b: str) -> bool:
    settings = get_settings()
    if not settings.jev_crag_grade:
        return False
    from tools.jev_client import decide, noul_yes

    resp = decide(
        {"a": passage_a[:900], "b": passage_b[:900]},
        {
            "contradicts": {
                "type": "noul",
                "instructions": (
                    "Do these two clinical passages contradict each other on treatment, "
                    "diagnosis, or prognosis (not merely different emphasis)?"
                ),
            }
        },
    )
    if not resp:
        return False
    answers = resp.get("answers") or {}
    return bool(noul_yes(answers.get("contradicts"), min_prob=0.6))


def find_conflicting_chunk_ids(chunks: list[dict[str, Any]], *, top_n: int = 4) -> list[str]:
    if len(chunks) < 2:
        return []
    ids: list[str] = []
    subset = chunks[:top_n]
    for i in range(len(subset)):
        for j in range(i + 1, len(subset)):
            a, b = subset[i], subset[j]
            if jev_detect_contradiction(a.get("text", ""), b.get("text", "")):
                for c in (a, b):
                    cid = c.get("chunk_id")
                    if cid and cid not in ids:
                        ids.append(str(cid))
    return ids
