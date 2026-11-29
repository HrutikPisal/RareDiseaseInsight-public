"""
HPO-oriented phenotype matcher (pilot).

Maps free-text symptoms to phenotype-like tokens and ranks seed diseases using
Postgres graph phenotype nodes from Orphadata ingestion.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from db.postgres_client import PostgresStore
from services.seed_loader import canonicalize_seed_name, load_seed_diseases

logger = logging.getLogger(__name__)

_SYMPTOM_SPLIT = re.compile(r"[,;\n]+")


def _normalize_term(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 4}


def phrase_matches_phenotype(phrase: str, pheno: str) -> bool:
    """Substring or significant token overlap between symptom phrase and phenotype label."""
    if phrase in pheno or pheno in phrase:
        return True
    phrase_tokens = _token_set(phrase)
    pheno_tokens = _token_set(pheno)
    if phrase_tokens & pheno_tokens:
        return True
    if len(phrase) >= 5:
        for token in phrase_tokens:
            if token in pheno:
                return True
    return False


def parse_symptom_phrases(text: str) -> list[str]:
    parts = [_normalize_term(p) for p in _SYMPTOM_SPLIT.split(text) if p.strip()]
    return [p for p in parts if len(p) >= 3]


def _load_phenotype_index() -> dict[str, list[str]]:
    """disease canonical name -> list of phenotype labels from Postgres graph."""
    store = PostgresStore()
    index: dict[str, list[str]] = {}
    for seed in load_seed_diseases():
        name = seed["canonical_name"]
        orpha = seed.get("orpha_code")
        if not orpha:
            continue
        nodes = store.find_nodes_by_orpha(orpha)
        if not nodes:
            continue
        phenos: list[str] = []
        for node in nodes:
            neighbors = store.get_neighbors(
                node["id"],
                rel_type="has_phenotype",
                direction="out",
            )
            for nb in neighbors:
                label = _normalize_term(nb.get("label") or "")
                if label and label not in phenos:
                    phenos.append(label)
        if phenos:
            index[name] = phenos
    return index


def match_differential(
    symptoms_text: str,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """
    Score seed diseases by symptom phrase overlap with graph phenotypes.
    Returns ranked candidates with matched phenotype terms (explainable pilot).
    """
    phrases = parse_symptom_phrases(symptoms_text)
    if not phrases:
        return {
            "symptoms": [],
            "candidates": [],
            "phenotype_graph_diseases": 0,
            "disclaimer": (
                "Research support only — not a clinical diagnosis. "
                "Consult a qualified clinician."
            ),
        }

    try:
        phenotype_index = _load_phenotype_index()
    except Exception as exc:
        logger.warning("[phenotype_matcher] graph index unavailable: %s", exc)
        phenotype_index = {}

    seeds = {d["canonical_name"] for d in load_seed_diseases()}
    scored: list[tuple[float, dict[str, Any]]] = []

    for disease in seeds:
        phenos = phenotype_index.get(disease, [])
        matched: list[str] = []
        score = 0.0
        for phrase in phrases:
            for pheno in phenos:
                if phrase_matches_phenotype(phrase, pheno):
                    matched.append(pheno)
                    score += 1.0
                    break
        if score <= 0:
            continue
        scored.append(
            (
                score / max(len(phrases), 1),
                {
                    "disease_name": disease,
                    "match_score": round(score / max(len(phrases), 1), 3),
                    "matched_phenotypes": matched[:12],
                    "hpo_ids": [],
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    candidates = [item for _, item in scored[:top_k]]

    return {
        "symptoms": phrases,
        "candidates": candidates,
        "phenotype_graph_diseases": len(phenotype_index),
        "disclaimer": (
            "Research support only — not a clinical diagnosis. "
            "Consult a qualified clinician."
        ),
    }
