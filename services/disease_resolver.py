"""
disease_resolver.py
-------------------
Resolve disease from user query without manual filters.

Order: LLM extraction → Chroma vector DB → CSV lookup (last fallback).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from config.settings import get_settings
from observability.instrumentation import traced_span
from services.entity_linker import lookup_csv_disease
from services.query_normalize import normalize_user_query
from services.seed_loader import (
    canonicalize_seed_name,
    match_seed_in_query,
    merge_seed_display_synonyms,
)
from tools.disease_store import get_disease_by_name, get_disease_from_csv, identify_disease
from tools.llm_synthesis import extract_disease_name

logger = logging.getLogger(__name__)

NOT_FOUND_METHOD = "not_found"
NOT_FOUND_MESSAGE = "Disease name not found."


@dataclass
class DiseaseResolution:
    disease_name: str
    synonyms: str
    match_score: float
    match_method: str
    query_intent: str
    fallback_match: dict[str, Any] | None = None
    orpha_code: str = ""
    catalog_tier: str = "unknown"

    @property
    def found(self) -> bool:
        return bool(self.disease_name) and self.match_method != NOT_FOUND_METHOD


def _clean_llm_name(raw: str | None) -> str:
    if not raw:
        return ""
    name = raw.strip().strip('"').strip("'")
    if not name or name.upper() == "NONE":
        return ""
    return name


def _disease_mentioned_in_text(disease_name: str, text: str) -> bool:
    return disease_name.strip().lower() in text.strip().lower()


def _from_chroma(
    candidate: str,
    *,
    query: str = "",
    allow_query_neighbor: bool = False,
) -> DiseaseResolution | None:
    exact = get_disease_by_name(candidate)
    if exact:
        return DiseaseResolution(
            disease_name=exact["disease_name"],
            synonyms=exact.get("synonyms", ""),
            match_score=float(exact.get("score", 0.0)),
            match_method="chroma_exact",
            query_intent=candidate,
        )

    candidate_csv = lookup_csv_disease(candidate)
    name, synonyms, score = identify_disease(candidate)
    max_distance = get_settings().disease_match_max_distance
    if not name or score > max_distance:
        return None

    if candidate_csv and name.lower() == candidate_csv["canonical_name"].lower():
        return DiseaseResolution(
            disease_name=name,
            synonyms=synonyms,
            match_score=score,
            match_method="chroma",
            query_intent=candidate,
        )

    if allow_query_neighbor and query and _disease_mentioned_in_text(name, query):
        return DiseaseResolution(
            disease_name=name,
            synonyms=synonyms,
            match_score=score,
            match_method="chroma",
            query_intent=query,
        )

    return None


def _apply_seed_canonical(resolution: DiseaseResolution) -> DiseaseResolution:
    from services.disease_registry import catalog_tier_for, orpha_for_disease

    if resolution.disease_name:
        resolution.disease_name = canonicalize_seed_name(resolution.disease_name)
        resolution.synonyms = merge_seed_display_synonyms(
            resolution.disease_name,
            resolution.synonyms or "",
            user_query=resolution.query_intent or "",
        )
        if not resolution.orpha_code:
            resolution.orpha_code = orpha_for_disease(resolution.disease_name)
        if resolution.catalog_tier == "unknown":
            resolution.catalog_tier = catalog_tier_for(
                resolution.disease_name,
                orpha_code=resolution.orpha_code,
            )
    return resolution


def _from_registry_query(query: str) -> DiseaseResolution | None:
    from services.disease_registry import (
        catalog_tier_for,
        match_registry_disease,
        resolve_registry_hit,
    )

    row = match_registry_disease(query) or resolve_registry_hit(query)
    if not row:
        return None
    name = row["canonical_name"]
    syns = row.get("synonyms") or []
    orpha = row.get("orpha_code") or ""
    tier = catalog_tier_for(name, orpha_code=orpha)
    syn_str = "|".join(str(s) for s in syns) if syns else ""
    hit = _from_chroma(name, query=query)
    if hit:
        hit.disease_name = name
        hit.match_method = "registry_chroma"
        hit.query_intent = query
        hit.orpha_code = orpha
        hit.catalog_tier = tier
        return hit
    return DiseaseResolution(
        disease_name=name,
        synonyms=syn_str,
        match_score=0.0,
        match_method="registry",
        query_intent=query,
        orpha_code=orpha,
        catalog_tier=tier,
    )


def _from_seed_query(query: str) -> DiseaseResolution | None:
    canonical = match_seed_in_query(query)
    if not canonical:
        return None
    hit = _from_chroma(canonical, query=query)
    if hit:
        hit.disease_name = canonical
        hit.match_method = "seed_query"
        hit.query_intent = query
        hit.catalog_tier = "featured"
        return hit
    return DiseaseResolution(
        disease_name=canonical,
        synonyms="",
        match_score=0.0,
        match_method="seed_query",
        query_intent=query,
        catalog_tier="featured",
    )


def _from_csv(candidate: str) -> DiseaseResolution | None:
    linked = lookup_csv_disease(candidate)
    canonical = linked["canonical_name"] if linked else candidate
    record = get_disease_from_csv(canonical)
    if not record:
        return None

    chroma_match = get_disease_by_name(record["disease_name"])
    if chroma_match:
        return DiseaseResolution(
            disease_name=chroma_match["disease_name"],
            synonyms=chroma_match.get("synonyms", ""),
            match_score=float(chroma_match.get("score", 0.0)),
            match_method="csv_chroma",
            query_intent=candidate,
        )

    return DiseaseResolution(
        disease_name=record["disease_name"],
        synonyms=record.get("synonyms", ""),
        match_score=float("inf"),
        match_method="csv",
        query_intent=candidate,
        fallback_match=record,
    )


def resolve_disease(
    query: str,
    user_override: str | None = None,
    *,
    skip_llm: bool = False,
) -> DiseaseResolution:
    """
    Determine disease for retrieval.

    Flow: override → registry → seed text match → LLM extract → Chroma → CSV.
    """
    with traced_span("disease_resolve", input_data={"query_len": len(query.strip())}) as meta:
        resolution = _resolve_disease_inner(query, user_override, skip_llm=skip_llm)
        meta.update(
            {
                "disease_name": resolution.disease_name,
                "match_method": resolution.match_method,
                "match_score": resolution.match_score,
                "orpha_code": resolution.orpha_code,
                "catalog_tier": resolution.catalog_tier,
            }
        )
        return resolution


def _resolve_disease_inner(
    query: str,
    user_override: str | None = None,
    *,
    skip_llm: bool = False,
) -> DiseaseResolution:
    query = normalize_user_query(query)
    if not query and not user_override:
        return DiseaseResolution("", "", float("inf"), NOT_FOUND_METHOD, query)

    if user_override:
        override = user_override.strip()
        for resolver in (
            lambda c: _from_chroma(c, query=query),
            _from_csv,
        ):
            hit = resolver(override)
            if hit:
                hit.match_method = "user_override"
                hit.query_intent = re.sub(re.escape(override), "", query, flags=re.IGNORECASE).strip() or query
                return _apply_seed_canonical(hit)
        reg_hit = _from_registry_query(override) or _from_registry_query(query)
        if reg_hit:
            reg_hit.match_method = "user_override_registry"
            return _apply_seed_canonical(reg_hit)
        seed_hit = _from_seed_query(query) or _from_seed_query(override)
        if seed_hit:
            seed_hit.match_method = "user_override_seed"
            return _apply_seed_canonical(seed_hit)
        return DiseaseResolution("", "", float("inf"), NOT_FOUND_METHOD, query)

    reg_hit = _from_registry_query(query)
    if reg_hit:
        return _apply_seed_canonical(reg_hit)

    seed_hit = _from_seed_query(query)
    if seed_hit:
        return _apply_seed_canonical(seed_hit)

    if skip_llm:
        hit = _from_chroma(query, query=query, allow_query_neighbor=True)
        if hit:
            hit.query_intent = query
            return _apply_seed_canonical(hit)
        hit = _from_csv(query)
        if hit:
            hit.query_intent = query
            return _apply_seed_canonical(hit)
        return DiseaseResolution("", "", float("inf"), NOT_FOUND_METHOD, query)

    raw_extracted = extract_disease_name(query)
    extracted = _clean_llm_name(raw_extracted)
    llm_said_none = raw_extracted is not None and not extracted
    logger.info(
        "[disease_resolver] LLM extracted disease candidate: '%s' (none=%s)",
        extracted or "(none)",
        llm_said_none,
    )

    if extracted:
        hit = _from_chroma(extracted, query=query)
        if hit:
            hit.query_intent = query
            if hit.match_method == "chroma":
                hit.match_method = "llm_chroma"
            elif hit.match_method == "chroma_exact":
                hit.match_method = "llm_chroma_exact"
            return _apply_seed_canonical(hit)

        hit = _from_csv(extracted)
        if hit:
            hit.query_intent = query
            hit.match_method = "llm_csv" if hit.match_method == "csv" else hit.match_method
            return _apply_seed_canonical(hit)

    if not llm_said_none:
        hit = _from_chroma(query, query=query, allow_query_neighbor=True)
        if hit:
            hit.query_intent = query
            return _apply_seed_canonical(hit)

        hit = _from_csv(query)
        if hit:
            hit.query_intent = query
            return _apply_seed_canonical(hit)

    seed_hit = _from_seed_query(query)
    if seed_hit:
        seed_hit.match_method = "seed_query_fallback"
        return _apply_seed_canonical(seed_hit)

    return DiseaseResolution("", "", float("inf"), NOT_FOUND_METHOD, query)
