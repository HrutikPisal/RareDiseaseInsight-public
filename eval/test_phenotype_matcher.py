"""Vignette tests for phenotype matcher (offline)."""

from __future__ import annotations

from services.phenotype_matcher import (
    match_differential,
    parse_symptom_phrases,
    phrase_matches_phenotype,
)


def test_parse_symptoms():
    phrases = parse_symptom_phrases("neuropathic pain, corneal opacity, angiokeratomas")
    assert "neuropathic pain" in phrases
    assert len(phrases) >= 2


def test_phrase_token_overlap():
    assert phrase_matches_phenotype("neuropathy", "peripheral neuropathy")
    assert phrase_matches_phenotype("hepatomegaly", "hepatic enlargement") is False


def test_match_returns_disclaimer():
    result = match_differential("fatigue, hepatomegaly")
    assert "disclaimer" in result
    assert isinstance(result["candidates"], list)
    assert "phenotype_graph_diseases" in result
    assert isinstance(result["phenotype_graph_diseases"], int)
