"""Disease registry and catalog resolution."""

from __future__ import annotations

from services.disease_registry import (
    is_catalog_disease,
    match_registry_disease,
    search_diseases,
)
from services.disease_registry import catalog_tier_for


def test_wilson_in_registry_cache():
    hit = match_registry_disease("what are treatments for wilson disease?")
    assert hit is not None
    assert "wilson" in hit["canonical_name"].lower()


def test_search_returns_rows():
    rows = search_diseases("Wilson", limit=5)
    assert len(rows) >= 1


def test_wilson_catalog_tier():
    assert catalog_tier_for("Wilson disease") == "featured"
    assert is_catalog_disease("Wilson disease")
