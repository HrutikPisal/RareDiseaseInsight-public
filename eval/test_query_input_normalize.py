"""User query normalization and routing stability (Phase A/B)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.main import QueryRequest
from services.query_normalize import normalize_user_query, validate_user_query
from services.query_router import classify_query
from services.seed_loader import match_seed_in_query


def test_normalize_collapses_whitespace_and_nbsp():
    raw = "what   are    the   treatments   for   wilson\u00a0disease?"
    assert normalize_user_query(raw) == (
        "what are the treatments for wilson disease?"
    )


def test_multiline_split_disease_seed_match():
    q = "what are the treatments for \n wilson \n disease?"
    assert match_seed_in_query(q) == "Wilson disease"


def test_extra_spaces_same_route_as_clean():
    clean = "what are the treatments for wilson disease?"
    messy = "what   are    the   treatments   for   wilson   disease?"
    assert classify_query(clean) == classify_query(messy)
    assert match_seed_in_query(messy) == "Wilson disease"


def test_punctuation_only_rejected_by_pydantic():
    with pytest.raises(ValidationError) as exc:
        QueryRequest(question="???")
    assert "readable text" in str(exc.value).lower() or "punctuation" in str(exc.value).lower()


def test_query_request_normalizes_internal_newlines():
    req = QueryRequest(question="  what \n are \n treatments for wilson disease?  ")
    assert "\n" not in req.question
    assert "wilson disease" in req.question


def test_max_length_enforced():
    with pytest.raises(ValueError):
        validate_user_query("a " * 2000, max_length=100, field="question")
