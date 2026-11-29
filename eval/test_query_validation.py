"""Query request validation (empty / whitespace questions)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.main import QueryRequest


def test_query_request_rejects_whitespace_only():
    with pytest.raises(ValidationError) as exc:
        QueryRequest(question="   ")
    assert "question must not be empty" in str(exc.value)


def test_query_request_strips_surrounding_whitespace():
    req = QueryRequest(question="  What is Fabry disease?  ")
    assert req.question == "What is Fabry disease?"


def test_query_request_collapses_internal_whitespace():
    req = QueryRequest(question="What  is   Fabry   disease?")
    assert req.question == "What is Fabry disease?"
