"""Routing regressions from QA round 2 (graph + clarification)."""

from services.query_router import classify_query, needs_clarification


def test_gla_gene_routes_to_graph():
    assert classify_query("GLA gene related rare diseases") == "needs_graph_retrieval"


def test_fatigue_clarification():
    assert needs_clarification("what causes fatigue") is True
    assert classify_query("what causes fatigue") == "needs_clarification"


def test_named_disease_not_clarification():
    assert classify_query("What are symptoms of Wilson disease?") == "needs_symptom_explanation"
