"""Routing: trial intent with typo and patient mode should not lose trial route."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.intent_planner import resolve_intent
from services.query_router import classify_query


def test_trails_typo_classifies_as_trial_match():
    q = (
        "My 8 year old son was diagnosed with DMD. "
        "What trails might fit him for clinical studies?"
    )
    assert classify_query(q) == "needs_trial_match_v2"


def test_patient_mode_keeps_trial_route():
    q = (
        "My 8 year old son has Duchenne muscular dystrophy. "
        "What clinical trials might fit?"
    )
    assert classify_query(q) == "needs_trial_match_v2"
    with patch("services.intent_planner.should_use_planner", return_value=False):
        plan = resolve_intent(q, patient_mode=True)
    assert plan.route == "needs_trial_match_v2"


def test_gla_gene_linkage_routes_to_graph():
    q = "Which rare diseases are linked to the GLA gene?"
    assert classify_query(q) == "needs_graph_retrieval"
    with patch("services.intent_planner.should_use_planner", return_value=True):
        plan = resolve_intent(q)
    assert plan.route == "needs_graph_retrieval"


def test_trails_typo_with_patient_mode():
    q = "My 8 year old son has DMD — what trails might fit?"
    with patch("services.intent_planner.should_use_planner", return_value=False):
        plan = resolve_intent(q, patient_mode=True)
    assert plan.route == "needs_trial_match_v2"


if __name__ == "__main__":
    test_trails_typo_classifies_as_trial_match()
    test_patient_mode_keeps_trial_route()
    test_trails_typo_with_patient_mode()
    print("ok")
