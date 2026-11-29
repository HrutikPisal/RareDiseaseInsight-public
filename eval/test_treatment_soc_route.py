"""Offline routing checks for needs_treatment_soc."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.agent_allocator import allocate_agents
from services.query_router import classify_query


def test_wilson_treatment_soc():
    q = "What are the treatment options for Wilson disease?"
    assert classify_query(q) == "needs_treatment_soc"
    plan = allocate_agents("needs_treatment_soc", disease_resolved=True)
    assert plan.synthesis_mode == "standard_of_care"
    assert plan.force_evidence_verification is True


def test_latest_stays_literature():
    q = "What is the latest Wilson disease treatment research?"
    assert classify_query(q) == "needs_literature_retrieval"


if __name__ == "__main__":
    test_wilson_treatment_soc()
    test_latest_stays_literature()
    print("ok")
