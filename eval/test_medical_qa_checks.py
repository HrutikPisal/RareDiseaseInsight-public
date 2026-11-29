"""Unit tests for tools.medical_qa_checks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.medical_qa_checks import (
    check_contradictions,
    check_redundancy_readability,
    check_urgency_safety,
    compute_verification_status,
    dedupe_answer_text,
)


def test_dedupe_duplicate_sections():
    text = "## Established therapies - Line A.\n\n## Established therapies - Line B."
    cleaned, changed = dedupe_answer_text(text)
    assert changed
    assert cleaned.count("## Established therapies") == 1


def test_redundancy_check_passes_after_dedupe():
    text = "## Established therapies - Same claim here.\n\n## Established therapies - Same claim here."
    cleaned, result = check_redundancy_readability(text)
    assert result["passed"] is True
    assert result["id"] == "redundancy_readability"


def test_urgency_injects_for_wilson_transplant():
    text = "## Severe disease - Liver transplantation may be required for acute liver failure."
    updated, result, flags = check_urgency_safety(
        text, "needs_treatment_soc", "Wilson disease"
    )
    assert result["passed"] is True
    assert "urgent" in updated.lower()
    assert not flags


def test_verification_status_fails_on_risk_flag():
    checks = [{"id": "claim_entailment", "passed": True, "detail": None}]
    assert compute_verification_status(checks, ["claim_source_mismatch"], verification_skipped=False) == "fail"


def test_verification_status_pass():
    checks = [
        {"id": "claim_entailment", "passed": True, "detail": None},
        {"id": "contradiction", "passed": True, "detail": None},
    ]
    assert compute_verification_status(checks, [], verification_skipped=False) == "pass"


def test_ttm_not_confused_with_trientine():
    text = (
        "## Established therapies - trientine (standard) [c1]. "
        "## Emerging or investigational - Tetrathiomolybdate (TTM) investigational [c2]."
    )
    _, result, flags = check_contradictions(text)
    assert result["passed"] is True
    assert "internal_contradiction" not in flags


def test_contradiction_detects_established_vs_investigational():
    text = (
        "## Established therapies - Penicillamine is first-line standard care. "
        "## Emerging or investigational - Penicillamine is investigational only."
    )
    _, result, flags = check_contradictions(text)
    assert result["passed"] is False or "internal_contradiction" in flags


if __name__ == "__main__":
    test_dedupe_duplicate_sections()
    test_redundancy_check_passes_after_dedupe()
    test_urgency_injects_for_wilson_transplant()
    test_verification_status_fails_on_risk_flag()
    test_verification_status_pass()
    test_contradiction_detects_established_vs_investigational()
    print("medical_qa_checks tests ok")
