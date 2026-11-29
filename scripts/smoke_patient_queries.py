#!/usr/bin/env python
"""Smoke tests for patient-centric routes and research intents."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.intent_planner import resolve_intent

PATIENT_QUERIES = [
    (
        "I was diagnosed with Fabry disease 2 years ago and still have nerve pain — is that normal progression?",
        "needs_patient_guidance",
    ),
    (
        "My child has Fabry disease — what prevention options exist?",
        "needs_patient_guidance",
    ),
    (
        "New drug developments for Wilson disease",
        "needs_drug_discovery",
    ),
    (
        "What prevention options exist for Wilson disease?",
        "needs_prevention_options",
    ),
    (
        "I have Wilson disease — should I stop my medication?",
        "needs_patient_guidance",
    ),
]


def main() -> int:
    passed = 0
    results = []
    for query, expected_route in PATIENT_QUERIES:
        intent = resolve_intent(query)
        ok = intent.route == expected_route
        passed += int(ok)
        results.append(
            {
                "query": query[:80],
                "expected_route": expected_route,
                "actual_route": intent.route,
                "pass": ok,
                "research_intents": intent.research_intents,
                "patient_detected": intent.patient_context_detected,
            }
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {expected_route} -> {intent.route} | {query[:60]}...")

    out_path = ROOT / "data" / "validation" / "patient_smoke.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"passed": passed, "total": len(PATIENT_QUERIES), "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nRouting: {passed}/{len(PATIENT_QUERIES)} passed")
    print(f"Report: {out_path}")
    return 0 if passed >= len(PATIENT_QUERIES) - 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
