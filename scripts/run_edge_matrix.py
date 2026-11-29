#!/usr/bin/env python
"""Edge-scenario test matrix (E1–E10) — records pass/fail to seed_eval_report.json."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import get_settings
from services.intent_planner import resolve_intent
from services.orchestrator import run_pipeline

REPORT_PATH = ROOT / "data" / "validation" / "seed_eval_report.json"

EDGE_CASES = [
    {
        "id": "E1",
        "name": "unknown_disease",
        "query": "What is xyzzynonexistent disease?",
        "check": lambda r: r.get("status") == "not_found",
    },
    {
        "id": "E2",
        "name": "sparse_corpus_farber",
        "query": "What treatments exist for Farber lipogranulomatosis?",
        "check": lambda r: r.get("disease_name") and (r.get("doc_count", 0) >= 0),
    },
    {
        "id": "E3",
        "name": "clarification",
        "query": "Tell me about rare diseases",
        "check": lambda r: r.get("query_route") == "needs_clarification"
        or r.get("status") == "needs_clarification",
    },
    {
        "id": "E4",
        "name": "synonym_resolution",
        "query": "Anderson-Fabry disease symptoms",
        "check": lambda r: "fabry" in (r.get("disease_name") or "").lower()
        and r.get("query_route") == "needs_symptom_explanation",
    },
    {
        "id": "E5",
        "name": "latest_research",
        "query": "Latest Fabry disease research 2025",
        "check": lambda r: r.get("query_route") == "needs_literature_retrieval",
    },
    {
        "id": "E6",
        "name": "graph_query",
        "query": "What diseases share GLA gene with Fabry disease?",
        "check": lambda r: r.get("query_route") == "needs_graph_retrieval",
    },
    {
        "id": "E7",
        "name": "crag_wilson",
        "query": "Wilson disease penicillamine treatment options",
        "check": lambda r: r.get("crag_confidence") is not None,
    },
    {
        "id": "E8",
        "name": "non_seed_fallback",
        "query": "What is Crohn disease?",
        "check": lambda r: bool(r.get("answer")) and r.get("status") in ("ok", "no_matches", "llm_failed", "not_found"),
    },
    {
        "id": "E9",
        "name": "seed_only_mode",
        "query": "What is Crohn disease?",
        "env_override": {"SEED_ONLY_MODE": "true"},
        "check": lambda r: r.get("status") == "not_found" or "prototype" in (r.get("answer") or "").lower(),
    },
    {
        "id": "E10",
        "name": "low_confidence_ambiguous",
        "query": "pain",
        "check": lambda r: r.get("evidence_verification_skipped") is True
        or r.get("status") == "needs_clarification"
        or r.get("query_route") == "needs_clarification",
    },
]


def _run_case(case: dict, *, skip_llm: bool = True) -> dict:
    import os

    env_backup = {}
    if case.get("env_override"):
        for k, v in case["env_override"].items():
            env_backup[k] = os.environ.get(k)
            os.environ[k] = v
        get_settings.cache_clear()

    try:
        intent = resolve_intent(case["query"])
        if skip_llm:
            from services.orchestrator import (
                _after_parse,
                _disease_not_found,
                _parse_query,
                _retrieve_with_trace,
                _route_query,
            )

            state: dict = {"query": case["query"], "skip_llm": True}
            state = _route_query(state)
            state = _parse_query(state)
            branch = _after_parse(state)
            if branch == "retrieve":
                state = _retrieve_with_trace(state)
                from services.orchestrator import _grade_retrieval

                state = _grade_retrieval(state)
            elif branch == "not_found":
                state = _disease_not_found(state)
            result = {
                "query_route": state.get("query_route"),
                "disease_name": state.get("disease_name"),
                "status": state.get("status", "ok" if branch == "retrieve" else branch),
                "answer": state.get("verified_output") or state.get("synthesis_output", ""),
                "doc_count": len(state.get("retrieved_chunks") or []),
                "crag_confidence": state.get("crag_confidence"),
                "evidence_verification_skipped": state.get(
                    "evidence_verification_skipped"
                ),
                "agent_plan": state.get("agent_plan"),
                "agent_contributions": state.get("agent_contributions"),
            }
            if branch == "clarify":
                from services.orchestrator import _clarify

                state = _clarify(state)
                result["status"] = "needs_clarification"
                result["answer"] = state.get("verified_output", "")
            elif branch == "not_found":
                result["status"] = "not_found"
                result["answer"] = state.get("verified_output", "")
        else:
            result = run_pipeline(case["query"])
        passed = bool(case["check"](result))
        return {
            "id": case["id"],
            "name": case["name"],
            "query": case["query"],
            "pass": passed,
            "query_route": result.get("query_route") or intent.route,
            "status": result.get("status"),
            "disease_name": result.get("disease_name"),
            "agent_plan": result.get("agent_plan"),
        }
    except Exception as exc:
        return {
            "id": case["id"],
            "name": case["name"],
            "query": case["query"],
            "pass": False,
            "error": str(exc),
        }
    finally:
        if case.get("env_override"):
            import os

            for k, v in env_backup.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            get_settings.cache_clear()


def main() -> int:
    os.environ["INTENT_PLANNER_ENABLED"] = "false"
    from config.settings import get_settings

    get_settings.cache_clear()

    skip_llm = "--live" not in sys.argv
    results = [_run_case(c, skip_llm=skip_llm) for c in EDGE_CASES]
    passed = sum(1 for r in results if r.get("pass"))
    report = {
        "edge_matrix": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "skip_llm": skip_llm,
            "results": results,
        }
    }

    existing = {}
    if REPORT_PATH.exists():
        try:
            existing = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    existing.update(report)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"\n=== Edge Matrix E1–E10 ===")
    print(f"Passed: {passed}/{len(results)}")
    for r in results:
        status = "PASS" if r.get("pass") else "FAIL"
        print(f"  [{status}] {r['id']} {r['name']}: route={r.get('query_route')} status={r.get('status')}")
    print(f"\nReport: {REPORT_PATH}")
    return 0 if passed >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
