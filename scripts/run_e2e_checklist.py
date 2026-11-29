#!/usr/bin/env python
"""
End-to-end checklist — runs all test tiers and writes one JSON report.

Usage:
  python scripts/run_e2e_checklist.py              # infra + routing + retrieval (no LLM)
  python scripts/run_e2e_checklist.py --live       # include live LLM sample (3 queries)
  python scripts/run_e2e_checklist.py --quick      # tier 0 + routing only
  python scripts/run_e2e_checklist.py --with-api   # include FastAPI TestClient checks
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_PATH = ROOT / "data" / "validation" / "e2e_checklist_report.json"

# Release gates (minimum pass counts)
GATES = {
    "tier0_preflight": {"min_pass": 4, "total": 5},
    "tier1_routing_routes": {"min_pass": 9, "total": 9},
    "tier1_routing_seed50": {"min_pass": 48, "total": 50},
    "tier2_agents": {"min_pass": 2, "total": 2},
    "tier3_edge_matrix": {"min_pass": 8, "total": 10},
    "tier4_patient": {"min_pass": 4, "total": 5},
    "tier5_retrieval": {"min_pass": 45, "total": 50},
    "tier6_qa_citation": {"min_pass": 1, "total": 1},
    "tier7_infra": {"min_pass": 13, "total": 13, "allow_skips": True},
    "tier8_api": {"min_pass": 6, "total": 6},
    "tier9_observability": {"min_pass": 1, "total": 1, "optional": True},
    "tier10_live": {"min_pass": 2, "total": 3, "optional": True},
    "tier11_live_patient": {"min_pass": 4, "total": 5, "optional": True},
}

ROUTE_CASES = [
    ("R-01", "cached_disease_answer", "What is Fabry disease?"),
    ("R-02", "needs_symptom_explanation", "Anderson-Fabry disease symptoms"),
    ("R-03", "needs_literature_retrieval", "Latest Fabry disease research 2025"),
    ("R-04", "needs_trial_match_v2", "Recruiting clinical trials for ALS"),
    ("R-05", "needs_graph_retrieval", "What diseases share the GLA gene with Fabry disease?"),
    ("R-06", "needs_clarification", "Tell me about rare diseases"),
    ("R-07", "needs_patient_guidance", "I was diagnosed with Fabry 2 years ago — is nerve pain normal?"),
    ("R-08", "needs_drug_discovery", "New drug developments for Wilson disease"),
    ("R-09", "needs_prevention_options", "Prevention options for Wilson disease"),
]

PATIENT_CASES = [
    ("PT-01", "needs_patient_guidance", "I was diagnosed with Fabry 2 years ago and still have nerve pain"),
    ("PT-02", "needs_patient_guidance", "My child has Fabry disease — what prevention options exist?"),
    ("PT-03", "needs_patient_guidance", "Should I stop my penicillamine for Wilson disease?"),
    ("PT-04", "needs_drug_discovery", "New drug developments for Wilson disease"),
    ("PT-05", "needs_prevention_options", "What prevention options exist for Wilson disease?"),
]

LIVE_SAMPLE_QUERIES = [
    "What is Fabry disease?",
    "Latest Fabry disease research on enzyme replacement",
    "I was diagnosed with Wilson disease — what treatments should I discuss with my doctor?",
]

LIVE_PATIENT_QUERIES = [
    {
        "id": "LP-01",
        "query": "My 8-year-old son has Duchenne muscular dystrophy — are there recruiting trials?",
        "expect_route": "needs_patient_guidance",
        "min_trials": 0,
    },
    {
        "id": "LP-02",
        "query": "Are there recruiting clinical trials for Gaucher disease?",
        "expect_route": "needs_trial_match_v2",
        "min_trials": 1,
    },
    {
        "id": "LP-03",
        "query": "I have Fabry disease and neuropathic pain — what should I know about treatment options?",
        "expect_route": "needs_patient_guidance",
        "min_trials": 0,
    },
    {
        "id": "LP-04",
        "query": "Recruiting clinical trials for Wilson disease liver symptoms",
        "expect_route": "needs_trial_match_v2",
        "min_trials": 0,
    },
    {
        "id": "LP-05",
        "query": "What prevention options exist for Niemann-Pick disease type C carriers?",
        "expect_route": "needs_prevention_options",
        "min_trials": 0,
    },
]


def _tier_result(name: str, results: list[dict], *, gate_key: str | None = None) -> dict:
    passed = sum(1 for r in results if r.get("pass"))
    total = len(results)
    gate = GATES.get(gate_key or name, {})
    min_pass = gate.get("min_pass", total)
    optional = gate.get("optional", False)
    ok = passed >= min_pass
    return {
        "tier": name,
        "passed": passed,
        "failed": total - passed,
        "total": total,
        "gate_min": min_pass,
        "gate_pass": ok,
        "optional": optional,
        "results": results,
    }


def _check(name: str, fn: Callable[[], bool], detail: str = "") -> dict:
    try:
        ok = fn()
        return {"id": name, "pass": ok, "detail": detail or ("ok" if ok else "failed")}
    except Exception as exc:
        return {"id": name, "pass": False, "detail": str(exc)}


def run_tier0_preflight() -> dict:
    results: list[dict] = []

    def qdrant_ok() -> bool:
        from db.qdrant_client import QdrantStore

        store = QdrantStore()
        return store.count() > 100

    def redis_ok() -> bool:
        from db.redis_client import RedisStore

        return RedisStore().ping()

    def postgres_ok() -> bool:
        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        return pg.ping() and pg.count_seed_diseases() >= 25

    def chroma_ok() -> bool:
        from tools.disease_store import get_document_count

        return get_document_count() > 1000

    def embed_ok() -> bool:
        path = ROOT / "data" / "validation" / "embed_report.json"
        if not path.exists():
            return True
        data = json.loads(path.read_text(encoding="utf-8"))
        pre = data.get("total_prevector_chunks") or 0
        after = data.get("qdrant_points_after") or 0
        if pre <= 0:
            return True
        return after / pre >= 0.5

    results.append(_check("P0-1_qdrant", qdrant_ok))
    results.append(_check("P0-2_redis", redis_ok))
    results.append(_check("P0-3_postgres", postgres_ok))
    results.append(_check("P0-4_chroma", chroma_ok))
    results.append(_check("P0-5_embed_progress", embed_ok))
    return _tier_result("tier0_preflight", results, gate_key="tier0_preflight")


def run_tier1_routing_routes() -> dict:
    from services.intent_planner import resolve_intent

    results = []
    for case_id, expected, query in ROUTE_CASES:
        actual = resolve_intent(query).route
        ok = actual == expected
        results.append(
            {
                "id": case_id,
                "pass": ok,
                "query": query[:80],
                "expected_route": expected,
                "actual_route": actual,
            }
        )
    return _tier_result("tier1_routing_routes", results, gate_key="tier1_routing_routes")


def run_tier1_routing_seed50() -> dict:
    from eval.run_eval import eval_routing, load_seed_queries

    routing = eval_routing(load_seed_queries())
    results = [
        {
            "id": r["id"],
            "pass": r["pass"],
            "expected": r.get("expected"),
            "actual": r.get("actual"),
        }
        for r in routing["results"]
    ]
    tier = _tier_result("tier1_routing_seed50", results, gate_key="tier1_routing_seed50")
    tier["passed"] = routing["passed"]
    tier["failed"] = routing["total"] - routing["passed"]
    tier["total"] = routing["total"]
    tier["gate_pass"] = routing["passed"] >= GATES["tier1_routing_seed50"]["min_pass"]
    return tier


def run_tier2_agents() -> dict:
    results: list[dict] = []

    def scraper() -> bool:
        from agents.scraper_agent import ScraperAgent

        state = ScraperAgent().run(
            {"disease_name": "Fabry disease", "query": "What is Fabry disease?"}
        )
        return len(state.get("scraped_chunks") or []) >= 1

    def research() -> bool:
        from agents.research_agent import ResearchAgent

        state = ResearchAgent().run(
            {
                "disease_name": "Fabry disease",
                "query": "Latest Fabry disease research",
                "query_route": "needs_literature_retrieval",
                "research_intents": ["new_developments"],
            }
        )
        return len(state.get("research_docs") or []) >= 1

    results.append(_check("A-01_scraper", scraper))
    results.append(_check("A-02_research", research))
    return _tier_result("tier2_agents", results, gate_key="tier2_agents")


def _load_edge_matrix_module():
    import importlib.util

    path = ROOT / "scripts" / "run_edge_matrix.py"
    spec = importlib.util.spec_from_file_location("run_edge_matrix", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def run_tier3_edge_matrix() -> dict:
    mod = _load_edge_matrix_module()
    EDGE_CASES = mod.EDGE_CASES
    _run_case = mod._run_case

    results = []
    for case in EDGE_CASES:
        r = _run_case(case, skip_llm=True)
        results.append(
            {
                "id": r["id"],
                "pass": r.get("pass", False),
                "name": r.get("name"),
                "query_route": r.get("query_route"),
                "status": r.get("status"),
                "error": r.get("error"),
            }
        )
    return _tier_result("tier3_edge_matrix", results, gate_key="tier3_edge_matrix")


def run_tier4_patient() -> dict:
    from services.intent_planner import resolve_intent

    results = []
    for case_id, expected, query in PATIENT_CASES:
        intent = resolve_intent(query)
        ok = intent.route == expected
        results.append(
            {
                "id": case_id,
                "pass": ok,
                "expected_route": expected,
                "actual_route": intent.route,
                "patient_detected": intent.patient_context_detected,
            }
        )
    return _tier_result("tier4_patient", results, gate_key="tier4_patient")


def run_tier5_retrieval(*, full: bool = False) -> dict:
    from eval.run_eval import eval_seed_retrieval, load_seed_queries

    queries = load_seed_queries()
    if not full and len(queries) > 15:
        # Stratified sample: first of each category for speed
        seen: set[str] = set()
        sampled = []
        for q in queries:
            cat = q.get("category", "other")
            if cat not in seen:
                seen.add(cat)
                sampled.append(q)
        if len(sampled) < 15:
            for q in queries:
                if q not in sampled:
                    sampled.append(q)
                if len(sampled) >= 15:
                    break
        queries = sampled[:15]

    retrieval = eval_seed_retrieval(queries)
    results = [
        {
            "id": r["id"],
            "pass": r.get("pass", False),
            "reasons": r.get("reasons", []),
            "route": r.get("route"),
        }
        for r in retrieval["results"]
        if not r.get("pass")
    ]
    tier = _tier_result("tier5_retrieval", results, gate_key="tier5_retrieval")
    tier["passed"] = retrieval["passed"]
    tier["failed"] = retrieval["total"] - retrieval["passed"]
    tier["total"] = retrieval["total"]
    tier["gate_pass"] = retrieval["passed"] >= min(
        GATES["tier5_retrieval"]["min_pass"] if full else max(len(queries) - 2, 1),
        len(queries),
    )
    tier["sampled"] = not full
    tier["sample_size"] = len(queries)
    return tier


def run_tier6_qa_citation() -> dict:
    from eval.run_eval import eval_citation_guard

    cg = eval_citation_guard()
    results = [{"id": "Q-01_citation_guard", "pass": cg.get("pass", False), "detail": cg}]
    return _tier_result("tier6_qa_citation", results, gate_key="tier6_qa_citation")


def run_tier7_infra() -> dict:
    from eval.run_eval import eval_infra

    infra = eval_infra(with_workers=False)
    results = [
        {
            "id": r["id"],
            "pass": r.get("pass", False),
            "status": r.get("actual_status"),
            "skipped": r.get("skipped", False),
            "detail": r.get("detail", ""),
        }
        for r in infra["results"]
    ]
    passed = infra["passed"]
    failed = infra["failed"]
    tier = _tier_result("tier7_infra", results, gate_key="tier7_infra")
    tier["passed"] = passed
    tier["failed"] = failed
    tier["skipped_expected"] = infra.get("skipped_expected", 0)
    tier["gate_pass"] = failed == 0 and passed >= GATES["tier7_infra"]["min_pass"]
    return tier


def run_tier8_api() -> dict:
    results: list[dict] = []
    try:
        from fastapi.testclient import TestClient

        from api.main import app

        with TestClient(app) as client:

            def status_ok() -> bool:
                r = client.get("/status")
                data = r.json()
                return r.status_code == 200 and data.get("chroma_connected")

            def seeds_ok() -> bool:
                r = client.get("/seed-diseases")
                return r.status_code == 200 and len(r.json()) == 25

            def health_ok() -> bool:
                return client.get("/health").status_code == 200

            def trials_fabry() -> bool:
                r = client.get("/trials/Fabry%20disease")
                return r.status_code == 200 and len(r.json().get("trials", [])) >= 1

            def trials_unknown() -> bool:
                r = client.get("/trials/xyzzynonexistent%20disease")
                data = r.json()
                return r.status_code == 200 and len(data.get("trials", [])) == 0

            def query_sync() -> bool:
                r = client.post(
                    "/query/sync",
                    json={"question": "What is Fabry disease?"},
                )
                if r.status_code != 200:
                    return False
                data = r.json()
                return bool(data.get("query_route")) and bool(data.get("disease_name"))

            results.append(_check("API-01_status", status_ok))
            results.append(_check("API-02_seed_diseases", seeds_ok))
            results.append(_check("API-03_health", health_ok))
            results.append(_check("API-04_trials_fabry", trials_fabry))
            results.append(_check("API-05_trials_unknown", trials_unknown))
            results.append(_check("API-06_query_sync", query_sync))
    except Exception as exc:
        results.append({"id": "API-init", "pass": False, "detail": str(exc)})

    return _tier_result("tier8_api", results, gate_key="tier8_api")


def run_tier9_observability() -> dict:
    from observability.langfuse_client import is_tracing_enabled

    results: list[dict] = []
    if not is_tracing_enabled():
        results.append(
            {
                "id": "O-01_langfuse",
                "pass": True,
                "detail": "skipped — Langfuse not configured",
                "skipped": True,
            }
        )
    else:
        from observability import QueryTrace

        trace = QueryTrace.start(name="e2e_probe", input_data={"probe": True})
        ok = bool(trace.trace_id)
        trace.finish(output={"ok": ok})
        results.append({"id": "O-01_langfuse", "pass": ok, "trace_id": trace.trace_id})

    tier = _tier_result("tier9_observability", results, gate_key="tier9_observability")
    tier["optional"] = True
    tier["gate_pass"] = all(r.get("pass") or r.get("skipped") for r in results)
    return tier


def run_tier10_live() -> dict:
    from services.orchestrator import run_pipeline

    results = []
    for i, query in enumerate(LIVE_SAMPLE_QUERIES, start=1):
        case_id = f"LIVE-{i:02d}"
        try:
            t0 = time.perf_counter()
            out = run_pipeline(query)
            elapsed = int((time.perf_counter() - t0) * 1000)
            ok = (
                bool(out.get("answer"))
                and out.get("status") not in ("error",)
                and (out.get("hallucination_rate") or 0) <= 0.08
            )
            if out.get("query_route") == "needs_patient_guidance":
                ok = ok and "educational" in (out.get("answer") or "").lower()
            results.append(
                {
                    "id": case_id,
                    "pass": ok,
                    "query": query[:80],
                    "query_route": out.get("query_route"),
                    "llm_provider": out.get("llm_provider"),
                    "hallucination_rate": out.get("hallucination_rate"),
                    "duration_ms": elapsed,
                }
            )
        except Exception as exc:
            results.append({"id": case_id, "pass": False, "query": query[:80], "error": str(exc)})

    tier = _tier_result("tier10_live", results, gate_key="tier10_live")
    tier["optional"] = True
    return tier


def run_tier11_live_patient() -> dict:
    from services.orchestrator import run_pipeline

    prev_qa = os.environ.get("EVIDENCE_VERIFICATION_CLAIM_VERIFY")
    os.environ["EVIDENCE_VERIFICATION_CLAIM_VERIFY"] = "true"
    from config.settings import get_settings

    get_settings.cache_clear()

    results = []
    try:
        for case in LIVE_PATIENT_QUERIES:
            case_id = case["id"]
            query = case["query"]
            try:
                t0 = time.perf_counter()
                out = run_pipeline(query)
                elapsed = int((time.perf_counter() - t0) * 1000)
                answer = out.get("answer") or ""
                rate = float(out.get("hallucination_rate") or 0)
                route = out.get("query_route")
                trials = out.get("trial_matches") or []

                ok = bool(answer) and rate <= 0.05 and out.get("status") not in ("error",)
                if case.get("expect_route"):
                    ok = ok and route == case["expect_route"]
                if route == "needs_patient_guidance":
                    ok = ok and "educational" in answer.lower()
                if case.get("min_trials", 0) > 0:
                    ok = ok and len(trials) >= case["min_trials"]

                results.append(
                    {
                        "id": case_id,
                        "pass": ok,
                        "query": query[:80],
                        "query_route": route,
                        "trial_count": len(trials),
                        "hallucination_rate": rate,
                        "duration_ms": elapsed,
                    }
                )
            except Exception as exc:
                results.append({"id": case_id, "pass": False, "query": query[:80], "error": str(exc)})
    finally:
        if prev_qa is None:
            os.environ.pop("EVIDENCE_VERIFICATION_CLAIM_VERIFY", None)
        else:
            os.environ["EVIDENCE_VERIFICATION_CLAIM_VERIFY"] = prev_qa
        get_settings.cache_clear()

    tier = _tier_result("tier11_live_patient", results, gate_key="tier11_live_patient")
    tier["optional"] = True
    return tier


def run_graph_eval() -> dict:
    from eval.run_eval import eval_routing, load_graph_eval_queries

    queries = load_graph_eval_queries()
    if not queries:
        return {"tier": "graph_eval", "passed": 0, "total": 0, "gate_pass": True, "results": []}
    routing = eval_routing(queries)
    results = [{"id": r["id"], "pass": r["pass"], "expected": r.get("expected"), "actual": r.get("actual")} for r in routing["results"]]
    passed = routing["passed"]
    total = routing["total"]
    return {
        "tier": "graph_eval",
        "passed": passed,
        "total": total,
        "gate_pass": passed >= max(total - 2, 0),
        "results": results,
    }


def build_report(
    tiers: dict[str, dict],
    *,
    live: bool,
    quick: bool,
    duration_ms: int,
) -> dict:
    failures = []
    for tier_name, tier in tiers.items():
        if not tier.get("gate_pass", True) and not tier.get("optional"):
            failures.append(
                {
                    "tier": tier_name,
                    "passed": tier.get("passed"),
                    "total": tier.get("total"),
                    "gate_min": tier.get("gate_min"),
                }
            )

    all_required_pass = all(
        t.get("gate_pass", True) for k, t in tiers.items() if not t.get("optional")
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "duration_ms": duration_ms,
        "mode": {"live": live, "quick": quick},
        "overall_pass": all_required_pass,
        "summary": {
            tier_name: f"{t.get('passed', 0)}/{t.get('total', 0)}"
            + (" OK" if t.get("gate_pass") else " FAIL")
            for tier_name, t in tiers.items()
        },
        "failures": failures,
        "tiers": tiers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full E2E checklist")
    parser.add_argument("--live", action="store_true", help="Include live LLM pipeline sample")
    parser.add_argument(
        "--live-patient",
        action="store_true",
        help="Include live patient/trial product route sample (5 queries, enables EVIDENCE_VERIFICATION_CLAIM_VERIFY)",
    )
    parser.add_argument("--quick", action="store_true", help="Tier 0 + routing only")
    parser.add_argument("--with-api", action="store_true", help="Include FastAPI TestClient tier")
    parser.add_argument(
        "--full-retrieval",
        action="store_true",
        help="Run all 50 retrieval eval queries (slow)",
    )
    parser.add_argument(
        "--report",
        default=str(REPORT_PATH),
        help="Output JSON report path",
    )
    args = parser.parse_args()

    # Avoid LLM planner quota noise during deterministic routing checks
    os.environ["INTENT_PLANNER_ENABLED"] = "false"
    from config.settings import get_settings

    get_settings.cache_clear()

    started = time.perf_counter()
    tiers: dict[str, dict] = {}

    print("=== E2E Checklist ===\n")

    print("[Tier 0] Pre-flight...")
    tiers["tier0_preflight"] = run_tier0_preflight()

    print("[Tier 1a] Route coverage (9 routes)...")
    tiers["tier1_routing_routes"] = run_tier1_routing_routes()

    print("[Tier 1b] Seed-50 routing...")
    tiers["tier1_routing_seed50"] = run_tier1_routing_seed50()

    if not args.quick:
        print("[Tier 2] Agents...")
        tiers["tier2_agents"] = run_tier2_agents()

        print("[Tier 3] Edge matrix...")
        tiers["tier3_edge_matrix"] = run_tier3_edge_matrix()

        print("[Tier 4] Patient routes...")
        tiers["tier4_patient"] = run_tier4_patient()

        print("[Tier 5] Retrieval (no LLM)...")
        tiers["tier5_retrieval"] = run_tier5_retrieval(full=args.full_retrieval)

        print("[Tier 6] QA citation guard...")
        tiers["tier6_qa_citation"] = run_tier6_qa_citation()

        print("[Tier 7] Infra component eval...")
        tiers["tier7_infra"] = run_tier7_infra()

        print("[Graph eval] Advanced queries...")
        tiers["graph_eval"] = run_graph_eval()

        print("[Tier 9] Observability...")
        tiers["tier9_observability"] = run_tier9_observability()

    if args.with_api or not args.quick:
        print("[Tier 8] API endpoints...")
        tiers["tier8_api"] = run_tier8_api()

    if args.live:
        os.environ.pop("INTENT_PLANNER_ENABLED", None)
        get_settings.cache_clear()
        print("[Tier 10] Live LLM sample...")
        tiers["tier10_live"] = run_tier10_live()

    if args.live_patient:
        os.environ.pop("INTENT_PLANNER_ENABLED", None)
        get_settings.cache_clear()
        print("[Tier 11] Live patient/trial product sample...")
        tiers["tier11_live_patient"] = run_tier11_live_patient()

    duration_ms = int((time.perf_counter() - started) * 1000)
    report = build_report(
        tiers,
        live=args.live or args.live_patient,
        quick=args.quick,
        duration_ms=duration_ms,
    )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== Summary ({duration_ms}ms) ===")
    for tier_name, summary in report["summary"].items():
        print(f"  {tier_name}: {summary}")
    print(f"\nOverall: {'PASS' if report['overall_pass'] else 'FAIL'}")
    print(f"Report: {report_path}")

    if report["failures"]:
        print("\nFailed tiers:")
        for f in report["failures"]:
            print(f"  - {f['tier']}: {f['passed']}/{f['total']} (need {f['gate_min']})")

    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
