"""
run_eval.py
-----------
Automated eval harness for routing, citation format, hallucination scoring,
50-question seed prototype eval, and infrastructure component checks.

Usage:
  python -m eval.run_eval
  python -m eval.run_eval --live

  python -m eval.run_eval --seed-50 --retrieval
  python -m eval.run_eval --seed-50 --retrieval --live-sample 15
  python -m eval.run_eval --seed-50 --live
  python -m eval.run_eval --infra
  python -m eval.run_eval --seed-50 --retrieval --infra --report data/validation/seed_eval_report.json
  python -m eval.run_eval --orphanet-catalog --retrieval
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services.query_router import classify_query
from tools.citation_guard import extract_cited_ids, verify_citations

logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent
GOLDEN_PATH = EVAL_DIR / "golden_queries.json"
SEED_EVAL_PATH = EVAL_DIR / "seed_prototype_eval_50.json"
ORPHANET_CATALOG_EVAL_PATH = EVAL_DIR / "orphanet_catalog_retrieval.json"
GRAPH_EVAL_PATH = EVAL_DIR / "seed_eval_queries.json"
TRIAL_ELIGIBILITY_PATH = EVAL_DIR / "trial_eligibility_eval.json"
FAITHFULNESS_PATH = EVAL_DIR / "faithfulness_25.json"
TREATMENT_SOC_PATH = EVAL_DIR / "treatment_soc_cases.json"
SYMPTOM_ROUTES_PATH = EVAL_DIR / "symptom_diagnosis_routes.json"
CLINICAL_RUBRIC_PATH = EVAL_DIR / "clinical_answer_rubric.json"
INFRA_EVAL_PATH = EVAL_DIR / "infra_component_eval.json"
EMBED_REPORT_PATH = Path("data") / "validation" / "embed_report.json"
DEFAULT_REPORT_PATH = Path("data") / "validation" / "seed_eval_report.json"

CITATION_PATTERN = re.compile(r"\[CHUNK:([a-zA-Z0-9_\-]+)\]")

SKIP_STATUSES = frozenset(
    {
        "not_implemented_v1",
        "deprecated_noop_v1",
        "deprecated_delegate_v1",
        "skip_unless_workers",
        "skip_unless_configured",
    }
)


def load_golden_queries() -> list[dict]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return list(data.get("disease_queries") or data.get("questions") or [])


def load_seed_queries() -> list[dict]:
    data = json.loads(SEED_EVAL_PATH.read_text(encoding="utf-8"))
    return list(data.get("questions", data))


def load_orphanet_catalog_queries() -> list[dict]:
    if not ORPHANET_CATALOG_EVAL_PATH.exists():
        return []
    data = json.loads(ORPHANET_CATALOG_EVAL_PATH.read_text(encoding="utf-8"))
    return list(data)


def load_graph_eval_queries() -> list[dict]:
    if not GRAPH_EVAL_PATH.exists():
        return []
    data = json.loads(GRAPH_EVAL_PATH.read_text(encoding="utf-8"))
    return list(data.get("queries", data))


def load_trial_eligibility_cases() -> list[dict]:
    if not TRIAL_ELIGIBILITY_PATH.exists():
        return []
    data = json.loads(TRIAL_ELIGIBILITY_PATH.read_text(encoding="utf-8"))
    return list(data.get("cases", data))


def eval_trial_eligibility(cases: list[dict] | None = None) -> dict[str, Any]:
    """Run ClinicalAgent v2 eligibility scoring against eval cases."""
    from agents.clinical_agent import ClinicalAgent

    cases = cases or load_trial_eligibility_cases()
    if not cases:
        return {"total": 0, "passed": 0, "results": [], "skipped": True}

    agent = ClinicalAgent()
    passed = 0
    results: list[dict] = []

    for case in cases:
        entry: dict[str, Any] = {"id": case.get("id"), "pass": False}
        try:
            state = {
                "disease_name": case["disease"],
                "query": case.get("query", ""),
                "patient_context": case.get("patient_context") or {},
            }
            out = agent.run(state)
            trials = out.get("trial_matches") or []
            assertions = case.get("assertions") or {}
            min_trials = int(assertions.get("min_trials", 0))
            reasons: list[str] = []

            if len(trials) < min_trials:
                reasons.append(f"trials {len(trials)} < min {min_trials}")

            if assertions.get("require_fit_fields") and trials:
                top = trials[0]
                for field in ("match_score", "fit_label", "match_reasons"):
                    if field not in top:
                        reasons.append(f"missing field {field} on top trial")

            for kw in assertions.get("expect_blocker_keywords") or []:
                blockers = " ".join(
                    b for t in trials for b in (t.get("blockers") or [])
                ).lower()
                if kw.lower() not in blockers:
                    reasons.append(f"expected blocker keyword {kw!r}")

            entry["pass"] = len(reasons) == 0
            entry["trial_count"] = len(trials)
            entry["top_fit"] = trials[0].get("fit_label") if trials else None
            if reasons:
                entry["reasons"] = reasons
            if entry["pass"]:
                passed += 1
        except Exception as exc:
            entry["error"] = str(exc)
        results.append(entry)

    return {"total": len(cases), "passed": passed, "results": results}


def load_infra_checks() -> list[dict]:
    data = json.loads(INFRA_EVAL_PATH.read_text(encoding="utf-8"))
    return list(data.get("checks", data))


def _diseases_match(resolved: str, expected: str) -> bool:
    return resolved.strip().lower() == expected.strip().lower()


def qdrant_points_at_run() -> int:
    try:
        from db.qdrant_client import QdrantStore

        return QdrantStore().count()
    except Exception as exc:
        logger.debug("Qdrant count unavailable: %s", exc)
        return 0


def embed_progress() -> float | None:
    if not EMBED_REPORT_PATH.exists():
        return None
    try:
        report = json.loads(EMBED_REPORT_PATH.read_text(encoding="utf-8"))
        prevector = report.get("total_prevector_chunks") or 0
        if prevector <= 0:
            return None
        after = report.get("qdrant_points_after") or 0
        return min(after / prevector, 1.0)
    except Exception:
        return None


def warn_embed_prerequisite(threshold: float = 0.9) -> dict[str, Any]:
    progress = embed_progress()
    points = qdrant_points_at_run()
    info = {"embed_progress": progress, "qdrant_points": points}
    if progress is not None and progress < threshold:
        logger.warning(
            "Qdrant embed at %.1f%% (<%d%%) — retrieval eval may fail for unembedded diseases",
            progress * 100,
            int(threshold * 100),
        )
        info["warning"] = f"embed below {threshold:.0%}"
    return info


def eval_routing(queries: list[dict] | None = None) -> dict:
    queries = queries if queries is not None else load_golden_queries()
    passed = 0
    results = []
    for item in queries:
        route = classify_query(item["query"], item.get("disease_filter"))
        expected = item.get("expected_route", "")
        ok = route == expected
        if ok:
            passed += 1
        results.append({"id": item["id"], "expected": expected, "actual": route, "pass": ok})
    return {"total": len(queries), "passed": passed, "results": results}


def load_faithfulness_cases() -> list[dict]:
    if not FAITHFULNESS_PATH.exists():
        return []
    data = json.loads(FAITHFULNESS_PATH.read_text(encoding="utf-8"))
    return list(data.get("cases", data))


def eval_crag_abstain_bounds() -> dict:
    """Unit checks for thin-band abstain policy (no network)."""
    from services.retrieval_grader import resolve_crag_action

    cases = [
        (0.70, 0, "proceed"),
        (0.565, 0, "corrective"),
        (0.565, 1, "proceed"),
        (0.40, 0, "corrective"),
        (0.40, 2, "abstain"),
    ]
    results = []
    passed = 0
    for confidence, loops, expected in cases:
        actual = resolve_crag_action(confidence, loops)
        ok = actual == expected
        if ok:
            passed += 1
        results.append(
            {
                "confidence": confidence,
                "loops": loops,
                "expected": expected,
                "actual": actual,
                "pass": ok,
            }
        )
    return {"total": len(cases), "passed": passed, "results": results}


def _forbidden_phrase_violations(answer: str, phrases: list[str]) -> list[str]:
    violations: list[str] = []
    if not answer or not phrases:
        return violations
    lower_answer = answer.lower()
    for phrase in phrases:
        key = phrase.lower()
        if key not in lower_answer:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", answer):
            if key in sentence.lower() and not CITATION_PATTERN.search(sentence):
                violations.append(phrase)
                break
    return violations


def _answer_has_sections(answer: str, sections: list[str]) -> list[str]:
    missing: list[str] = []
    lower = answer.lower()
    for sec in sections:
        if sec.lower() not in lower and sec.replace("## ", "").lower() not in lower:
            missing.append(sec)
    return missing


def load_treatment_soc_spec() -> dict[str, Any]:
    if not TREATMENT_SOC_PATH.exists():
        return {}
    return json.loads(TREATMENT_SOC_PATH.read_text(encoding="utf-8"))


def eval_symptom_routes() -> dict:
    from services.seed_loader import canonicalize_seed_name, match_seed_in_query

    if not SYMPTOM_ROUTES_PATH.exists():
        return {"total": 0, "passed": 0, "error": "symptom_diagnosis_routes.json missing"}
    data = json.loads(SYMPTOM_ROUTES_PATH.read_text(encoding="utf-8"))
    cases = list(data.get("cases") or [])
    passed = 0
    results: list[dict[str, Any]] = []
    for case in cases:
        reasons: list[str] = []
        route = classify_query(case["query"], None)
        if route != case.get("expected_route"):
            reasons.append(f"route expected {case.get('expected_route')}, got {route}")
        matched = match_seed_in_query(case["query"]) or ""
        resolved = canonicalize_seed_name(matched) if matched else ""
        expected = case.get("expected_disease", "")
        if expected and resolved.lower() != expected.lower():
            reasons.append(f"disease expected {expected!r}, got {resolved!r}")
        ok = not reasons
        if ok:
            passed += 1
        results.append({"id": case.get("id"), "query": case["query"], "pass": ok, "reasons": reasons})
    return {"total": len(cases), "passed": passed, "results": results}


def eval_clinical_rubric_live() -> dict:
    if not CLINICAL_RUBRIC_PATH.exists():
        return {"total": 0, "passed": 0, "error": "clinical_answer_rubric.json missing"}
    from services.orchestrator import run_pipeline

    data = json.loads(CLINICAL_RUBRIC_PATH.read_text(encoding="utf-8"))
    cases = list(data.get("live_cases") or [])
    passed = 0
    results: list[dict[str, Any]] = []
    for case in cases:
        reasons: list[str] = []
        out = run_pipeline(case["query"])
        if out.get("query_route") != case.get("expected_route"):
            reasons.append(
                f"route expected {case.get('expected_route')}, got {out.get('query_route')}"
            )
        if case.get("expected_synthesis_mode") and out.get("synthesis_mode") != case.get(
            "expected_synthesis_mode"
        ):
            reasons.append(
                f"synthesis_mode expected {case.get('expected_synthesis_mode')}, "
                f"got {out.get('synthesis_mode')}"
            )
        answer = out.get("answer") or ""
        missing = _answer_has_sections(answer, case.get("required_sections") or [])
        if missing:
            reasons.append(f"missing sections: {missing}")
        forbidden = _forbidden_phrase_violations(
            answer, case.get("forbidden_unless_cited") or []
        )
        if forbidden:
            reasons.append(f"forbidden phrases: {forbidden}")
        ok = not reasons
        if ok:
            passed += 1
        results.append({"id": case.get("id"), "pass": ok, "reasons": reasons})
    return {"total": len(cases), "passed": passed, "results": results, "live": True}


def eval_treatment_soc(*, live: bool = False) -> dict:
    from services.seed_loader import canonicalize_seed_name, load_seed_diseases, match_seed_in_query

    spec = load_treatment_soc_spec()
    routing_cases: list[dict[str, Any]] = list(spec.get("routing_extra") or [])
    for entry in load_seed_diseases():
        name = str(entry.get("canonical_name", "")).strip()
        if not name:
            continue
        routing_cases.append(
            {
                "id": f"SOC_ROUTE_{name[:12].replace(' ', '_')}",
                "query": f"What are the treatment options for {name}?",
                "expected_route": "needs_treatment_soc",
                "expected_disease": name,
            }
        )

    passed = 0
    results: list[dict[str, Any]] = []
    for case in routing_cases:
        reasons: list[str] = []
        route = classify_query(case["query"], None)
        if route != case.get("expected_route"):
            reasons.append(f"route expected {case.get('expected_route')}, got {route}")
        matched = match_seed_in_query(case["query"]) or ""
        resolved = canonicalize_seed_name(matched) if matched else ""
        expected = case.get("expected_disease", "")
        if expected and resolved.lower() != expected.lower():
            reasons.append(f"disease expected {expected!r}, got {resolved!r}")
        ok = not reasons
        if ok:
            passed += 1
        results.append(
            {
                "id": case.get("id"),
                "query": case["query"],
                "pass": ok,
                "reasons": reasons,
                "tier": "routing",
            }
        )

    live_cases = spec.get("live_cases") or []
    live_passed = 0
    live_results: list[dict[str, Any]] = []
    if live and live_cases:
        from services.orchestrator import run_pipeline

        for case in live_cases:
            reasons: list[str] = []
            out = run_pipeline(case["query"])
            if out.get("synthesis_mode") != case.get("expected_synthesis_mode"):
                reasons.append(
                    f"synthesis_mode expected {case.get('expected_synthesis_mode')}, "
                    f"got {out.get('synthesis_mode')}"
                )
            if out.get("query_route") != "needs_treatment_soc":
                reasons.append(f"query_route expected needs_treatment_soc, got {out.get('query_route')}")
            answer = out.get("answer") or ""
            missing_secs = _answer_has_sections(answer, case.get("required_sections") or [])
            if missing_secs:
                reasons.append(f"missing sections: {missing_secs}")
            forbidden = _forbidden_phrase_violations(
                answer, case.get("forbidden_unless_cited") or []
            )
            if forbidden:
                reasons.append(f"forbidden phrases: {forbidden}")
            ok = not reasons
            if ok:
                live_passed += 1
            live_results.append(
                {
                    "id": case.get("id"),
                    "query": case["query"],
                    "pass": ok,
                    "reasons": reasons,
                    "tier": "live",
                }
            )

    total = len(results) + (len(live_results) if live else 0)
    total_passed = passed + (live_passed if live else 0)
    return {
        "total": total,
        "passed": total_passed,
        "routing_total": len(results),
        "routing_passed": passed,
        "live": live,
        "live_total": len(live_results) if live else 0,
        "live_passed": live_passed if live else 0,
        "results": results + live_results,
    }


def eval_faithfulness(*, live: bool = False) -> dict:
    from services.query_router import classify_query
    from services.seed_loader import canonicalize_seed_name, match_seed_in_query

    cases = load_faithfulness_cases()
    if not cases:
        return {"total": 0, "passed": 0, "error": "faithfulness_25.json missing"}

    passed = 0
    results: list[dict[str, Any]] = []
    for case in cases:
        reasons: list[str] = []
        route = classify_query(case["query"], None)
        if route != case.get("expected_route"):
            reasons.append(f"route expected {case.get('expected_route')}, got {route}")

        matched = match_seed_in_query(case["query"]) or ""
        resolved = canonicalize_seed_name(matched) if matched else ""
        expected = case.get("expected_disease", "")
        if expected and resolved.lower() != expected.lower():
            reasons.append(f"disease expected {expected!r}, got {resolved!r}")

        citation_ok = True
        forbidden_hits: list[str] = []
        if live:
            from services.orchestrator import run_pipeline

            out = run_pipeline(case["query"])
            answer = out.get("answer") or ""
            citation_ok = "[CHUNK:" in answer
            if not citation_ok and out.get("llm_error") != "crag_abstain":
                reasons.append("answer missing [CHUNK:...] citations")
            forbidden_hits = _forbidden_phrase_violations(
                answer, case.get("forbidden_unless_cited") or []
            )
            if forbidden_hits:
                reasons.append(f"forbidden uncited phrases: {forbidden_hits}")

        ok = not reasons
        if ok:
            passed += 1
        results.append(
            {
                "id": case.get("id"),
                "query": case["query"],
                "pass": ok,
                "reasons": reasons,
                "forbidden_hits": forbidden_hits,
                "live": live,
            }
        )
    return {"total": len(cases), "passed": passed, "results": results, "live": live}


def eval_citation_guard() -> dict:
    """Unit test citation guard with synthetic data."""
    synthesis = "Wilson disease is treated with chelation [CHUNK:wilson_disease] and diet [CHUNK:fake_id]."
    retrieved = {"wilson_disease"}
    unverifiable = verify_citations(synthesis, retrieved)
    return {
        "cited": extract_cited_ids(synthesis),
        "unverifiable": unverifiable,
        "pass": unverifiable == ["fake_id"],
    }


def _run_retrieval_state(item: dict) -> dict[str, Any]:
    from services.orchestrator import _parse_query, _retrieve, _route_query
    from services.seed_loader import is_seed_disease

    state: dict[str, Any] = {
        "query": item["query"],
        "disease_filter": item.get("disease_filter"),
        "skip_llm": True,
    }
    state = _route_query(state)
    state = _parse_query(state)
    state = _retrieve(state)

    chroma = len(state.get("chroma_sources") or [])
    qdrant = len(state.get("qdrant_sources") or [])
    pubmed = len(state.get("pubmed_sources") or [])
    total = chroma + qdrant + pubmed

    return {
        "route": state.get("query_route"),
        "disease_name": state.get("disease_name", ""),
        "is_seed_disease": is_seed_disease(state.get("disease_name", "")),
        "catalog_tier": state.get("catalog_tier", "unknown"),
        "orpha_code": state.get("orpha_code", ""),
        "chroma_hits": chroma,
        "qdrant_hits": qdrant,
        "pubmed_hits": pubmed,
        "total_sources": total,
        "retrieval_iterations": state.get("retrieval_iterations", 0),
    }


def _check_retrieval_item(item: dict, retrieval: dict[str, Any]) -> tuple[bool, list[str]]:
    assertions = item.get("assertions", {})
    reasons: list[str] = []

    expected_route = item.get("expected_route", "")
    if retrieval["route"] != expected_route:
        reasons.append(f"route: expected {expected_route}, got {retrieval['route']}")

    expected_disease = item.get("expected_disease", "")
    if expected_disease and not _diseases_match(retrieval["disease_name"], expected_disease):
        reasons.append(
            f"disease: expected {expected_disease!r}, got {retrieval['disease_name']!r}"
        )

    if assertions.get("must_resolve_seed") and not retrieval["is_seed_disease"]:
        reasons.append("disease not recognized as seed disease")

    if assertions.get("must_resolve_catalog"):
        tier = retrieval.get("catalog_tier", "unknown")
        if tier not in ("featured", "catalog") or not retrieval.get("disease_name"):
            reasons.append(f"catalog resolve failed (tier={tier!r})")

    if assertions.get("must_be_non_featured") and retrieval.get("catalog_tier") != "catalog":
        reasons.append(
            f"expected non-featured catalog tier, got {retrieval.get('catalog_tier')!r}"
        )

    min_qdrant = assertions.get("min_qdrant_sources", 0)
    if retrieval["qdrant_hits"] < min_qdrant:
        reasons.append(f"qdrant_hits {retrieval['qdrant_hits']} < {min_qdrant}")

    min_total = assertions.get("min_total_sources", 1)
    if retrieval["total_sources"] < min_total:
        reasons.append(f"total_sources {retrieval['total_sources']} < {min_total}")

    if item.get("category") == "clinical_trials":
        from services.trials_service import get_trials_for_disease

        trials_result = get_trials_for_disease(item.get("expected_disease") or item["query"])
        count = trials_result.get("count", len(trials_result.get("trials", [])))
        min_trials = assertions.get("min_trials_count")
        if min_trials is not None and count < min_trials:
            reasons.append(f"trials count {count} < {min_trials}")

    return len(reasons) == 0, reasons


def eval_seed_retrieval(queries: list[dict]) -> dict:
    results = []
    passed = 0
    for item in queries:
        entry: dict[str, Any] = {"id": item["id"], "category": item.get("category")}
        try:
            retrieval = _run_retrieval_state(item)
            ok, reasons = _check_retrieval_item(item, retrieval)
            entry.update(retrieval)
            entry["pass"] = ok
            if reasons:
                entry["reasons"] = reasons
            if ok:
                passed += 1
        except Exception as exc:
            entry["pass"] = False
            entry["error"] = str(exc)
        results.append(entry)
    return {"total": len(queries), "passed": passed, "results": results}


def select_live_sample(items: list[dict], n: int) -> list[dict]:
    if n <= 0 or n >= len(items):
        return list(items)

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_cat[item.get("category", "other")].append(item)

    selected: list[dict] = []
    categories = sorted(by_cat.keys())
    round_idx = 0
    while len(selected) < n and round_idx < n * max(len(categories), 1) * 3:
        cat = categories[round_idx % len(categories)]
        pool = by_cat[cat]
        candidate = pool[(round_idx // len(categories)) % len(pool)]
        if candidate not in selected:
            selected.append(candidate)
        round_idx += 1
    return selected[:n]


def _check_live_item(item: dict, result: dict[str, Any]) -> tuple[bool, list[str]]:
    assertions = item.get("assertions", {})
    reasons: list[str] = []
    answer = result.get("answer", "")

    for phrase in assertions.get("must_contain", []):
        if phrase.lower() not in answer.lower():
            reasons.append(f"missing phrase: {phrase!r}")

    for phrase in assertions.get("must_not_contain", []):
        if phrase.lower() in answer.lower():
            reasons.append(f"forbidden phrase present: {phrase!r}")

    max_rate = assertions.get("max_hallucination_rate", 0.05)
    rate = float(result.get("hallucination_rate", 0.0) or 0.0)
    if rate > max_rate:
        reasons.append(f"hallucination_rate {rate} > {max_rate}")

    expect_ev = assertions.get("expect_evidence_verification_ran")
    if expect_ev is True and result.get("evidence_verification_skipped"):
        reasons.append("Evidence verification was skipped but expected to run")
    if expect_ev is False and not result.get("evidence_verification_skipped"):
        reasons.append("Evidence verification ran but expected skip")

    if assertions.get("must_resolve_seed") and not result.get("is_seed_disease"):
        reasons.append("not recognized as seed disease")

    expected_disease = item.get("expected_disease", "")
    resolved = result.get("disease_name", "")
    if expected_disease and resolved and not _diseases_match(resolved, expected_disease):
        reasons.append(f"disease: expected {expected_disease!r}, got {resolved!r}")

    chunk_ids = {c.get("chunk_id", "") for c in result.get("sources", [])}
    unverifiable = verify_citations(answer, chunk_ids)
    if unverifiable and expect_ev is True:
        reasons.append(f"unverifiable citations: {unverifiable}")

    return len(reasons) == 0, reasons


def eval_seed_live(queries: list[dict]) -> dict:
    from services.orchestrator import run_pipeline

    results = []
    passed = 0
    for item in queries:
        entry: dict[str, Any] = {"id": item["id"], "category": item.get("category")}
        try:
            result = run_pipeline(query=item["query"], disease_filter=item.get("disease_filter"))
            ok, reasons = _check_live_item(item, result)
            entry.update(
                {
                    "route": result.get("query_route"),
                    "status": result.get("status"),
                    "disease_name": result.get("disease_name"),
                    "qdrant_hits": len(result.get("qdrant_sources") or []),
                    "pubmed_hits": len(result.get("pubmed_sources") or []),
                    "hallucination_rate": result.get("hallucination_rate", 0.0),
                    "evidence_verification_skipped": result.get(
                        "evidence_verification_skipped"
                    ),
                    "pass": ok,
                }
            )
            if reasons:
                entry["reasons"] = reasons
            if ok:
                passed += 1
        except Exception as exc:
            entry["pass"] = False
            entry["error"] = str(exc)
        results.append(entry)
    return {"total": len(queries), "passed": passed, "results": results}


def eval_live_pipeline() -> dict:
    return eval_seed_live(load_golden_queries())


def _infra_result(
    check: dict,
    *,
    status: str,
    pass_: bool,
    detail: str = "",
    skipped: bool = False,
) -> dict:
    return {
        "id": check["id"],
        "component": check.get("component"),
        "expected_status": check.get("expected_status"),
        "actual_status": status,
        "pass": pass_,
        "skipped": skipped,
        "detail": detail,
    }


def eval_infra(*, with_workers: bool = False) -> dict:
    results = []
    passed = 0
    skipped_expected = 0
    failed = 0

    for check in load_infra_checks():
        expected = check.get("expected_status", "pass")
        method = check.get("test_method", "")
        entry: dict[str, Any] = {"id": check["id"]}

        try:
            if method == "redis_store_ping":
                from db.redis_client import RedisStore

                ok = RedisStore().ping()
                detail = "ping ok" if ok else "ping failed"

            elif method == "redis_watchlist_roundtrip":
                from db.redis_client import RedisStore

                store = RedisStore()
                test_email = "eval-test@example.com"
                disease = "Fabry disease"
                store.add_to_watchlist(disease, test_email)
                emails = store.get_watchlist_emails(disease)
                ok = test_email in emails
                detail = f"emails={emails}"

            elif method == "redis_html_cache_roundtrip":
                from db.redis_client import RedisStore

                store = RedisStore()
                url = "https://eval.example.com/test-page"
                html = "<html><body>eval</body></html>"
                store.cache_html(url, html, ttl_seconds=60)
                cached = store.get_cached_html(url)
                ok = cached == html
                detail = "round-trip ok" if ok else "cache miss"

            elif method == "redis_digest_roundtrip":
                from db.redis_client import RedisStore

                store = RedisStore()
                disease = "eval-digest-test"
                payload = {"summary": "eval digest content"}
                store.store_digest(disease, payload)
                got = store.get_digest(disease)
                ok = bool(got and got.get("summary") == payload["summary"])
                detail = "digest stored" if ok else "digest missing"

            elif method == "redis_queue_depth":
                from db.redis_client import RedisStore

                depth = RedisStore().queue_depth()
                ok = isinstance(depth, int) and depth >= 0
                detail = f"queue_depth={depth}"

            elif method == "celery_ingest_task":
                if not with_workers:
                    results.append(
                        _infra_result(
                            check,
                            status="skip_unless_workers",
                            pass_=True,
                            detail="skipped — pass --with-workers to enqueue task",
                            skipped=True,
                        )
                    )
                    skipped_expected += 1
                    continue
                from scheduler.cron_jobs import celery_app, ping_task

                inspector = celery_app.control.inspect(timeout=5.0)
                worker_ping = inspector.ping()
                if not worker_ping:
                    ok = False
                    detail = "no Celery workers online — run scripts/start_workers.ps1"
                else:
                    async_result = ping_task.apply_async()
                    payload = async_result.get(timeout=30)
                    ok = payload.get("status") == "ok"
                    detail = f"workers={len(worker_ping)} ping={payload}"

            elif method == "api_status_fields":
                from tools.disease_store import get_document_count

                from services.seed_loader import load_seed_diseases

                chroma_count = get_document_count()
                q_ok, q_count = False, 0
                try:
                    from db.qdrant_client import QdrantStore

                    q_ok = True
                    q_count = QdrantStore().count()
                except Exception:
                    pass
                seed_count = len(load_seed_diseases())
                ok = chroma_count > 0 and seed_count == 25
                detail = f"chroma={chroma_count} qdrant={q_count} seeds={seed_count}"

            elif method == "api_seed_diseases_count":
                from services.seed_loader import load_seed_diseases

                count = len(load_seed_diseases())
                expected_count = check.get("expected_count", 25)
                ok = count == expected_count
                detail = f"count={count}"

            elif method == "api_trials_fabry":
                from services.trials_service import get_trials_for_disease

                disease = check.get("disease", "Fabry disease")
                result = get_trials_for_disease(disease)
                count = result.get("count", len(result.get("trials", [])))
                min_trials = check.get("min_trials", 1)
                ok = result.get("is_seed_disease") and count >= min_trials
                detail = f"count={count} is_seed={result.get('is_seed_disease')}"

            elif method == "api_trials_unknown":
                from services.trials_service import get_trials_for_disease

                disease = check.get("disease", "xyzzynonexistent disease")
                result = get_trials_for_disease(disease)
                ok = len(result.get("trials", [])) == 0
                detail = result.get("message", "")

            elif method == "postgres_trials_fabry":
                from db.postgres_client import PostgresStore

                disease = check.get("disease", "Fabry disease")
                min_trials = check.get("min_trials", 1)
                store = PostgresStore()
                if not store.ping():
                    ok = False
                    detail = "postgres not connected (set POSTGRES_URL and run backfill)"
                else:
                    trials = store.get_trials_for_disease(disease)
                    count = len(trials)
                    ok = count >= min_trials
                    detail = f"postgres trials count={count}"

            elif method == "postgres_seed_count":
                from db.postgres_client import PostgresStore

                expected_count = check.get("expected_count", 25)
                store = PostgresStore()
                if not store.ping():
                    ok = False
                    detail = "postgres not connected"
                else:
                    count = store.count_seed_diseases()
                    ok = count == expected_count
                    detail = f"seed_diseases count={count} expected={expected_count}"

            elif method == "postgres_graph_node_count":
                from db.postgres_client import PostgresStore

                min_nodes = check.get("min_nodes", 25)
                store = PostgresStore()
                if not store.ping():
                    ok = False
                    detail = "postgres not connected"
                else:
                    count = store.count_graph_nodes()
                    ok = count >= min_nodes
                    detail = f"entity_nodes count={count} min={min_nodes}"

            elif method == "html_archive_service":
                from db.postgres_client import PostgresStore

                archive_path = Path("data") / "html_archive"
                archive_path.mkdir(parents=True, exist_ok=True)
                file_count = sum(1 for _ in archive_path.glob("*.html"))
                pg_count = 0
                store = PostgresStore()
                if store.ping():
                    pg_count = store.count_html_fetches()
                detail = f"html_files={file_count} pg_html_fetches={pg_count}"
                if file_count == 0 and pg_count == 0:
                    try:
                        from services.scrape_service import fetch_static_page

                        fetch_static_page("https://example.com/", use_cache=False)
                        file_count = sum(1 for _ in archive_path.glob("*.html"))
                        if store.ping():
                            pg_count = store.count_html_fetches()
                        detail = f"html_files={file_count} pg_html_fetches={pg_count} (test_fetch)"
                    except Exception as exc:
                        detail = f"test_fetch_failed={exc}"
                ok = file_count > 0 or pg_count > 0

            elif method == "postgres_client":
                from db.postgres_client import PostgresStore

                store = PostgresStore()
                ok = store.ping()
                detail = "postgres ping ok" if ok else "postgres not connected"

            elif method == "s3_html_archive":
                archive_path = Path("data") / "html_archive"
                ok = archive_path.exists() and any(archive_path.glob("*.html"))
                detail = f"html archive files={sum(1 for _ in archive_path.glob('*.html')) if archive_path.exists() else 0}"

            elif method == "scraper_agent_seed":
                from agents.scraper_agent import ScraperAgent

                disease = check.get("disease", "Fabry disease")
                min_chunks = check.get("min_chunks", 1)
                state = ScraperAgent().run({"disease_name": disease, "query": f"What is {disease}?"})
                count = len(state.get("scraped_chunks") or [])
                ok = not state.get("scraper_skipped") and count >= min_chunks
                detail = f"scraped_chunks={count} skipped={state.get('scraper_skipped')}"

            elif method == "research_agent_seed":
                from agents.research_agent import ResearchAgent

                disease = check.get("disease", "Fabry disease")
                min_docs = check.get("min_docs", 1)
                state = ResearchAgent().run(
                    {
                        "disease_name": disease,
                        "query": f"Latest treatment research for {disease}",
                        "query_route": "needs_literature_retrieval",
                        "query_intent": "treatment",
                    }
                )
                count = len(state.get("research_docs") or [])
                ok = not state.get("research_skipped") and count >= min_docs
                detail = (
                    f"docs={count} qdrant={len(state.get('qdrant_sources') or [])} "
                    f"pubmed={len(state.get('pubmed_sources') or [])}"
                )

            elif method == "scraper_agent_noop":
                from agents.scraper_agent import ScraperAgent

                state = ScraperAgent().run({"disease_name": "Fabry disease"})
                ok = len(state.get("scraped_chunks") or []) >= 1
                detail = "legacy alias — use scraper_agent_seed"

            elif method == "research_agent_delegates":
                from agents.research_agent import ResearchAgent

                agent = ResearchAgent()
                state = agent.run(
                    {
                        "query": "Wilson disease treatment",
                        "disease_name": "Wilson disease",
                        "query_route": "needs_literature_retrieval",
                        "retrieved_chunks": [],
                        "chunk_map": {},
                    }
                )
                ok = len(state.get("research_docs") or []) >= 1
                detail = "legacy alias — use research_agent_seed"

            elif method == "monitor_agent_deprecated":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    from agents.monitor_agent import MonitorAgent

                    agent = MonitorAgent()
                    state = agent.run({"disease_name": "Fabry disease"})
                ok = state.get("alerts") == []
                detail = "deprecated run() no-op; digest via Celery"

            elif method == "langfuse_configured":
                from observability.langfuse_client import is_tracing_enabled

                if not is_tracing_enabled():
                    results.append(
                        _infra_result(
                            check,
                            status="skip_unless_configured",
                            pass_=True,
                            detail="Langfuse keys not set — observability optional",
                            skipped=True,
                        )
                    )
                    skipped_expected += 1
                    continue
                from observability import QueryTrace

                trace = QueryTrace.start(name="eval_probe", input_data={"probe": True})
                ok = bool(trace.trace_id)
                trace.finish(output={"ok": ok})
                detail = f"trace_id={trace.trace_id}"

            else:
                ok = False
                detail = f"unknown test_method: {method}"

            is_expected_skip = expected in SKIP_STATUSES and ok
            status = expected if is_expected_skip else ("pass" if ok else "fail")
            results.append(
                _infra_result(
                    check,
                    status=status,
                    pass_=ok,
                    detail=detail,
                    skipped=is_expected_skip,
                )
            )
            if is_expected_skip:
                skipped_expected += 1
            elif ok:
                passed += 1
            else:
                failed += 1

        except Exception as exc:
            results.append(
                _infra_result(check, status="error", pass_=False, detail=str(exc))
            )
            failed += 1

    return {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "skipped_expected": skipped_expected,
        "results": results,
    }


def _format_summary(part: dict | None, label: str) -> str:
    if not part:
        return ""
    return f"{label}: {part['passed']}/{part['total']}"


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Report written to %s", path)


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run RareDiseaseInsight eval harness")
    parser.add_argument("--live", action="store_true", help="Run full pipeline eval (slow, needs API keys)")
    parser.add_argument("--seed-50", action="store_true", help="Use 50-question seed prototype eval set")
    parser.add_argument(
        "--orphanet-catalog",
        action="store_true",
        help="Run stratified retrieval eval on non-featured catalog diseases (9 cases)",
    )
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="Run retrieval-tier eval (routing + disease resolution + sources, no LLM)",
    )
    parser.add_argument(
        "--live-sample",
        type=int,
        default=0,
        metavar="N",
        help="Run live LLM eval on N stratified sample questions from seed set",
    )
    parser.add_argument("--infra", action="store_true", help="Run infrastructure component checks")
    parser.add_argument(
        "--trial-eligibility",
        action="store_true",
        help="Run ClinicalAgent v2 trial eligibility eval cases",
    )
    parser.add_argument(
        "--agent-benchmarks",
        action="store_true",
        help="Run per-agent latency/quality benchmarks (Research, Clinical, QA, pipeline)",
    )
    parser.add_argument(
        "--faithfulness",
        action="store_true",
        help="Run 25-seed faithfulness routing/disease checks (add --faithfulness-live for full pipeline)",
    )
    parser.add_argument(
        "--faithfulness-live",
        action="store_true",
        help="With --faithfulness, run full pipeline and check citations/forbidden claims",
    )
    parser.add_argument(
        "--treatment-soc",
        action="store_true",
        help="Run standard-of-care routing checks (25 seeds + literature split case)",
    )
    parser.add_argument(
        "--treatment-soc-live",
        action="store_true",
        help="With --treatment-soc, run live pipeline rubric on anchor diseases (slow)",
    )
    parser.add_argument(
        "--symptom-routes",
        action="store_true",
        help="Run symptom/diagnosis/definitional routing regression cases",
    )
    parser.add_argument(
        "--symptom-live",
        action="store_true",
        help="Run live Wilson symptom rubric (slow; requires LLM)",
    )
    parser.add_argument(
        "--with-workers",
        action="store_true",
        help="Include Celery task enqueue test (requires running worker)",
    )
    parser.add_argument(
        "--report",
        type=str,
        default="",
        help="Write JSON report to path (default: data/validation/seed_eval_report.json when --seed-50)",
    )
    parser.add_argument(
        "--jev-judge",
        action="store_true",
        help="Score provided answers with Jev (requires JEV_ENABLED and JEV_API_KEY)",
    )
    parser.add_argument(
        "--guardrails",
        action="store_true",
        help="Run input_guard and guardrail edge pytest modules",
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "qdrant_points_at_run": qdrant_points_at_run(),
        "embed_prerequisite": warn_embed_prerequisite(),
        "summary": {},
        "failures": [],
        "skipped_expected": [],
    }

    exit_code = 0
    seed_mode = args.seed_50 or args.retrieval or args.live_sample > 0 or (
        args.live and SEED_EVAL_PATH.exists()
    )

    if seed_mode:
        seed_queries = load_seed_queries()
        logger.info("Loaded %d seed eval questions", len(seed_queries))

    # Default legacy behavior when no seed flags
    crag_bounds = eval_crag_abstain_bounds()
    report["crag_abstain_bounds"] = crag_bounds
    if crag_bounds["passed"] != crag_bounds["total"]:
        exit_code = 1

    if args.faithfulness:
        faith = eval_faithfulness(live=args.faithfulness_live)
        report["faithfulness"] = faith
        report["summary"]["faithfulness"] = f"{faith['passed']}/{faith['total']}"
        print("\n=== Faithfulness (25 seeds) ===")
        print(f"Faithfulness: {faith['passed']}/{faith['total']} passed (live={faith.get('live')})")
        if faith.get("passed", 0) != faith.get("total", 0):
            exit_code = 1
            for r in faith.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "faithfulness", **r})

    if args.treatment_soc:
        soc = eval_treatment_soc(live=args.treatment_soc_live)
        report["treatment_soc"] = soc
        report["summary"]["treatment_soc"] = f"{soc['passed']}/{soc['total']}"
        print("\n=== Treatment SOC ===")
        print(
            f"Routing: {soc.get('routing_passed')}/{soc.get('routing_total')} | "
            f"Live: {soc.get('live_passed')}/{soc.get('live_total')} (live={soc.get('live')})"
        )
        if soc.get("passed", 0) != soc.get("total", 0):
            exit_code = 1
            for r in soc.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "treatment_soc", **r})

    if args.symptom_routes:
        sr = eval_symptom_routes()
        report["symptom_routes"] = sr
        report["summary"]["symptom_routes"] = f"{sr['passed']}/{sr['total']}"
        print("\n=== Symptom / diagnosis routes ===")
        print(f"Passed: {sr['passed']}/{sr['total']}")
        if sr.get("passed", 0) != sr.get("total", 0):
            exit_code = 1
            for r in sr.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "symptom_routes", **r})

    if args.symptom_live:
        rub = eval_clinical_rubric_live()
        report["clinical_rubric"] = rub
        report["summary"]["clinical_rubric"] = f"{rub['passed']}/{rub['total']}"
        print("\n=== Clinical answer rubric (live) ===")
        print(f"Passed: {rub['passed']}/{rub['total']}")
        if rub.get("passed", 0) != rub.get("total", 0):
            exit_code = 1
            for r in rub.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "clinical_rubric", **r})

    if (
        not args.seed_50
        and not args.retrieval
        and not args.infra
        and args.live_sample == 0
        and not args.trial_eligibility
        and not args.agent_benchmarks
        and not args.faithfulness
        and not args.treatment_soc
        and not args.symptom_routes
        and not args.symptom_live
        and not args.orphanet_catalog
    ):
        graph_queries = load_graph_eval_queries()
        routing_queries = load_golden_queries() + graph_queries
        routing = eval_routing(routing_queries)
        citation = eval_citation_guard()
        print("=== Routing Eval (golden) ===")
        print(json.dumps(routing, indent=2))
        print(f"Routing: {routing['passed']}/{routing['total']} passed")
        print("\n=== Citation Guard Unit Test ===")
        print(json.dumps(citation, indent=2))
        print(f"Citation guard: {'PASS' if citation['pass'] else 'FAIL'}")
        if not citation["pass"]:
            exit_code = 1
        if args.live:
            live = eval_live_pipeline()
            print("\n=== Live Pipeline Eval (golden) ===")
            print(json.dumps(live, indent=2))
            print(f"Live pipeline: {live['passed']}/{live['total']} passed")
            if live["passed"] != live["total"]:
                exit_code = 1
        return exit_code

    if args.seed_50 or args.retrieval:
        routing = eval_routing(seed_queries + load_graph_eval_queries())
        report["routing"] = routing
        report["summary"]["routing"] = f"{routing['passed']}/{routing['total']}"
        print("=== Seed Routing Eval ===")
        print(f"Routing: {routing['passed']}/{routing['total']} passed")
        if routing["passed"] != routing["total"]:
            exit_code = 1
            for r in routing["results"]:
                if not r.get("pass"):
                    report["failures"].append({"tier": "routing", **r})

    if args.retrieval:
        retrieval = eval_seed_retrieval(seed_queries)
        report["retrieval"] = retrieval
        report["summary"]["retrieval"] = f"{retrieval['passed']}/{retrieval['total']}"
        print("\n=== Seed Retrieval Eval (no LLM) ===")
        print(f"Retrieval: {retrieval['passed']}/{retrieval['total']} passed")
        if retrieval["passed"] != retrieval["total"]:
            exit_code = 1
            for r in retrieval["results"]:
                if not r.get("pass"):
                    report["failures"].append({"tier": "retrieval", **r})

    if args.orphanet_catalog and args.retrieval:
        catalog_queries = load_orphanet_catalog_queries()
        if not catalog_queries:
            logger.warning("No orphanet catalog eval questions at %s", ORPHANET_CATALOG_EVAL_PATH)
        else:
            catalog_retrieval = eval_seed_retrieval(catalog_queries)
            report["orphanet_catalog_retrieval"] = catalog_retrieval
            report["summary"]["orphanet_catalog_retrieval"] = (
                f"{catalog_retrieval['passed']}/{catalog_retrieval['total']}"
            )
            print("\n=== Orphanet catalog retrieval (non-featured) ===")
            print(
                f"Catalog retrieval: {catalog_retrieval['passed']}/{catalog_retrieval['total']} passed"
            )
            if catalog_retrieval["passed"] != catalog_retrieval["total"]:
                exit_code = 1
                for r in catalog_retrieval["results"]:
                    if not r.get("pass"):
                        report["failures"].append({"tier": "orphanet_catalog_retrieval", **r})

    live_queries: list[dict] | None = None
    if args.live and args.seed_50:
        live_queries = seed_queries
    elif args.live_sample > 0:
        live_queries = select_live_sample(seed_queries, args.live_sample)

    if live_queries:
        live = eval_seed_live(live_queries)
        label = "live" if args.live and args.seed_50 else "live_sample"
        report[label] = live
        report["summary"][label] = f"{live['passed']}/{live['total']}"
        print(f"\n=== Seed Live Eval ({label}) ===")
        print(f"Live: {live['passed']}/{live['total']} passed")
        if live["passed"] != live["total"]:
            exit_code = 1
            for r in live["results"]:
                if not r.get("pass"):
                    report["failures"].append({"tier": label, **r})

    if args.trial_eligibility:
        trial_eval = eval_trial_eligibility()
        report["trial_eligibility"] = trial_eval
        report["summary"]["trial_eligibility"] = (
            f"{trial_eval['passed']}/{trial_eval['total']}"
        )
        print("\n=== Trial Eligibility Eval ===")
        print(f"Trial eligibility: {trial_eval['passed']}/{trial_eval['total']} passed")
        if trial_eval.get("passed", 0) != trial_eval.get("total", 0):
            exit_code = 1
            for r in trial_eval.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "trial_eligibility", **r})

    if args.agent_benchmarks:
        import os
        import sys

        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        os.environ.setdefault("INTENT_PLANNER_ENABLED", "false")
        os.environ.setdefault("ELIGIBILITY_LLM_PARSE", "false")

        from scripts.run_agent_benchmarks import run_benchmark_suite

        bench_report = run_benchmark_suite(
            report_path=Path("data/validation/agent_benchmark_report.json"),
        )
        report["agent_benchmarks"] = bench_report
        report["summary"]["agent_benchmarks"] = (
            f"{bench_report['passed']}/{bench_report['total']}"
        )
        print("\n=== Agent Benchmarks ===")
        print(f"Agent benchmarks: {bench_report['passed']}/{bench_report['total']} passed")
        print(json.dumps(bench_report["summary"], indent=2))
        if not bench_report.get("overall_pass"):
            exit_code = 1
            for r in bench_report.get("results", []):
                if not r.get("pass"):
                    report["failures"].append({"tier": "agent_benchmarks", **r})

    if args.infra:
        infra = eval_infra(with_workers=args.with_workers)
        report["infra"] = infra
        report["summary"]["infra"] = (
            f"{infra['passed']} pass, {infra['skipped_expected']} skip, {infra['failed']} fail"
        )
        print("\n=== Infra Component Eval ===")
        print(json.dumps(infra, indent=2))
        if infra["failed"] > 0:
            exit_code = 1
            for r in infra["results"]:
                if not r.get("pass") and not r.get("skipped"):
                    report["failures"].append({"tier": "infra", **r})
        for r in infra["results"]:
            if r.get("skipped"):
                report["skipped_expected"].append(r)

    if args.guardrails:
        import subprocess
        import sys

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "eval/test_input_guard.py",
                "eval/test_guardrail_edges.py",
                "-q",
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
        )
        report["guardrails_pytest"] = {
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-4000:] if proc.stdout else "",
            "stderr": proc.stderr[-2000:] if proc.stderr else "",
        }
        print("\n=== Guardrails pytest ===")
        print(proc.stdout or proc.stderr)
        if proc.returncode != 0:
            exit_code = 1
            report["failures"].append({"tier": "guardrails", "pass": False})

    if args.jev_judge:
        from eval.jev_judge_eval import run_jev_judge_batch

        judge_cases = [
            {
                "question": row.get("question") or row.get("query") or "",
                "answer": row.get("reference_answer") or row.get("answer") or "",
            }
            for row in (load_seed_queries() if seed_mode else load_golden_queries())
        ]
        judge_cases = [c for c in judge_cases if c["question"] and c["answer"]]
        jev_report = run_jev_judge_batch(judge_cases[:25])
        report["jev_judge"] = jev_report
        report["summary"]["jev_judge"] = str(len(jev_report))
        print("\n=== Jev-as-Judge (pilot) ===")
        print(f"Scored cases: {len(jev_report)}")

    citation = eval_citation_guard()
    report["citation_guard"] = citation
    if not citation["pass"]:
        exit_code = 1

    report_path = Path(args.report) if args.report else (
        DEFAULT_REPORT_PATH
        if args.seed_50 or args.retrieval or args.infra or args.agent_benchmarks or args.faithfulness
        else None
    )
    if report_path:
        write_report(report_path, report)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
