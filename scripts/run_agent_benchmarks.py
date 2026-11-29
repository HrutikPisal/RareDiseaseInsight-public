#!/usr/bin/env python
"""
Run per-agent benchmarks and compute performance rollups.

Usage:
  python scripts/run_agent_benchmarks.py
  python scripts/run_agent_benchmarks.py --store-redis
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BENCHMARK_PATH = ROOT / "eval" / "agent_benchmarks.json"
REPORT_PATH = ROOT / "data" / "validation" / "agent_benchmark_report.json"

os.environ.setdefault("INTENT_PLANNER_ENABLED", "false")
os.environ.setdefault("ELIGIBILITY_LLM_PARSE", "false")


def load_benchmarks() -> dict:
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def run_research_benchmarks(cases: list[dict]) -> list[dict]:
    from agents.research_agent import ResearchAgent

    agent = ResearchAgent()
    results = []
    for case in cases:
        t0 = time.perf_counter()
        state = {
            "disease_name": case["disease"],
            "query": case["query"],
            "query_route": case.get("route", "needs_literature_retrieval"),
            "research_mode": "corpus_only",
        }
        out = agent.run(state)
        elapsed = int((time.perf_counter() - t0) * 1000)
        docs = out.get("research_docs") or []
        assertions = case.get("assertions", {})
        reasons = []
        if len(docs) < int(assertions.get("min_merged_chunks", 0)):
            reasons.append(f"merged_chunks {len(docs)} < min")
        if elapsed > int(assertions.get("max_duration_ms", 999999)):
            reasons.append(f"duration {elapsed}ms > max")
        results.append(
            {
                "id": case["id"],
                "agent": "ResearchAgent",
                "pass": not reasons,
                "duration_ms": elapsed,
                "merged_count": len(docs),
                "reasons": reasons,
            }
        )
    return results


def run_clinical_benchmarks(cases: list[dict]) -> list[dict]:
    from agents.clinical_agent import ClinicalAgent

    agent = ClinicalAgent()
    results = []
    for case in cases:
        t0 = time.perf_counter()
        state = {
            "disease_name": case["disease"],
            "query": case["query"],
            "patient_context": case.get("patient_context") or {},
        }
        out = agent.run(state)
        elapsed = int((time.perf_counter() - t0) * 1000)
        trials = out.get("trial_matches") or []
        assertions = case.get("assertions", {})
        reasons = []
        if len(trials) < int(assertions.get("min_trials", 0)):
            reasons.append(f"trials {len(trials)} < min")
        if assertions.get("require_fit_fields") and trials:
            for field in ("match_score", "fit_label"):
                if field not in trials[0]:
                    reasons.append(f"missing {field}")
        if elapsed > int(assertions.get("max_duration_ms", 999999)):
            reasons.append(f"duration {elapsed}ms > max")
        results.append(
            {
                "id": case["id"],
                "agent": "ClinicalAgent",
                "pass": not reasons,
                "duration_ms": elapsed,
                "trial_count": len(trials),
                "reasons": reasons,
            }
        )
    return results


def run_qa_benchmarks(cases: list[dict]) -> list[dict]:
    from agents.evidence_verification_agent import EvidenceVerificationAgent

    agent = EvidenceVerificationAgent()
    results = []
    for case in cases:
        t0 = time.perf_counter()
        chunk_map = case.get("chunk_map") or {}
        state = {
            "query": "benchmark",
            "synthesis_output": case.get("synthesis", ""),
            "chunk_map": chunk_map,
            "research_docs": [{"chunk_id": k, "text": v} for k, v in chunk_map.items()],
        }
        out = agent.run(state)
        elapsed = int((time.perf_counter() - t0) * 1000)
        rate = float(out.get("hallucination_rate") or 0)
        assertions = case.get("assertions", {})
        reasons = []
        if rate > float(assertions.get("max_hallucination_rate", 1.0)):
            reasons.append(f"hallucination_rate {rate} > max")
        if elapsed > int(assertions.get("max_duration_ms", 999999)):
            reasons.append(f"duration {elapsed}ms > max")
        results.append(
            {
                "id": case["id"],
                "agent": "EvidenceVerificationAgent",
                "pass": not reasons,
                "duration_ms": elapsed,
                "hallucination_rate": rate,
                "reasons": reasons,
            }
        )
    return results


def run_pipeline_benchmarks(cases: list[dict]) -> list[dict]:
    from services.orchestrator import run_pipeline

    results = []
    for case in cases:
        t0 = time.perf_counter()
        out = run_pipeline(case["query"])
        elapsed = int((time.perf_counter() - t0) * 1000)
        assertions = case.get("assertions", {})
        reasons = []
        agents_run = {m.get("agent") for m in out.get("agent_metrics") or []}
        for expected in assertions.get("expect_agents") or []:
            if expected not in agents_run:
                reasons.append(f"missing agent {expected}")
        if float(out.get("hallucination_rate") or 0) > float(
            assertions.get("max_hallucination_rate", 1.0)
        ):
            reasons.append("hallucination_rate too high")
        if len(out.get("trial_matches") or []) < int(assertions.get("min_trial_matches", 0)):
            reasons.append("insufficient trial_matches")
        if elapsed > int(assertions.get("max_duration_ms", 999999)):
            reasons.append(f"duration {elapsed}ms > max")
        results.append(
            {
                "id": case["id"],
                "agent": "pipeline",
                "pass": not reasons,
                "duration_ms": elapsed,
                "agents_run": sorted(agents_run),
                "agent_metrics": out.get("agent_metrics"),
                "reasons": reasons,
            }
        )
    return results


def run_benchmark_suite(*, store_redis: bool = False, report_path: Path | None = None) -> dict:
    """Execute agent benchmarks and return the report dict."""
    spec = load_benchmarks()
    all_results: list[dict] = []
    all_results.extend(run_research_benchmarks(spec["agents"]["ResearchAgent"]))
    all_results.extend(run_clinical_benchmarks(spec["agents"]["ClinicalAgent"]))
    all_results.extend(run_qa_benchmarks(spec["agents"]["EvidenceVerificationAgent"]))
    all_results.extend(run_pipeline_benchmarks(spec.get("pipeline_samples") or []))

    from observability.agent_metrics import aggregate_benchmarks
    from config.agent_models import get_agent_model_config

    passed = sum(1 for r in all_results if r.get("pass"))
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_config": get_agent_model_config(),
        "summary": aggregate_benchmarks(
            [
                {
                    "agent": r["agent"],
                    "duration_ms": r["duration_ms"],
                    "success": r.get("pass"),
                    "skipped": False,
                    "metrics": {
                        k: v
                        for k, v in r.items()
                        if k not in ("id", "agent", "pass", "duration_ms", "reasons")
                    },
                }
                for r in all_results
            ]
        ),
        "results": all_results,
        "passed": passed,
        "total": len(all_results),
        "overall_pass": passed == len(all_results),
    }

    out_path = report_path or REPORT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if store_redis:
        from observability.metrics_store import MetricsStore

        MetricsStore().store_benchmark_report(report)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run agent performance benchmarks")
    parser.add_argument("--store-redis", action="store_true", help="Store rollup in Redis")
    parser.add_argument("--report", default=str(REPORT_PATH))
    args = parser.parse_args()

    from config.settings import get_settings

    get_settings.cache_clear()

    report = run_benchmark_suite(
        store_redis=args.store_redis,
        report_path=Path(args.report),
    )
    passed = report["passed"]
    total = report["total"]

    print(f"Agent benchmarks: {passed}/{total} passed")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.report}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
