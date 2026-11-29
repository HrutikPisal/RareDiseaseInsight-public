#!/usr/bin/env python
"""
Test mock LLM providers end-to-end: synthesis → EvidenceVerificationAgent → final answer.

Runs without real API keys when LLM_MOCK_MODE=true.

Usage:
  python scripts/test_model_outputs.py
  python scripts/test_model_outputs.py --provider mock-anthropic
  python scripts/test_model_outputs.py --live   # use real API keys instead of mocks
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MOCK_CONTEXT = """
[CHUNK:fabry_def_001] Fabry disease is a rare X-linked lysosomal storage disorder caused by
mutations in the GLA gene, leading to deficient alpha-galactosidase A activity and
accumulation of globotriaosylceramide (Gb3) in cells.

[CHUNK:fabry_def_002] Clinical features include acroparesthesia, angiokeratomas, corneal
verticillata, hypohidrosis, and progressive involvement of the heart, kidneys, and
central nervous system. Prevalence is estimated at 1 in 40,000 to 1 in 117,000.

[CHUNK:fabry_tx_001] Enzyme replacement therapy (ERT) with agalsidase alfa or agalsidase beta
is the standard of care. Oral chaperone therapy (migalastat) is available for amenable
GLA mutations. Gene therapy trials (NCT04174157) are actively recruiting.
""".strip()

MOCK_CASES = [
    {
        "id": "def-01",
        "question": "What is Fabry disease?",
        "mode": "definitional",
        "min_citations": 1,
    },
    {
        "id": "sym-01",
        "question": "What are the symptoms of Fabry disease?",
        "mode": "symptoms",
        "min_citations": 1,
    },
    {
        "id": "res-01",
        "question": "What is the latest research on Fabry disease treatment?",
        "mode": "research_summary",
        "min_citations": 1,
    },
    {
        "id": "trial-01",
        "question": "Are there recruiting clinical trials for Fabry disease?",
        "mode": "trial",
        "min_citations": 1,
        "trial_matches": [
            {
                "nct_id": "NCT04174157",
                "title": "Gene therapy for Fabry disease",
                "status": "Recruiting",
                "phase": "Phase 1/2",
                "match_score": 0.72,
                "fit_label": "possible",
                "match_reasons": ["Age within range"],
                "blockers": [],
            }
        ],
    },
    {
        "id": "pat-01",
        "question": "My 12-year-old was diagnosed with Fabry disease. What should we consider?",
        "mode": "patient_guidance",
        "min_citations": 1,
        "patient_context": {"age": 12, "concerns": ["pediatric", "treatment"]},
    },
]

MOCK_PROVIDERS = [
    "mock-anthropic",
    "mock-openai",
    "mock-gemini",
    "mock-huggingface",
]

REAL_PROVIDERS = ["anthropic", "openai", "gemini", "huggingface"]


def _chunk_map_from_context(context: str) -> dict[str, str]:
    import re

    chunks: dict[str, str] = {}
    for match in re.finditer(r"\[CHUNK:([^\]]+)\]\s*(.*?)(?=\[CHUNK:|$)", context, re.S):
        chunks[match.group(1)] = match.group(2).strip()
    return chunks


def run_case(
    case: dict,
    provider: str,
    *,
    use_mock: bool,
) -> dict:
    from agents.evidence_verification_agent import EvidenceVerificationAgent
    from tools.llm_synthesis import synthesize_answer

    synth = synthesize_answer(
        MOCK_CONTEXT,
        case["question"],
        mode=case["mode"],
        patient_context=case.get("patient_context"),
        trial_matches=case.get("trial_matches"),
        force_provider=provider if use_mock or provider in REAL_PROVIDERS else None,
    )

    answer = synth.get("answer") or ""
    chunk_map = _chunk_map_from_context(MOCK_CONTEXT)
    qa_state = {
        "query": case["question"],
        "query_route": f"needs_{case['mode']}" if case["mode"] != "general" else "needs_literature_retrieval",
        "disease_name": "Fabry disease",
        "synthesis_output": answer,
        "chunk_map": chunk_map,
        "research_docs": [{"chunk_id": k, "text": v} for k, v in chunk_map.items()],
        "patient_context": case.get("patient_context") or {},
    }
    qa_out = EvidenceVerificationAgent().run(qa_state)
    final_answer = qa_out.get("verified_output") or answer

    import re

    citations = re.findall(r"\[CHUNK:([a-zA-Z0-9_\-]+)\]", final_answer)
    hallucination_rate = float(qa_out.get("hallucination_rate") or 0)
    min_citations = int(case.get("min_citations", 1))

    reasons: list[str] = []
    if not answer.strip():
        reasons.append("empty synthesis answer")
    if synth.get("llm_provider") is None and not use_mock:
        reasons.append(f"synthesis failed: {synth.get('llm_error')}")
    if len(citations) < min_citations and "insufficient evidence" not in answer.lower():
        reasons.append(f"citations {len(citations)} < min {min_citations}")
    if hallucination_rate > 0.05:
        reasons.append(f"hallucination_rate {hallucination_rate} > 0.05")
    if not final_answer.strip():
        reasons.append("empty final answer after QA")

    return {
        "case_id": case["id"],
        "provider": provider,
        "mode": case["mode"],
        "question": case["question"],
        "pass": not reasons,
        "reasons": reasons,
        "llm_provider": synth.get("llm_provider"),
        "synthesis_chars": len(answer),
        "final_chars": len(final_answer),
        "citation_count": len(citations),
        "hallucination_rate": hallucination_rate,
        "verification_flags": qa_out.get("verification_flags") or [],
        "synthesis_preview": answer[:200],
        "final_preview": final_answer[:200],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test LLM synthesis output per provider")
    parser.add_argument(
        "--provider",
        action="append",
        help="Test one provider (mock-anthropic, anthropic, etc.). Repeatable.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use real API providers (LLM_MOCK_MODE=false)",
    )
    parser.add_argument("--report", default=str(ROOT / "data" / "validation" / "model_output_test_report.json"))
    args = parser.parse_args()

    use_mock = not args.live
    if use_mock:
        os.environ["LLM_MOCK_MODE"] = "true"
    else:
        os.environ.pop("LLM_MOCK_MODE", None)

    from config.settings import get_settings

    get_settings.cache_clear()

    providers = args.provider or (MOCK_PROVIDERS if use_mock else REAL_PROVIDERS)
    results: list[dict] = []
    for provider in providers:
        for case in MOCK_CASES:
            results.append(run_case(case, provider, use_mock=use_mock))

    passed = sum(1 for r in results if r["pass"])
    report = {
        "mode": "mock" if use_mock else "live",
        "providers_tested": providers,
        "cases_per_provider": len(MOCK_CASES),
        "passed": passed,
        "total": len(results),
        "overall_pass": passed == len(results),
        "results": results,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Model output tests ({report['mode']}): {passed}/{len(results)} passed")
    for provider in providers:
        prov_results = [r for r in results if r["provider"] == provider]
        prov_pass = sum(1 for r in prov_results if r["pass"])
        print(f"  {provider}: {prov_pass}/{len(prov_results)}")
    print(f"Report: {report_path}")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
