"""
EvidenceVerificationAgent — dedup, relevance scoring, citation guard, claim verification, patient safety.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.documents import Document

from config.settings import get_settings
from observability.instrumentation import traced_span
from observability.agent_metrics import instrument_agent_run
from services.patient_context import PATIENT_DISCLAIMER, needs_medication_safety_block
from services.retrieval_grader import grade_retrieval
from services.seed_loader import is_seed_disease
from tools.citation_guard import (
    apply_patient_safety,
    extract_cited_ids,
    find_high_trust_violations,
    find_investigational_presented_as_established,
    find_unsafe_dosage_sentences,
    find_uncited_medical_claims,
    strip_sentences,
    strip_unverifiable,
    verify_citations,
)
from services.patient_context import SOC_DISCLAIMER
from tools.medical_qa_checks import (
    CLINICAL_ROUTES,
    QaCheckResult,
    check_contradictions,
    check_guideline_consistency,
    check_redundancy_readability,
    check_treatment_status,
    check_urgency_safety,
    compute_verification_status,
    extend_meaningful_claims,
    make_claim_entailment_result,
)

logger = logging.getLogger(__name__)

_AGENT_METRICS_NAME = "EvidenceVerificationAgent"


class EvidenceVerificationAgent:
    """Post-synthesis evidence verification for seed-disease answers."""

    HALLUCINATION_RATE_TARGET = 0.02

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        settings = get_settings()
        logger.info("[%s] Running quality checks...", _AGENT_METRICS_NAME)

        docs = state.get("research_docs", []) or state.get("retrieved_chunks", [])
        synthesis = state.get("synthesis_output", "")
        chunk_map: dict[str, str] = state.get("chunk_map", {})
        query = state.get("query", "")
        disease_name = state.get("disease_name", "")
        route = state.get("query_route", "")
        patient_context = state.get("patient_context") or {}
        evidence_verification_skipped = bool(state.get("evidence_verification_skipped"))

        if state.get("llm_error") == "crag_abstain":
            with instrument_agent_run(_AGENT_METRICS_NAME) as metrics_meta:
                metrics_meta["_skipped"] = True
                metrics_meta["reason"] = "crag_abstain"
            return {
                **state,
                "verified_output": synthesis,
                "hallucination_flags": [],
                "hallucination_rate": 0.0,
                "verification_flags": [],
                "unsupported_claims": [],
                "verified_claim_count": 0,
                "verification_check_results": [],
                "verification_status": "skipped",
                "evidence_verification_skipped": True,
            }

        docs_before = len(docs)
        verification_flags: list[str] = []
        unsupported_claims: list[str] = []
        verification_check_results: list[QaCheckResult] = []

        with instrument_agent_run(_AGENT_METRICS_NAME) as metrics_meta:
            with traced_span("evidence_verification_internal") as meta:
                docs = self._dedup_documents(docs)
                retrieved_ids = set(chunk_map.keys()) if chunk_map else self._doc_chunk_ids(docs)
                chunk_trust = self._chunk_trust_map(docs)
                chunk_doc_type = self._chunk_doc_type_map(docs)

                unverifiable = verify_citations(synthesis, retrieved_ids)
                verified = strip_unverifiable(synthesis, unverifiable)

                uncited = find_uncited_medical_claims(verified)
                if uncited:
                    extend_meaningful_claims(unsupported_claims, uncited)
                    verification_flags.append("uncited_medical_claims")
                    verified = strip_sentences(verified, uncited)

                high_trust_violations = find_high_trust_violations(verified, chunk_map, chunk_trust)
                if high_trust_violations:
                    extend_meaningful_claims(unsupported_claims, high_trust_violations)
                    verification_flags.append("high_trust_violation")
                    verified = strip_sentences(verified, high_trust_violations)

                investigational_flags = find_investigational_presented_as_established(
                    verified, chunk_trust, chunk_doc_type
                )
                if investigational_flags:
                    extend_meaningful_claims(unsupported_claims, investigational_flags)
                    verification_flags.append("investigational_presented_as_established")
                    verified = strip_sentences(verified, investigational_flags)

                verified, redundancy_result = check_redundancy_readability(verified)
                verification_check_results.append(redundancy_result)
                if redundancy_result.get("detail"):
                    verification_flags.append("redundant_sections")

                verified, treatment_result, t_flags, t_strips = check_treatment_status(
                    verified, disease_name, docs
                )
                verification_check_results.append(treatment_result)
                verification_flags.extend(t_flags)
                extend_meaningful_claims(unsupported_claims, t_strips)

                verified, contradiction_result, c_flags = check_contradictions(verified)
                verification_check_results.append(contradiction_result)
                verification_flags.extend(c_flags)

                verified, guideline_result, g_flags, g_strips = check_guideline_consistency(
                    verified, docs, chunk_map
                )
                verification_check_results.append(guideline_result)
                verification_flags.extend(g_flags)
                extend_meaningful_claims(unsupported_claims, g_strips)

                verified, urgency_result, u_flags = check_urgency_safety(
                    verified, route, disease_name
                )
                verification_check_results.append(urgency_result)
                verification_flags.extend(u_flags)

                if route == "needs_patient_guidance" or needs_medication_safety_block(
                    patient_context, query
                ):
                    verified, safety_flags = apply_patient_safety(verified)
                    verification_flags.extend(safety_flags)
                    if PATIENT_DISCLAIMER.strip() not in verified:
                        verified = verified.rstrip() + PATIENT_DISCLAIMER

                if route == "needs_treatment_soc" and SOC_DISCLAIMER.strip() not in verified:
                    verified = verified.rstrip() + SOC_DISCLAIMER

                claim_issues: list[str] = []
                run_claim_verify = (
                    settings.evidence_verification_claim_verify
                    or route in CLINICAL_ROUTES
                    or bool(state.get("force_evidence_verification"))
                )
                dosage_strips = find_unsafe_dosage_sentences(verified, docs)
                if dosage_strips:
                    from observability.instrumentation import record_guardrail_event

                    record_guardrail_event("dosage_stripped", str(len(dosage_strips)))
                    verification_flags.append("dosage_instruction_stripped")
                    verified = strip_sentences(verified, dosage_strips)
                    extend_meaningful_claims(unsupported_claims, dosage_strips)

                if run_claim_verify and verified:
                    from services.jev_qa import verify_claims_with_jev

                    claim_issues = verify_claims_with_jev(
                        verified,
                        chunk_map,
                        max_sentences=settings.evidence_verification_claim_verify_max_sentences,
                    )
                    if claim_issues is None:
                        claim_issues = self._verify_claims_with_llm(
                            verified,
                            chunk_map,
                            route=route,
                            force_evidence_verification=bool(state.get("force_evidence_verification")),
                        )
                    if claim_issues:
                        from observability.instrumentation import record_guardrail_event

                        record_guardrail_event(
                            "unsupported_claim_stripped",
                            str(len(claim_issues)),
                        )
                        extend_meaningful_claims(unsupported_claims, claim_issues)
                        verification_flags.append("claim_source_mismatch")
                        verified = strip_sentences(verified, claim_issues)

                verification_check_results.append(
                    make_claim_entailment_result(
                        "claim_source_mismatch" not in verification_flags,
                        None if "claim_source_mismatch" not in verification_flags else "claim_source_mismatch",
                    )
                )

                cited = extract_cited_ids(synthesis)
                verified_cited = extract_cited_ids(verified)
                rate = len(unverifiable) / max(len(cited), 1)

                crag_confidence = state.get("crag_confidence")
                if crag_confidence is None and settings.evidence_verification_relevance_check:
                    grade = grade_retrieval(query, list(state.get("retrieved_chunks") or []))
                    crag_confidence = grade.get("confidence", 0.0)
                    if grade.get("action") == "corrective":
                        verification_flags.append("low_retrieval_confidence")

                doc_count = len(state.get("retrieved_chunks") or [])
                catalog_tier = state.get("catalog_tier") or "unknown"
                if catalog_tier == "catalog" and doc_count < 3:
                    verification_flags.append("thin_evidence")
                if state.get("retrieval_mode") == "live":
                    verification_flags.append("live_only_retrieval")
                if settings.seed_only_mode and disease_name and not is_seed_disease(disease_name):
                    verification_flags.append("non_seed_disease")

                if rate > self.HALLUCINATION_RATE_TARGET:
                    verification_flags.append("high_hallucination_rate")

                if not cited and synthesis and state.get("status") != "not_found":
                    verification_flags.append("missing_citations")

                original_len = len(synthesis)
                if original_len and len(verified) < original_len * 0.8 and route == "needs_patient_guidance":
                    if PATIENT_DISCLAIMER.strip() not in verified:
                        verified = verified.rstrip() + PATIENT_DISCLAIMER

                verification_status = compute_verification_status(
                    verification_check_results,
                    verification_flags,
                    verification_skipped=evidence_verification_skipped,
                )

                meta.update(
                    {
                        "docs_before_dedup": docs_before,
                        "docs_after_dedup": len(docs),
                        "cited_count": len(cited),
                        "verified_claim_count": len(verified_cited),
                        "unverifiable_count": len(unverifiable),
                        "unsupported_claims": len(unsupported_claims),
                        "hallucination_rate": rate,
                        "crag_confidence": crag_confidence,
                        "verification_flags": verification_flags,
                        "verification_status": verification_status,
                    }
                )
                metrics_meta.update(meta)

        return {
            **state,
            "research_docs": docs,
            "verified_output": verified,
            "hallucination_flags": unverifiable,
            "hallucination_rate": rate,
            "verification_flags": verification_flags,
            "unsupported_claims": unsupported_claims,
            "verified_claim_count": len(verified_cited),
            "verification_check_results": verification_check_results,
            "verification_status": verification_status,
            "crag_confidence": crag_confidence
            if crag_confidence is not None
            else state.get("crag_confidence"),
        }

    def _verify_claims_with_llm(
        self,
        synthesis: str,
        chunk_map: dict[str, str],
        *,
        route: str = "",
        force_evidence_verification: bool = False,
    ) -> list[str]:
        """LLM entailment: cited sentences must be fairly supported by cited chunk(s)."""
        settings = get_settings()
        issues: list[str] = []
        verify_all = force_evidence_verification or route in CLINICAL_ROUTES
        if not verify_all and route == "cached_disease_answer":
            verify_all = len(extract_cited_ids(synthesis)) >= 4
        if not verify_all and not settings.evidence_verification_claim_verify:
            return issues

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", synthesis) if s.strip()]
        cited_sentences = [s for s in sentences if extract_cited_ids(s)]
        max_n = settings.evidence_verification_claim_verify_max_sentences
        for sentence in cited_sentences[:max_n]:
            cited = extract_cited_ids(sentence)
            outcomes: list[bool | None] = []
            for cid in cited:
                chunk_text = chunk_map.get(cid, "")[:1500]
                if not chunk_text:
                    continue
                outcomes.append(self._llm_claim_supported(sentence, chunk_text, settings))
            if any(o is True for o in outcomes):
                continue
            if outcomes and all(o is None for o in outcomes):
                continue
            if cited:
                issues.append(sentence)
        return issues

    @staticmethod
    def _llm_claim_supported(sentence: str, chunk_text: str, settings: Any) -> bool | None:
        try:
            prompt = (
                "Does the source passage fairly support the clinical claim? "
                "Reply YES or NO only.\n"
                "NO if dosing, line of therapy, approval status, or urgency is stronger than the source.\n"
                f"Claim: {sentence[:400]}\nSource: {chunk_text[:1200]}"
            )
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import PromptTemplate
            from observability.instrumentation import invoke_with_trace
            from tools.nvidia_chat import helper_chat

            llm, _provider = helper_chat(settings, max_tokens=8)
            if llm is None:
                return None
            chain = PromptTemplate.from_template("{prompt}") | llm | StrOutputParser()
            raw = invoke_with_trace(chain, {"prompt": prompt}).upper()
            return raw.startswith("YES")
        except Exception as exc:
            logger.debug("[%s] Claim verify skipped: %s", _AGENT_METRICS_NAME, exc)
        return None

    def _chunk_trust_map(self, docs: list) -> dict[str, int | None]:
        trust: dict[str, int | None] = {}
        for doc in docs:
            if isinstance(doc, Document):
                cid = doc.metadata.get("chunk_id", "")
                tier = doc.metadata.get("trust_tier")
            elif isinstance(doc, dict):
                cid = doc.get("chunk_id", "")
                tier = doc.get("trust_tier")
            else:
                continue
            if cid:
                trust[cid] = tier
        return trust

    def _chunk_doc_type_map(self, docs: list) -> dict[str, str]:
        types: dict[str, str] = {}
        for doc in docs:
            if isinstance(doc, Document):
                cid = doc.metadata.get("chunk_id", "")
                dtype = doc.metadata.get("doc_type", "")
            elif isinstance(doc, dict):
                cid = doc.get("chunk_id", "")
                dtype = doc.get("doc_type", "")
            else:
                continue
            if cid:
                types[cid] = str(dtype or "")
        return types

    def _doc_chunk_ids(self, docs: list) -> set[str]:
        ids = set()
        for doc in docs:
            if isinstance(doc, Document):
                cid = doc.metadata.get("chunk_id", "")
            elif isinstance(doc, dict):
                cid = doc.get("chunk_id", doc.get("metadata", {}).get("chunk_id", ""))
            else:
                cid = ""
            if cid:
                ids.add(cid)
        return ids

    def _dedup_documents(self, docs: list) -> list:
        seen: set[str] = set()
        unique = []
        for doc in docs:
            if isinstance(doc, Document):
                key = doc.metadata.get("chunk_id", doc.page_content[:100])
            elif isinstance(doc, dict):
                key = doc.get("chunk_id", str(doc)[:100])
            else:
                key = str(doc)[:100]
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique
