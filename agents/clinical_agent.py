"""
ClinicalAgent — trial surfacing with structured eligibility fit (v2 on 25 seeds).

Fetches trials from Postgres/corpus, parses eligibility criteria, and scores
against patient context when available.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from config.settings import get_settings
from services.eligibility_parser import parse_eligibility, score_patient_fit
from services.trials_service import get_trials_for_disease
from observability.agent_metrics import instrument_agent_run
from observability.instrumentation import traced_span

logger = logging.getLogger(__name__)

_RECRUITING_STATUSES = frozenset(
    {"recruiting", "active, not recruiting", "enrolling by invitation"}
)
_COMPLETED_STATUSES = frozenset({"completed", "terminated", "withdrawn", "suspended"})


class ClinicalAgent:
    """Surface and rank clinical trials with eligibility fit scoring."""

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        disease_name = state.get("disease_name", "")
        if not disease_name:
            with instrument_agent_run("ClinicalAgent") as m:
                m["_skipped"] = True
            return {**state, "trial_matches": [], "skip_clinical": True}

        patient_context = state.get("patient_context") or {}
        settings = get_settings()
        limit = 10
        fetch_limit = settings.clinical_trial_fetch_limit

        with instrument_agent_run("ClinicalAgent") as metrics_meta:
            with traced_span(
                "clinical_agent",
                input_data={"disease_name": disease_name},
            ) as span_meta:
                try:
                    trial_data = get_trials_for_disease(disease_name, limit=fetch_limit)
                    trials = trial_data.get("trials") or []
                except Exception as exc:
                    logger.warning("[ClinicalAgent] Trial fetch failed: %s", exc)
                    trials = []

                ranked = self._rank_trials(
                    trials,
                    patient_context,
                    state.get("query", ""),
                    eligibility_llm_cap=settings.clinical_eligibility_llm_cap,
                )
                if settings.jev_trial_fit and patient_context:
                    from services.jev_trials import score_trials_with_jev

                    jev_scores = score_trials_with_jev(ranked, patient_context)
                    if jev_scores:
                        for trial in ranked:
                            nct = str(trial.get("nct_id", ""))
                            extra = jev_scores.get(nct)
                            if not extra:
                                continue
                            trial["fit_label"] = extra.get("fit_label", trial.get("fit_label"))
                            trial["match_score"] = extra.get("match_score", trial.get("match_score"))
                            trial["jev_scored"] = True
                        ranked.sort(
                            key=lambda t: float(t.get("match_score") or 0),
                            reverse=True,
                        )
                top = ranked[:limit]

                top_score = top[0].get("match_score", 0) if top else 0
                fit_labels = [t.get("fit_label") for t in top[:3]]
                metrics_meta.update(
                    {
                        "trial_count": len(trials),
                        "top_count": len(top),
                        "top_match_score": top_score,
                        "fit_labels_top3": fit_labels,
                    }
                )
                span_meta.update(metrics_meta)

                logger.info(
                    "[ClinicalAgent] %d trials surfaced for %s (top=%d)",
                    len(trials),
                    disease_name,
                    len(top),
                )
                return {
                    **state,
                    "trial_matches": top,
                    "skip_clinical": False,
                }

    def _rank_trials(
        self,
        trials: list[dict[str, Any]],
        patient_context: dict[str, Any],
        query: str,
        *,
        eligibility_llm_cap: int = 12,
    ) -> list[dict[str, Any]]:
        keywords = self._build_keywords(patient_context, query)
        has_patient = bool(
            patient_context.get("age")
            or patient_context.get("symptoms")
            or patient_context.get("current_treatment")
        )

        recruiting = [t for t in trials if self._is_recruiting(t)]
        other = [t for t in trials if t not in recruiting]
        ordered = recruiting + sorted(
            other,
            key=lambda t: 0 if not self._is_completed(t) else 1,
        )

        quick_scored: list[tuple[float, dict[str, Any]]] = []
        for trial in ordered:
            quick_scored.append((self._quick_score(trial, keywords), dict(trial)))
        quick_scored.sort(key=lambda x: x[0], reverse=True)

        llm_parse_budget = eligibility_llm_cap if has_patient else 0
        scored: list[tuple[float, dict[str, Any]]] = []

        for idx, (quick, trial) in enumerate(quick_scored):
            enriched = dict(trial)
            text = " ".join(
                str(trial.get(k, "")) for k in ("title", "eligibility", "phase", "status")
            ).lower()
            score = quick
            reasons: list[str] = []
            blockers: list[str] = []
            fit_label = "unclear"

            nct_id = trial.get("nct_id", "")
            eligibility = trial.get("eligibility") or trial.get("eligibility_summary") or ""
            use_llm_parse = has_patient and eligibility and idx < llm_parse_budget
            if use_llm_parse:
                criteria = parse_eligibility(nct_id, eligibility)
                fit_score, fit_reasons, fit_blockers, fit_label = score_patient_fit(
                    criteria, patient_context
                )
                score += fit_score * 3.0
                reasons.extend(fit_reasons)
                blockers.extend(fit_blockers)
                enriched["match_score"] = round(fit_score, 2)
                enriched["match_reasons"] = reasons
                enriched["blockers"] = blockers
                enriched["fit_label"] = fit_label
            else:
                keyword_score = min(1.0, sum(0.15 for kw in keywords if kw in text))
                if self._is_recruiting(trial):
                    keyword_score = min(1.0, keyword_score + 0.25)
                enriched["match_score"] = round(keyword_score, 2)
                enriched["match_reasons"] = reasons or (
                    ["Recruiting trial prioritised"] if self._is_recruiting(trial) else []
                )
                enriched["blockers"] = blockers
                if self._is_completed(trial):
                    enriched["fit_label"] = "completed"
                    enriched["blockers"] = blockers + ["Trial is not actively recruiting"]
                else:
                    enriched["fit_label"] = "unclear"

            scored.append((score, enriched))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored]

    @staticmethod
    def _is_recruiting(trial: dict[str, Any]) -> bool:
        status = (trial.get("status") or "").lower().strip()
        return status in _RECRUITING_STATUSES or status == "recruiting"

    @staticmethod
    def _is_completed(trial: dict[str, Any]) -> bool:
        status = (trial.get("status") or "").lower().strip()
        return status in _COMPLETED_STATUSES or status == "completed"

    @staticmethod
    def _quick_score(trial: dict[str, Any], keywords: list[str]) -> float:
        text = " ".join(
            str(trial.get(k, "")) for k in ("title", "eligibility", "phase", "status")
        ).lower()
        score = 0.0
        if ClinicalAgent._is_recruiting(trial):
            score += 2.0
        elif ClinicalAgent._is_completed(trial):
            score -= 1.5
        for kw in keywords:
            if kw and kw in text:
                score += 0.5
        return score

    @staticmethod
    def _build_keywords(patient_context: dict[str, Any], query: str) -> list[str]:
        keywords: list[str] = []
        for field in ("symptoms", "current_treatment", "concerns"):
            for item in patient_context.get(field) or []:
                keywords.extend(re.findall(r"[a-z]{4,}", str(item).lower()))
        keywords.extend(re.findall(r"[a-z]{4,}", query.lower()))
        return list(dict.fromkeys(keywords))[:20]
