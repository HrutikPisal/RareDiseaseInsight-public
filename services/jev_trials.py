"""Jev batch trial inclusion / fit scoring."""

from __future__ import annotations

from typing import Any

from config.settings import get_settings
from tools.jev_client import decide, choice_value, noul_yes


def score_trials_with_jev(
    trials: list[dict[str, Any]],
    patient_context: dict[str, Any],
    *,
    batch_size: int | None = None,
) -> dict[str, dict[str, Any]] | None:
    """
    Returns map nct_id -> {fit_label, match_score, jev_meets_inclusion, jev_fit_score}.
    None if Jev disabled or all batches fail.
    """
    settings = get_settings()
    if not settings.jev_trial_fit or not trials:
        return None

    batch_size = batch_size or settings.jev_trial_batch_size
    out: dict[str, dict[str, Any]] = {}
    any_ok = False

    for start in range(0, len(trials), batch_size):
        batch = trials[start : start + batch_size]
        state_items = []
        questions: dict[str, dict[str, Any]] = {}
        for idx, trial in enumerate(batch):
            nct = trial.get("nct_id") or f"t{start + idx}"
            elig = (trial.get("eligibility") or trial.get("eligibility_summary") or "")[:800]
            state_items.append(
                {
                    "nct_id": nct,
                    "title": (trial.get("title") or "")[:200],
                    "eligibility": elig,
                    "patient": patient_context,
                }
            )
            questions[f"meet_{idx}"] = {
                "type": "noul",
                "instructions": "Given patient context, does the patient likely meet core inclusion criteria?",
            }
            questions[f"fit_{idx}"] = {
                "type": "score",
                "criteria": [
                    "poor_fit",
                    "unclear",
                    "moderate_fit",
                    "strong_fit",
                ],
                "instructions": "Overall trial fit for this patient (recruiting status considered).",
            }

        resp = decide(
            state_items if len(state_items) > 1 else state_items[0],
            questions,
            timeout_sec=45.0,
        )
        if not resp:
            continue
        any_ok = True
        answers = resp.get("answers") or {}
        for idx, trial in enumerate(batch):
            nct = trial.get("nct_id") or f"t{start + idx}"
            meet = answers.get(f"meet_{idx}")
            fit = answers.get(f"fit_{idx}")
            fit_label = choice_value(fit) or "unclear"
            meets = noul_yes(meet, min_prob=0.55)
            score_raw = fit.get("score") if isinstance(fit, dict) else None
            try:
                match_score = float(score_raw) / 3.0 if score_raw is not None else 0.5
            except (TypeError, ValueError):
                match_score = 0.5
            if meets is False:
                match_score = min(match_score, 0.35)
                fit_label = "poor_fit"
            out[str(nct)] = {
                "fit_label": fit_label.replace("_", " "),
                "match_score": max(0.0, min(1.0, match_score)),
                "jev_meets_inclusion": meets,
            }

    return out if any_ok else None
