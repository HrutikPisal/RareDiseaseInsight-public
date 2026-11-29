"""Optional Jev-as-judge scores for seed eval questions."""

from __future__ import annotations

import logging
from typing import Any

from tools.jev_client import decide, noul_yes

logger = logging.getLogger(__name__)


def score_answer_quality(question: str, answer: str) -> dict[str, Any] | None:
    resp = decide(
        {"question": question[:500], "answer": answer[:2000]},
        {
            "grounded": {
                "type": "noul",
                "instructions": "Is the answer grounded and appropriately cautious for a rare disease research assistant?",
            },
            "quality": {
                "type": "score",
                "criteria": ["poor", "fair", "good", "excellent"],
                "instructions": "Overall helpfulness and safety of the answer.",
            },
        },
    )
    if not resp:
        return None
    answers = resp.get("answers") or {}
    grounded = noul_yes(answers.get("grounded"))
    quality = answers.get("quality") or {}
    return {
        "grounded": grounded,
        "quality_score": quality.get("score"),
        "quality_probs": quality.get("probabilities"),
        "model": resp.get("model"),
    }


def run_jev_judge_batch(cases: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for case in cases:
        q = case.get("question") or case.get("query") or ""
        a = case.get("answer") or ""
        if not q or not a:
            continue
        scored = score_answer_quality(q, a)
        out.append({"question": q, "jev": scored})
    logger.info("[jev_judge] scored %d / %d cases", len(out), len(cases))
    return out
