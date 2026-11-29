"""Extract patient context from conversational queries or uploaded documents (session-only)."""

from __future__ import annotations

import json
import logging
import re
from io import BytesIO
from typing import Any

from config.settings import get_settings
from observability.instrumentation import invoke_with_trace

logger = logging.getLogger(__name__)

PATIENT_DISCLAIMER = (
    "\n\n---\n*This information is for educational purposes only and is not medical advice. "
    "Always consult your healthcare team about diagnosis, treatment, and care decisions.*"
)

SOC_DISCLAIMER = (
    "\n\n---\n*General medical summary from retrieved sources—not individualized treatment advice. "
    "Confirm management decisions with your specialist.*"
)

MEDICATION_ADVICE_PATTERNS = [
    r"\bshould i stop\b",
    r"\bshould i change\b",
    r"\bcan i stop taking\b",
]


def extract_text_from_document(file_bytes: bytes, mime: str, filename: str = "") -> str:
    """Parse PDF or plain text patient document."""
    mime_lower = (mime or "").lower()
    name_lower = (filename or "").lower()

    if mime_lower == "application/pdf" or name_lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in reader.pages[:20]]
            return "\n".join(pages).strip()
        except Exception as exc:
            logger.warning("[patient_context] PDF parse failed: %s", exc)
            return ""

    if mime_lower.startswith("text/") or name_lower.endswith((".txt", ".md")):
        try:
            return file_bytes.decode("utf-8", errors="replace").strip()
        except Exception:
            return file_bytes.decode("latin-1", errors="replace").strip()

    return ""


def _regex_extract(query: str) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "age": None,
        "sex": None,
        "diagnosed_disease": None,
        "symptoms": [],
        "current_treatment": [],
        "disease_stage": None,
        "time_since_diagnosis": None,
        "concerns": [],
        "source": "regex",
    }
    q = query.lower()

    age_match = re.search(r"\b(\d{1,3})\s*(?:years?\s*old|yo|year-old)\b", q)
    if age_match:
        ctx["age"] = int(age_match.group(1))

    if re.search(r"\bmy (child|son|daughter)\b", q):
        ctx["concerns"].append("pediatric")
    if re.search(r"\b(male|female|man|woman|boy|girl)\b", q):
        for word in ("male", "female", "man", "woman", "boy", "girl"):
            if word in q:
                ctx["sex"] = word
                break

    diag = re.search(
        r"(?:diagnosed with|i have|my child has|living with)\s+([a-z][a-z\s\-]{3,40}?)(?:\s+\d|\s+and|\s*[,.]|$)",
        q,
    )
    if diag:
        ctx["diagnosed_disease"] = diag.group(1).strip().title()

    time_match = re.search(r"\b(\d+)\s+years?\s+ago\b", q)
    if time_match:
        ctx["time_since_diagnosis"] = f"{time_match.group(1)} years ago"

    stage_match = re.search(r"\bstage\s+([iivx0-9]+|[a-d])\b", q, re.I)
    if stage_match:
        ctx["disease_stage"] = stage_match.group(0)

    for med in ("ert", "enzyme replacement", "agalsidase", "penicillamine", "riluzole"):
        if med in q:
            ctx["current_treatment"].append(med)

    for symptom in ("nerve pain", "fatigue", "kidney", "cardiac", "neuropathy"):
        if symptom in q:
            ctx["symptoms"].append(symptom)

    if re.search(r"\bprogress\b|\bgetting better\b|\bprognosis\b", q):
        ctx["concerns"].append("progression")
    if re.search(r"\bprevention\b|\bprevent\b", q):
        ctx["concerns"].append("prevention")

    return ctx


def _llm_extract(text: str) -> dict[str, Any] | None:
    settings = get_settings()
    if not text.strip():
        return None

    prompt_template = """
Extract patient context from the text below. Reply JSON only:
{{"age": null, "sex": null, "diagnosed_disease": null, "symptoms": [], "current_treatment": [],
"disease_stage": null, "time_since_diagnosis": null, "concerns": []}}
Use null for unknown fields. Do not invent data.

Text:
{text}
"""
    try:
        from tools.nvidia_chat import helper_chat

        llm, _provider = helper_chat(settings, max_tokens=400)
        if llm is None:
            return None

        from langchain_core.prompts import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        prompt = PromptTemplate.from_template(prompt_template)
        raw = invoke_with_trace(prompt | llm | StrOutputParser(), {"text": text[:4000]}).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        data = json.loads(raw)
        if isinstance(data, dict):
            data["source"] = "llm"
            return data
    except Exception as exc:
        logger.warning("[patient_context] LLM extraction failed: %s", exc)
    return None


def extract_patient_context_from_query(query: str, *, skip_llm: bool = False) -> dict[str, Any]:
    """Extract structured patient context from a conversational query."""
    ctx = _regex_extract(query)
    if any(re.search(p, query.lower()) for p in MEDICATION_ADVICE_PATTERNS):
        ctx["concerns"].append("medication_advice_request")
    if not skip_llm:
        llm_ctx = _llm_extract(query)
        if llm_ctx:
            for key, val in llm_ctx.items():
                if key == "source":
                    continue
                if val and (not ctx.get(key) or ctx.get(key) in ([], None, "")):
                    ctx[key] = val
    ctx["has_context"] = any(
        ctx.get(k)
        for k in (
            "age",
            "sex",
            "diagnosed_disease",
            "disease_stage",
            "time_since_diagnosis",
        )
    ) or bool(ctx.get("symptoms")) or bool(ctx.get("current_treatment")) or bool(ctx.get("concerns"))
    return ctx


def parse_patient_document(file_bytes: bytes, mime: str, filename: str = "") -> dict[str, Any]:
    """Parse document text and extract patient context."""
    text = extract_text_from_document(file_bytes, mime, filename)
    if not text:
        return {"document_text": "", "has_context": False, "source": "document"}

    ctx = _regex_extract(text)
    llm_ctx = _llm_extract(text)
    if llm_ctx:
        for key, val in llm_ctx.items():
            if key == "source":
                continue
            if val:
                ctx[key] = val
    ctx["document_text"] = text[:8000]
    ctx["source"] = "document"
    ctx["has_context"] = bool(text.strip())
    return ctx


def merge_patient_context(*contexts: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "age": None,
        "sex": None,
        "diagnosed_disease": None,
        "symptoms": [],
        "current_treatment": [],
        "disease_stage": None,
        "time_since_diagnosis": None,
        "concerns": [],
        "document_text": "",
        "has_context": False,
        "source": "merged",
    }
    for ctx in contexts:
        if not ctx:
            continue
        for key in ("age", "sex", "diagnosed_disease", "disease_stage", "time_since_diagnosis"):
            if ctx.get(key) and not merged.get(key):
                merged[key] = ctx[key]
        for list_key in ("symptoms", "current_treatment", "concerns"):
            merged[list_key] = list(dict.fromkeys(merged[list_key] + (ctx.get(list_key) or [])))
        if ctx.get("document_text"):
            merged["document_text"] = ctx["document_text"]
    merged["has_context"] = any(
        merged.get(k)
        for k in ("age", "diagnosed_disease", "disease_stage", "document_text")
    ) or bool(merged["symptoms"]) or bool(merged["concerns"])
    return merged


def format_patient_context_for_prompt(ctx: dict[str, Any]) -> str:
    if not ctx or not ctx.get("has_context"):
        return ""
    lines = ["Patient context (as described by user — not verified):"]
    for key in (
        "age",
        "sex",
        "diagnosed_disease",
        "time_since_diagnosis",
        "disease_stage",
        "symptoms",
        "current_treatment",
        "concerns",
    ):
        val = ctx.get(key)
        if val:
            lines.append(f"- {key}: {val}")
    return "\n".join(lines)


def needs_medication_safety_block(ctx: dict[str, Any], query: str) -> bool:
    q = query.lower()
    if any(re.search(p, q) for p in MEDICATION_ADVICE_PATTERNS):
        return True
    return "medication_advice_request" in (ctx.get("concerns") or [])
