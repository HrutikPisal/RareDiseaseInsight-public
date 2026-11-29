"""
llm_synthesis.py
----------------
Multi-provider LLM synthesis with ordered API fallback:

  NVIDIA → Gemini → Hugging Face → OpenAI → Anthropic
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable

from config.settings import Settings, get_settings
from observability.instrumentation import invoke_with_trace

logger = logging.getLogger(__name__)

# Free-tier Hugging Face Inference models verified to work with HF_TOKEN (Jul 2026).
# Avoid zephyr/Mistral/Llama — they route to paid/unavailable providers (400/503).
HF_FREE_CHAT_MODELS = (
    "microsoft/Phi-3-mini-4k-instruct",   # best quality on free tier (recommended)
    "Qwen/Qwen2.5-1.5B-Instruct",         # smaller, fast, good for short answers
    "google/gemma-2-2b-it",               # reliable fallback
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", # last-resort free tier
)

_MARKDOWN_FORMAT_RULES = """
Formatting (Markdown):
- Use ## section headings and - bullet lists; keep paragraphs to at most ~3 sentences.
- Put one [CHUNK:chunk_id] citation at the end of each bullet or sentence that needs a source.
"""

SYNTHESIS_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Answer the user's question using ONLY the disease information provided below.

Rules:
- Answer ONLY the user's question. Do not add extra Q&A sections.
- Cite sources using chunk IDs exactly as shown in context, in the exact format [CHUNK:chunk_id] — square brackets, the literal word "CHUNK:", no parentheses, no other capitalization (e.g. [CHUNK:pubmed_12345]).
- If evidence is insufficient, say: "I could not find sufficient evidence in the retrieved context."
- Be concise and professional. Do not invent facts.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Answer (with [CHUNK:...] citations):
""")

RESEARCH_SUMMARY_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Summarize **recent or emerging research** relevant to the user's question using ONLY the context below.
Do NOT write a full standard-of-care guideline unless the user asked for latest/new research on a specific topic.

Rules:
- Lead with the most recent findings, trials, or therapies mentioned in the context.
- Organize as: Key findings → Treatments/approaches → Open questions (if any).
- Label investigational or pipeline therapies as such; do not present them as established clinical care.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- If evidence is insufficient, say so clearly.
- Be concise and professional. Do not invent facts.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Latest research summary (with [CHUNK:...] citations):
""")

DEFINITION_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Explain **what this disease is** using ONLY the context below.

Rules:
- Cover: definition, cause/genetics (if known), prevalence, and key features.
- Use plain language suitable for patients and clinicians.
- Cite sources with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not discuss latest research papers unless directly relevant to the definition.
- If evidence is insufficient, say so. Do not invent facts.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Disease explanation (with [CHUNK:...] citations):
""")

SYMPTOM_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Explain the **symptoms and clinical presentation** using ONLY the context below.

Rules:
- Use these Markdown sections when the context supports them (omit if insufficient evidence):
  ## Major signs and symptoms
  (group hepatic, neurological, psychiatric, ocular, and other—with cardiac/sleep etc. as **less common** when cited)
  ## Typical age of onset
  ## Disease progression
  ## Variability in presentation
- For Kayser–Fleischer rings: explain corneal copper deposition when context supports it; note they may be absent, especially in hepatic-predominant disease.
- Do not state that neurological disease **generally** fails to respond to treatment; if treatment response is mentioned, note improvement may be gradual and some deficits may persist.
- Mention environmental or extragenic modifiers on phenotype **only if** the cited context explicitly supports it.
- Distinguish age at **symptom onset** from age at **diagnosis** when the context allows.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not diagnose the user. Do not invent facts.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Symptom overview (with [CHUNK:...] citations):
""")

DIAGNOSIS_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Explain **how this disease is diagnosed** using ONLY the context below.

Rules:
- Use Markdown sections when supported by context:
  ## Clinical suspicion
  ## Biochemical and laboratory tests
  ## Ophthalmologic / imaging findings
  ## Genetic testing
  ## Differential diagnosis cautions
- Describe test names and roles (e.g. ceruloplasmin, 24-hour urinary copper) only when present in context.
- Do not diagnose the user or interpret their personal results.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent test thresholds or diagnostic criteria not in the context.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Diagnostic workup summary (with [CHUNK:...] citations):
""")

TRIAL_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Summarize **clinical trials** relevant to the user's question using ONLY the context below.

Rules:
- List recruiting or active trials with phase, status, and key eligibility notes when available.
- Use the structured trial match data for fit explanations (match reasons and blockers).
- Note locations or sponsors only if present in the context.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent trial IDs or eligibility criteria.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Structured trial matches (ranked by eligibility fit):
{trial_matches_block}

Question: {question}

Clinical trials summary (with [CHUNK:...] citations):
""")

GRAPH_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Answer **gene and disease relationship** questions using ONLY the context below.

Rules:
- Explain shared genes, related conditions, and associations clearly.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent gene-disease links.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Gene/relationship answer (with [CHUNK:...] citations):
""")

PATIENT_GUIDANCE_PROMPT = PromptTemplate.from_template("""
You are an educational assistant helping patients and families understand rare diseases.
Use ONLY the retrieved medical literature below. This is NOT personalized medical advice.

{patient_context_block}

Rules:
- Structure your answer:
  1. Your situation (as described — do not diagnose)
  2. Typical disease progression/staging (general literature)
  3. Current standard care options
  4. Prevention / early intervention (if relevant)
  5. Emerging treatments and clinical trials
  6. Questions to ask your clinician
- Never tell the user to start, stop, or change medication.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- End with: "Consult your healthcare team for personalized guidance."
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Patient guidance (with [CHUNK:...] citations):
""")

DRUG_DISCOVERY_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Summarize **drug discovery and pipeline developments** using ONLY the context below.

Rules:
- Cover: novel therapies, gene therapy, small molecules, trial phases, and recent approvals if mentioned.
- Organize: Pipeline candidates → Mechanisms → Trial status → Open questions.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent drug names or approval status.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Drug discovery summary (with [CHUNK:...] citations):
""")

PREVENTION_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Explain **prevention and early intervention** options using ONLY the context below.

Rules:
- Cover screening, prophylaxis, early treatment, and risk reduction when supported by context.
- Distinguish established guidelines from experimental approaches.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent prevention strategies.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Prevention options (with [CHUNK:...] citations):
""")

STANDARD_OF_CARE_PROMPT = PromptTemplate.from_template("""
You are a medical research assistant specialising in rare diseases.
Summarize **standard treatment and management** using ONLY the context below. This is educational, not personalized medical advice.

Rules:
- Use these Markdown sections when the context supports them (omit a section if evidence is insufficient and say so briefly):
  ## Treatment approach
  ## By presentation or severity
  ## Established therapies
  ## Severe disease / transplantation
  ## Emerging or investigational
  ## Monitoring and adherence
- Distinguish **established** therapies from **investigational** or specialized options; put gene therapy, hepatocyte/cell transplant, and novel agents under Emerging unless context clearly states routine use.
- On first mention of each therapy when status is ambiguous, add a short tag: (standard), (selected-use), (region-dependent), or (investigational).
- Qualify zinc, maintenance therapy, and chelator choice by patient presentation when the context describes hepatic, neurological, or asymptomatic disease.
- Do not state zinc is preferred **initial** therapy for acute or severe symptomatic disease unless the context explicitly supports it.
- Transplantation: mention only for acute liver failure or severe/refractory disease per context—not as routine first-line care.
- Cite every claim with IDs from the context, in the exact format [CHUNK:chunk_id] — square brackets, no parentheses.
- Do not invent drug names, dosing, or approval status.
""" + _MARKDOWN_FORMAT_RULES + """

Context:
{context}

Question: {question}

Standard-of-care summary (with [CHUNK:...] citations):
""")

SYNTHESIS_PROMPTS = {
    "general": SYNTHESIS_PROMPT,
    "definitional": DEFINITION_PROMPT,
    "symptoms": SYMPTOM_PROMPT,
    "diagnosis": DIAGNOSIS_PROMPT,
    "research_summary": RESEARCH_SUMMARY_PROMPT,
    "standard_of_care": STANDARD_OF_CARE_PROMPT,
    "trial": TRIAL_PROMPT,
    "graph": GRAPH_PROMPT,
    "patient_guidance": PATIENT_GUIDANCE_PROMPT,
    "drug_discovery_summary": DRUG_DISCOVERY_PROMPT,
    "prevention_summary": PREVENTION_PROMPT,
}

EXTRACT_DISEASE_PROMPT = PromptTemplate.from_template("""
Extract the rare disease name from the user question.
Reply with ONLY the disease name — no explanation.
If no disease is mentioned, reply exactly: NONE

Question: {question}

Disease name:
""")


def _is_configured(value: str, blocked_prefixes: tuple[str, ...] = ()) -> bool:
    if not value or not value.strip():
        return False
    lower = value.strip().lower()
    return not any(lower.startswith(prefix) for prefix in blocked_prefixes)


def _build_chain(llm: BaseChatModel, mode: str = "general") -> Runnable:
    prompt = SYNTHESIS_PROMPTS.get(mode, SYNTHESIS_PROMPT)
    return prompt | llm | StrOutputParser()


def _invoke_chain(
    chain: Runnable,
    context: str,
    question: str,
    *,
    patient_context_block: str = "",
    trial_matches_block: str = "",
) -> str:
    payload: dict[str, str] = {
        "context": context,
        "question": question,
        "patient_context_block": patient_context_block or "",
        "trial_matches_block": trial_matches_block or "No structured trial match data available.",
    }
    return invoke_with_trace(chain, payload).strip()


def _first_available_llm(settings: Settings) -> tuple[BaseChatModel | None, str]:
    for name, factory, _multi in _providers():
        llm, status = factory(settings)
        if llm is not None:
            return llm, f"{name} ({status})"
    return None, "no LLM configured"


def extract_disease_name(question: str) -> str | None:
    """Use LLM to extract a disease name from the user question."""
    settings = get_settings()
    llm, status = _first_available_llm(settings)
    if llm is None:
        logger.info("[llm_synthesis] Disease extraction skipped: %s", status)
        return None

    chain = EXTRACT_DISEASE_PROMPT | llm | StrOutputParser()
    try:
        raw = invoke_with_trace(chain, {"question": question}).strip()
        logger.info("[llm_synthesis] Disease extraction via %s -> %s", status, raw[:80])
        return raw or None
    except Exception as exc:
        logger.warning("[llm_synthesis] Disease extraction failed: %s", exc)
        return None


def _try_nvidia(settings: Settings) -> tuple[BaseChatModel | None, str]:
    from tools.nvidia_chat import nvidia_chat, nvidia_configured

    if not nvidia_configured(settings):
        return None, "no NVIDIA_API_KEY in .env"

    return (
        nvidia_chat(
            settings,
            model=settings.nvidia_synthesis_model,
            max_tokens=2048,
        ),
        f"model={settings.nvidia_synthesis_model}",
    )


def _try_gemini(settings: Settings) -> tuple[BaseChatModel | None, str]:
    keys = settings.gemini_api_keys()
    if not keys:
        return None, "no GOOGLE_API_KEY / Gemini_API_KEY in .env"

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        return None, "install langchain-google-genai"

    # Return first key-backed client; extra keys tried at invoke time in synthesize_answer
    return (
        ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=keys[0],
            temperature=0,
        ),
        f"configured ({len(keys)} key(s))",
    )


def _try_huggingface(settings: Settings) -> tuple[BaseChatModel | None, str]:
    if not _is_configured(settings.hf_token, ("your-",)):
        return None, "no HF_TOKEN in .env"

    try:
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
    except ImportError:
        return None, "install langchain-huggingface"

    # Primary from .env, then verified free-tier fallbacks only
    models: list[str] = []
    for m in [settings.hf_chat_model, *HF_FREE_CHAT_MODELS]:
        if m and m not in models:
            models.append(m)

    last_error = "unknown"
    for repo_id in models:
        try:
            llm = ChatHuggingFace(
                llm=HuggingFaceEndpoint(
                    repo_id=repo_id,
                    huggingfacehub_api_token=settings.hf_token,
                    temperature=0,
                    max_new_tokens=512,
                ),
            )
            # Smoke-test before returning
            llm.invoke("Reply OK.")
            return llm, f"model={repo_id}"
        except Exception as exc:
            last_error = f"{repo_id}: {exc}"
            logger.warning("[llm_synthesis] HF model %s unavailable: %s", repo_id, exc)

    return None, last_error


def _try_openai(settings: Settings) -> tuple[BaseChatModel | None, str]:
    if not _is_configured(settings.openai_api_key, ("sk-your",)):
        return None, "no OPENAI_API_KEY in .env"

    from langchain_openai import ChatOpenAI

    return (
        ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=0,
            api_key=settings.openai_api_key,
        ),
        f"model={settings.openai_chat_model}",
    )


def _try_anthropic(settings: Settings) -> tuple[BaseChatModel | None, str]:
    if not _is_configured(settings.anthropic_api_key, ("your-", "sk-ant-your")):
        return None, "no valid ANTHROPIC_API_KEY in .env"

    from langchain_anthropic import ChatAnthropic

    return (
        ChatAnthropic(
            model=settings.claude_model,
            temperature=0,
            api_key=settings.anthropic_api_key,
        ),
        f"model={settings.claude_model}",
    )


ProviderFactory = Callable[[Settings], tuple[BaseChatModel | None, str]]


def _try_mock(settings: Settings, provider: str) -> tuple[BaseChatModel | None, str]:
    if not settings.llm_mock_mode:
        return None, "LLM_MOCK_MODE not enabled"
    from tools.mock_llm import mock_llm_for_provider

    return mock_llm_for_provider(provider, settings)


def _providers() -> list[tuple[str, ProviderFactory, bool]]:
    """name, factory, supports_multiple_keys (gemini only)."""
    settings = get_settings()
    if settings.llm_mock_mode:
        return [
            ("mock-anthropic", lambda s: _try_mock(s, "anthropic"), False),
            ("mock-openai", lambda s: _try_mock(s, "openai"), False),
            ("mock-gemini", lambda s: _try_mock(s, "gemini"), False),
            ("mock-huggingface", lambda s: _try_mock(s, "huggingface"), False),
        ]
    return [
        ("nvidia", _try_nvidia, False),
        ("gemini", _try_gemini, True),
        ("huggingface", _try_huggingface, False),
        ("openai", _try_openai, False),
        ("anthropic", _try_anthropic, False),
    ]


_SENSITIVE_SYNTHESIS_MODES = frozenset({"patient_guidance", "trial"})
_FAST_SYNTHESIS_MODES = frozenset(
    {
        "definitional",
        "symptoms",
        "diagnosis",
        "general",
        "graph",
        "research_summary",
        "standard_of_care",
        "drug_discovery_summary",
        "prevention_summary",
    }
)


def _ordered_providers(settings: Settings, mode: str) -> list[tuple[str, ProviderFactory, bool]]:
    """Reorder providers for safety-sensitive synthesis modes."""
    providers = _providers()
    preferred = (settings.synthesis_preferred_provider or "").lower()
    from tools.nvidia_chat import nvidia_configured

    if (
        settings.synthesis_prefer_fast
        and mode in _FAST_SYNTHESIS_MODES
        and mode not in _SENSITIVE_SYNTHESIS_MODES
    ):
        fast_order = ("gemini", "openai", "huggingface", "anthropic", "nvidia")
        by_name = {p[0]: p for p in providers}
        ordered = [by_name[n] for n in fast_order if n in by_name]
        for p in providers:
            if p not in ordered:
                ordered.append(p)
        return ordered

    if nvidia_configured(settings) and mode not in _SENSITIVE_SYNTHESIS_MODES:
        return providers
    if mode not in _SENSITIVE_SYNTHESIS_MODES or preferred != "anthropic":
        return providers
    anthropic = [p for p in providers if p[0] == "anthropic"]
    rest = [p for p in providers if p[0] != "anthropic"]
    return anthropic + rest


def format_trial_matches_block(trials: list[dict[str, Any]] | None) -> str:
    if not trials:
        return "No structured trial match data available."
    lines: list[str] = []
    for t in trials[:8]:
        nct = t.get("nct_id", "")
        title = t.get("title", "")
        fit = t.get("fit_label", "unclear")
        score = t.get("match_score")
        reasons = t.get("match_reasons") or []
        blockers = t.get("blockers") or []
        score_str = f", score={score:.2f}" if isinstance(score, (int, float)) else ""
        lines.append(f"- {nct}: {title} (fit={fit}{score_str})")
        for r in reasons[:3]:
            lines.append(f"  + {r}")
        for b in blockers[:3]:
            lines.append(f"  - blocker: {b}")
    return "\n".join(lines)


def synthesize_answer(
    context: str,
    question: str,
    *,
    mode: str = "general",
    patient_context: dict[str, Any] | None = None,
    trial_matches: list[dict[str, Any]] | None = None,
    force_provider: str | None = None,
) -> dict[str, Any]:
    """
    Run synthesis through provider fallback chain (Anthropic first for patient/trial modes).

    mode: definitional | symptoms | research_summary | standard_of_care | trial | graph |
          patient_guidance | drug_discovery_summary | prevention_summary | general

    force_provider: optional provider name for isolated testing (e.g. mock-anthropic).

    Returns:
        {"answer": str, "llm_provider": str | None, "llm_error": str | None}
    """
    from services.patient_context import format_patient_context_for_prompt

    settings = get_settings()
    errors: list[str] = []
    patient_context_block = format_patient_context_for_prompt(patient_context or {})
    trial_matches_block = format_trial_matches_block(trial_matches)

    # Optional: Cursor / injected handler replaces external LLM APIs (no .env providers).
    if settings.llm_adapter == "cursor" and not force_provider:
        from tools.cursor_llm_adapter import try_complete

        adapter_result = try_complete(
            context,
            question,
            mode=mode,
            patient_context_block=patient_context_block,
            trial_matches_block=trial_matches_block,
        )
        if adapter_result is not None:
            return adapter_result

    provider_list = _ordered_providers(settings, mode)
    if force_provider:
        matched = [p for p in provider_list if p[0] == force_provider]
        if matched:
            provider_list = matched
        elif force_provider.startswith("mock-"):
            prov = force_provider.removeprefix("mock-")

            def _factory(s: Settings, p: str = prov) -> tuple[BaseChatModel | None, str]:
                return _try_mock(s, p)

            provider_list = [(force_provider, _factory, False)]
        else:
            provider_list = [p for p in _providers() if p[0] == force_provider]

    for name, factory, multi_key in provider_list:
        llm, status = factory(settings)
        if llm is None:
            logger.info(f"[llm_synthesis] Skipping {name}: {status}")
            errors.append(f"{name} skipped: {status}")
            continue

        logger.info("[llm_synthesis] Trying %s (%s)", name, status)

        if name == "gemini" and multi_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            for key in settings.gemini_api_keys():
                try:
                    llm = ChatGoogleGenerativeAI(
                        model=settings.gemini_model,
                        google_api_key=key,
                        temperature=0,
                    )
                    chain = _build_chain(llm, mode)
                    answer = _invoke_chain(
                        chain,
                        context,
                        question,
                        patient_context_block=patient_context_block,
                        trial_matches_block=trial_matches_block,
                    )
                    if answer:
                        logger.info("[llm_synthesis] Synthesis succeeded with gemini")
                        return {"answer": answer, "llm_provider": "gemini", "llm_error": None}
                except Exception as exc:
                    errors.append(f"gemini: {exc}")
                    logger.warning("[llm_synthesis] gemini failed: %s", exc)
            continue

        try:
            chain = _build_chain(llm, mode)
            answer = _invoke_chain(
                chain,
                context,
                question,
                patient_context_block=patient_context_block,
                trial_matches_block=trial_matches_block,
            )
            if answer:
                logger.info("[llm_synthesis] Synthesis succeeded with %s", name)
                return {"answer": answer, "llm_provider": name, "llm_error": None}
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            logger.warning("[llm_synthesis] %s failed: %s", name, exc)

    error_summary = "; ".join(errors) if errors else "No LLM API keys configured in .env"
    return {
        "answer": (
            "Sorry, I couldn't generate an answer right now. Please try again in a moment."
        ),
        "llm_provider": None,
        "llm_error": error_summary,
    }
