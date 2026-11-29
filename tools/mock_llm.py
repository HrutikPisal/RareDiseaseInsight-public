"""
Deterministic mock LLM responses for offline provider testing.

Simulates Gemini, Hugging Face, OpenAI, and Anthropic synthesis styles without
calling external APIs. Enable with LLM_MOCK_MODE=true.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_CHUNK_RE = re.compile(r"\[CHUNK:([a-zA-Z0-9_\-]+)\]")
_CONTEXT_MARKER = "Context:"
_QUESTION_MARKERS = ("Question:", "User question:")


def _extract_from_prompt(text: str) -> tuple[str, str, list[str]]:
    """Pull context, question, and chunk IDs from a formatted synthesis prompt."""
    context = ""
    question = ""
    if _CONTEXT_MARKER in text:
        after_ctx = text.split(_CONTEXT_MARKER, 1)[1]
        for marker in _QUESTION_MARKERS:
            if marker in after_ctx:
                context, question = after_ctx.split(marker, 1)
                question = question.split("\n\n", 1)[0].strip()
                break
        else:
            context = after_ctx
    chunk_ids = _CHUNK_RE.findall(context)
    return context.strip(), question.strip(), chunk_ids


def _cite(chunk_ids: list[str], index: int = 0) -> str:
    if not chunk_ids:
        return ""
    cid = chunk_ids[min(index, len(chunk_ids) - 1)]
    return f" [CHUNK:{cid}]"


def _detect_mode(question: str, context: str, prompt_text: str = "") -> str:
    p = prompt_text.lower()
    if "explain **what this disease is**" in p or "disease explanation (with" in p:
        return "definitional"
    if "symptoms and clinical presentation" in p or "symptom overview (with" in p:
        return "symptoms"
    if "summarize the **latest research**" in p or "latest research summary (with" in p:
        return "research_summary"
    if "summarize **clinical trials**" in p or "trial summary (with" in p:
        return "trial"
    if "patient guidance" in p or "patient-friendly guidance" in p:
        return "patient_guidance"

    q = question.lower()
    if "trial" in q or "recruiting" in q:
        return "trial"
    if "symptom" in q or "signs" in q:
        return "symptoms"
    if "latest" in q or "research" in q:
        return "research_summary"
    if "what is" in q or "define" in q:
        return "definitional"
    if "my " in q or "should i" in q:
        return "patient_guidance"
    return "general"


def _mock_answer(provider: str, mode: str, question: str, chunk_ids: list[str]) -> str:
    """Provider-specific mock answers — all grounded in supplied chunk IDs."""
    c0 = _cite(chunk_ids, 0)
    c1 = _cite(chunk_ids, 1)

    templates: dict[str, dict[str, str]] = {
        "anthropic": {
            "definitional": (
                f"Fabry disease is a rare X-linked lysosomal storage disorder caused by "
                f"GLA gene mutations, leading to globotriaosylceramide accumulation.{c0} "
                f"It affects multiple organs including the heart, kidneys, and nervous system.{c1} "
                f"Prevalence is approximately 1 in 40,000 to 1 in 117,000 live births."
            ),
            "symptoms": (
                f"Common symptoms include acroparesthesia (burning pain in hands and feet), "
                f"angiokeratomas, corneal verticillata, and progressive renal and cardiac involvement.{c0} "
                f"Onset varies from childhood to adulthood depending on phenotype.{c1}"
            ),
            "research_summary": (
                f"Recent research highlights enzyme replacement therapy (ERT) with agalsidase "
                f"alfa/beta as standard of care, with ongoing trials for oral chaperone therapy "
                f"(migalastat) and gene therapy approaches.{c0} "
                f"Long-term outcomes data continue to support early treatment initiation.{c1}"
            ),
            "trial": (
                f"Active trials include gene therapy studies (NCT04174157) and novel ERT formulations.{c0} "
                f"Recruiting studies focus on pediatric populations and treatment-naive patients.{c1}"
            ),
            "patient_guidance": (
                f"For patients with Fabry disease, discuss enzyme replacement therapy with a "
                f"metabolic specialist.{c0} Regular monitoring of kidney function and cardiac "
                f"status is recommended.{c1} This information is educational, not medical advice."
            ),
            "general": (
                f"Based on the retrieved context, Fabry disease is a treatable lysosomal disorder "
                f"with established ERT options.{c0}{c1}"
            ),
        },
        "openai": {
            "definitional": (
                f"**Overview:** Fabry disease is an inherited lysosomal storage disorder.{c0}\n"
                f"**Cause:** GLA gene mutations reduce alpha-galactosidase A activity.{c1}\n"
                f"**Features:** Neuropathic pain, skin lesions, and organ damage."
            ),
            "symptoms": (
                f"Key symptoms: (1) neuropathic pain, (2) hypohidrosis, (3) gastrointestinal "
                f"symptoms, (4) cardiac and renal complications.{c0}{c1}"
            ),
            "research_summary": (
                f"Summary of latest findings:\n"
                f"- ERT remains first-line therapy{c0}\n"
                f"- Gene therapy trials show early promise{c1}\n"
                f"- Biomarker research is advancing."
            ),
            "trial": (
                f"Relevant trials: recruiting gene therapy and ERT extension studies.{c0} "
                f"Check eligibility with your care team.{c1}"
            ),
            "patient_guidance": (
                f"Recommend consulting a genetic counselor and metabolic specialist.{c0} "
                f"Treatment options include ERT; individual eligibility varies.{c1}"
            ),
            "general": f"Fabry disease: rare lysosomal disorder with available treatments.{c0}{c1}",
        },
        "gemini": {
            "definitional": (
                f"Fabry disease is a rare genetic disorder where fatty substances build up in the body "
                f"due to GLA enzyme deficiency.{c0} It mainly affects the heart, kidneys, and nerves.{c1}"
            ),
            "symptoms": (
                f"Symptoms include burning pain in extremities, skin spots (angiokeratomas), "
                f"and reduced sweating.{c0} Heart and kidney problems may develop over time.{c1}"
            ),
            "research_summary": (
                f"Latest research focuses on enzyme replacement, oral chaperone therapy, and gene "
                f"therapy trials.{c0} Early treatment improves long-term outcomes.{c1}"
            ),
            "trial": (
                f"Clinical trials are recruiting for gene therapy and novel ERT agents.{c0} "
                f"See trial listings for phase and eligibility.{c1}"
            ),
            "patient_guidance": (
                f"Patients should work with a specialist team for Fabry disease management.{c0} "
                f"ERT may be appropriate depending on individual factors.{c1}"
            ),
            "general": f"Fabry disease is a treatable rare genetic condition.{c0}{c1}",
        },
        "huggingface": {
            "definitional": (
                f"Fabry disease is a lysosomal storage disorder from GLA mutations.{c0} "
                f"It causes pain and organ damage.{c1}"
            ),
            "symptoms": (
                f"Main symptoms: pain in hands/feet, skin lesions, kidney and heart issues.{c0}{c1}"
            ),
            "research_summary": (
                f"Recent studies show ERT helps patients.{c0} New gene therapy trials running.{c1}"
            ),
            "trial": f"Trials open for Fabry gene therapy.{c0}{c1}",
            "patient_guidance": f"See a specialist about ERT options.{c0}{c1}",
            "general": f"Fabry disease: rare genetic disorder.{c0}",
        },
    }

    provider_templates = templates.get(provider, templates["anthropic"])
    body = provider_templates.get(mode, provider_templates["general"])

    if not chunk_ids:
        body = "I could not find sufficient evidence in the retrieved context."

    header = f"[mock-{provider}] "
    if question and len(question) < 120:
        return header + body
    return header + body


class MockChatModel(BaseChatModel):
    """LangChain-compatible mock chat model for a named provider."""

    provider: str = "anthropic"
    model_name: str = "mock-model"

    @property
    def _llm_type(self) -> str:
        return f"mock-{self.provider}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = messages[-1].content if messages else ""
        if not isinstance(text, str):
            text = str(text)
        context, question, chunk_ids = _extract_from_prompt(text)
        mode = _detect_mode(question, context, text)
        answer = _mock_answer(self.provider, mode, question, chunk_ids)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"provider": self.provider, "model_name": self.model_name}


def mock_llm_for_provider(provider: str, settings: Any) -> tuple[MockChatModel | None, str]:
    """Factory matching llm_synthesis provider interface."""
    model_map = {
        "gemini": getattr(settings, "gemini_model", "gemini-2.0-flash"),
        "huggingface": getattr(settings, "hf_chat_model", "microsoft/Phi-3-mini-4k-instruct"),
        "openai": getattr(settings, "openai_chat_model", "gpt-4o-mini"),
        "anthropic": getattr(settings, "claude_model", "claude-sonnet-4-6"),
    }
    if provider not in model_map:
        return None, f"unknown mock provider: {provider}"
    return (
        MockChatModel(provider=provider, model_name=f"mock/{model_map[provider]}"),
        f"mock model={model_map[provider]}",
    )
