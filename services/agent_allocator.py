"""Map query routes to which agents run and how research/synthesis behave."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from services.query_router import RouteType

ResearchMode = Literal["full", "corpus_only", "live_priority"]
SynthesisMode = Literal[
    "definitional",
    "symptoms",
    "diagnosis",
    "research_summary",
    "standard_of_care",
    "trial",
    "graph",
    "general",
    "patient_guidance",
    "drug_discovery_summary",
    "prevention_summary",
]


@dataclass(frozen=True)
class AgentPlan:
    """Which agents to invoke for a resolved query."""

    route: RouteType
    run_scraper: bool
    run_research: bool
    research_mode: ResearchMode
    run_graph: bool
    run_crag: bool
    run_clinical: bool
    synthesis_mode: SynthesisMode
    skip_synthesis: bool = False
    force_evidence_verification: bool = False

    def active_agents(self) -> list[str]:
        agents = ["orchestrator"]
        if self.run_scraper:
            agents.append("ScraperAgent")
        if self.run_research:
            agents.append("ResearchAgent")
        if self.run_graph:
            agents.append("GraphRetrieval")
        if self.run_clinical:
            agents.append("ClinicalAgent")
        if not self.skip_synthesis:
            agents.extend(["Synthesis", "EvidenceVerificationAgent"])
        return agents


def allocate_agents(route: RouteType, *, disease_resolved: bool) -> AgentPlan:
    """Return agent plan from query route and disease resolution status."""

    if route == "needs_clarification" or not disease_resolved:
        return AgentPlan(
            route=route if route == "needs_clarification" else "needs_clarification",
            run_scraper=False,
            run_research=False,
            research_mode="corpus_only",
            run_graph=False,
            run_crag=False,
            run_clinical=False,
            synthesis_mode="general",
            skip_synthesis=True,
        )

    if route == "needs_patient_guidance":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="live_priority",
            run_graph=False,
            run_crag=True,
            run_clinical=True,
            synthesis_mode="patient_guidance",
            force_evidence_verification=True,
        )

    if route == "needs_drug_discovery":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="live_priority",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="drug_discovery_summary",
        )

    if route == "needs_prevention_options":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="live_priority",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="prevention_summary",
        )

    if route == "needs_literature_retrieval":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="live_priority",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="research_summary",
        )

    if route == "needs_treatment_soc":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="full",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="standard_of_care",
            force_evidence_verification=True,
        )

    if route == "needs_symptom_explanation":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="corpus_only",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="symptoms",
            force_evidence_verification=True,
        )

    if route == "needs_diagnosis_explanation":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="corpus_only",
            run_graph=False,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="diagnosis",
            force_evidence_verification=True,
        )

    if route == "needs_trial_match_v2":
        return AgentPlan(
            route=route,
            run_scraper=True,
            run_research=True,
            research_mode="full",
            run_graph=False,
            run_crag=True,
            run_clinical=True,
            synthesis_mode="trial",
        )

    if route == "needs_graph_retrieval":
        return AgentPlan(
            route=route,
            run_scraper=False,
            run_research=True,
            research_mode="corpus_only",
            run_graph=True,
            run_crag=True,
            run_clinical=False,
            synthesis_mode="graph",
        )

    # cached_disease_answer — definitional / overview
    from config.settings import get_settings

    light = get_settings().cached_route_light_research
    return AgentPlan(
        route=route,
        run_scraper=False,
        run_research=True,
        research_mode="corpus_only",
        run_graph=False,
        run_crag=not light,
        run_clinical=False,
        synthesis_mode="definitional",
    )
