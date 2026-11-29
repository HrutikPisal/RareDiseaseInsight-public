# RareDiseaseInsight — Architecture Specification

## Diagrams

Visual overview (light-theme flow; layout aligned with `pictures/69a8de06-2a5b-47be-90f3-66a35e34b4c0.jfif`, labels from this repo):

![System architecture](architecture/01_system_architecture.png)

Regenerate: `python scripts/generate_architecture_diagrams.py` (also writes `pictures/system_architecture.png`).

Additional diagrams: `architecture/02_query_pipeline_flow.png`, `03_ingestion_and_jobs.png`, `04_end_to_end_sequence.png`.

---

## Agent vs Service Filter

A component is an **agent** only if it performs multi-step reasoning with branching decisions:

**plan → act → observe → replan**

If the flow is **fetch → parse → store** with no judgment calls, it is a **service**, not an agent.

| Component | Role | Rationale |
|---|---|---|
| **ResearchAgent** | Agent | Qdrant + connector fetch, reformulation on thin results |
| **ScraperAgent** | Agent | Catalog-aware URL scrape; corpus fallback for featured seeds |
| **ClinicalAgent** | Agent (v2) | Trial surfacing + eligibility fit scoring vs patient context |
| **EvidenceVerificationAgent** | Agent | Citation verification, patient-safety rules, optional claim verify |
| **RetrievalAgent** | Alias | Delegates to ResearchAgent (backward compatibility) |
| **Connectors** (PubMed, ClinicalTrials, Orphanet) | Service | Deterministic API fetch + normalize |
| **Ingestion pipeline** | Service | Hash dedup, chunk, embed, store |
| **Intent planner** | Service | Hybrid regex + Haiku when confidence is low |
| **LLM synthesis** | Service | Single generation call — mode-specific prompts |
| **CRAG / graph retrieval** | Service | Pre-synthesis grading + Postgres adjacency path |
| **Monitor / digests** | Service | Celery cron re-runs pipeline; MonitorAgent deprecated |

## System Layers (current)

```
User Interface (Next.js + FastAPI + document upload)
        │
Intent planner + Query Router (9 routes)
        │
   parse_query + patient_context + disease resolve (Orphanet registry ORPHA + catalog_tier)
        │
   Agent allocator → retrieve (Scraper, Research, Graph, Clinical; live-first for catalog tier)
        │
   CRAG grade → corrective_retrieve (optional loop)
        │
   Synthesis (single LLM call, mode-specific)
        │
   EvidenceVerificationAgent (citation verify, hallucination guard)
        │
   Response (+ trial_matches, patient_context, verification_flags)
```

## Query Routing (9 routes)

| Route | Example | Agents / action |
|---|---|---|
| `cached_disease_answer` | "What is Fabry disease?" | Chroma + Scraper; definitional synthesis |
| `needs_symptom_explanation` | "Wilson disease symptoms" | Scraper + Research (corpus); symptoms synthesis |
| `needs_literature_retrieval` | "Recent Wilson treatments" | Research live + CRAG; research_summary |
| `needs_trial_match_v2` | "Recruiting trials for ALS" | Research + ClinicalAgent; trial synthesis |
| `needs_graph_retrieval` | "Diseases sharing GLA gene" | Graph retrieval; graph synthesis |
| `needs_patient_guidance` | "My child has DMD — what now?" | Full stack + Clinical; patient_guidance |
| `needs_drug_discovery` | "Gene therapy pipeline for SMA" | Research live; drug_discovery_summary |
| `needs_prevention_options` | "Prevention for NPC carriers" | Research live; prevention_summary |
| `needs_clarification` | Ambiguous / no disease | Clarification response, skip retrieval |

## LLM Model Assignment

| Component | Model | Config |
|---|---|---|
| Patient / trial synthesis | Claude Sonnet 4.6 (preferred) | `CLAUDE_MODEL`, `SYNTHESIS_PREFERRED_PROVIDER=anthropic` |
| Intent planner | Claude Haiku | `HAIKU_MODEL` |
| Eligibility parsing | Claude Haiku | `HAIKU_MODEL` |
| Evidence claim verify (optional) | Claude Haiku | `EVIDENCE_VERIFICATION_CLAIM_VERIFY=true` |
| CRAG LLM grade (optional) | Haiku or embeddings | `CRAG_LLM_GRADE=false` default |
| Embeddings | PubMedBERT | `EMBEDDING_MODEL` |

Synthesis fallback order (non-sensitive modes): Gemini → HuggingFace → OpenAI → Anthropic.

## Document Envelope

Every document entering the vector store uses a consistent metadata envelope (`models/document_envelope.py`):

| Field | Description |
|---|---|
| `source` | `pubmed`, `clinicaltrials`, `orphanet`, `nord`, `fda`, `web`, `disease_registry` |
| `source_id` | Native ID (PMID, NCT, ORPHA code) |
| `trust_tier` | 1 (registry), 2 (peer-reviewed), 3 (open web) |
| `text` | Chunk body |

## Eval Harness

| Command | Purpose |
|---|---|
| `python -m eval.run_eval --seed-50 --retrieval` | 50-question routing + retrieval |
| `python -m eval.run_eval --trial-eligibility` | ClinicalAgent v2 fit scoring (12 cases) |
| `python scripts/run_e2e_checklist.py --with-api` | Full tiered E2E (~6 min) |
| `python scripts/run_e2e_checklist.py --live-patient` | Live patient/trial product routes |

Target: measurable <2% hallucination rate on live patient sample; routing 50/50 on seed eval.

## Storage

- **Chroma:** ~11k disease index (name resolution)
- **Qdrant:** 25 seed disease literature chunks
- **Postgres:** trials, documents, entity graph, ingestion audit
- **Redis:** HTML cache, watchlists, digests, eligibility parse cache

## Observability (Langfuse + agent metrics)

Each query trace includes metadata: `query_route`, `synthesis_mode`, `llm_provider`, `duration_ms`. Compare patient vs trial routes in Langfuse Cloud filtered by trace output fields.

**Per-agent metrics** are captured for ResearchAgent, ClinicalAgent, EvidenceVerificationAgent, and Synthesis via `instrument_agent_run()`. Each `/query` response includes:

- `agent_metrics` — duration, success, LLM model, quality counters (merged chunks, trial fit, hallucination rate)
- `agent_model_config` — canonical model assignment from `config/agent_models.py`

Rolling metrics are stored in Redis (`MetricsStore`) and exposed via admin API:

| Endpoint | Description |
|----------|-------------|
| `GET /admin/metrics/agents/models` | Model registry per agent |
| `GET /admin/metrics/agents/rollup` | p50/p95 latency, success rate, quality means |
| `GET /admin/metrics/agents/{name}/runs` | Recent runs for one agent |

**Benchmarks:** `python scripts/run_agent_benchmarks.py` or `python -m eval.run_eval --agent-benchmarks`

Admin UI: `/admin/traces` (requires `ADMIN_API_KEY`).
