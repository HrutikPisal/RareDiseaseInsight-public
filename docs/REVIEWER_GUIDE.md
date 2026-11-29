# Reviewer guide (recruiters & contributors)

Quick orientation for **RareDiseaseInsight** — multi-agent RAG for rare-disease research with citation grounding and post-synthesis evidence verification.

## What to skim first (15–20 min)

| Order | Location | Why |
|-------|----------|-----|
| 1 | [README.md](../README.md) | Run instructions, demo URLs, stack |
| 2 | [docs/architecture.md](architecture.md) + `docs/architecture/01_system_architecture.png` | End-to-end pipeline |
| 3 | [services/orchestrator.py](../services/orchestrator.py) | LangGraph query flow |
| 4 | [services/query_router.py](../services/query_router.py) | Intent / route before retrieval |
| 5 | [agents/evidence_verification_agent.py](../agents/evidence_verification_agent.py) | Post-synthesis QA |
| 6 | [frontend/src/app/page.tsx](../frontend/src/app/page.tsx) | Main query UI |
| 7 | [docs/API.md](API.md) | HTTP surface |

## Tech stack

- **Backend:** Python 3.11, FastAPI, LangGraph-style orchestration, LangChain LLM adapters
- **Frontend:** Next.js, TypeScript, Tailwind
- **Retrieval:** Chroma (local disease index), Qdrant Cloud (seed corpus), live connectors (PubMed, ClinicalTrials, Orphanet, …)
- **Data plane:** Postgres (registry, trials, graph), Redis (cache, Celery)
- **Observability:** Langfuse (optional), admin metrics/traces routes

## Run without full cloud (code review / smoke)

```bash
cp .env.example .env          # minimal vars; many paths fail-open
pip install -r requirements.txt
python -m scripts.smoke_seed_queries --no-llm
pytest eval/ -q               # unit-style eval helpers
```

Full cited answers need `.env` keys for at least one LLM provider plus optional Qdrant/Postgres/Redis (see README and `scripts/check_infra_env.py`).

## Build local retrieval index (optional)

```bash
python build_vectorstore.py   # writes chroma_db/ (gitignored)
```

Offline Qdrant corpus is **not** in this repository (size). Ingestion lives under `scripts/` and `pipelines/`; see [docs/Testing.md](Testing.md).

## What this repo intentionally omits

- Secrets (`.env`, API key files)
- Generated corpora (`data/corpus/`, `data/pubmed/`, `data/html_archive/`)
- Personal planning PDFs and internal QA audit notes
- `node_modules/`, `chroma_db/`, build artifacts

## Author

Hrutik Pisal — portfolio project demonstrating agentic RAG, medical safety checks, and production-style infra integration.