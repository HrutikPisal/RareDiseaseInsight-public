# RareDiseaseInsight

Multi-agent RAG for rare disease research: route the question, retrieve from Chroma + Qdrant + live connectors + Postgres graph, synthesize with citations, then **EvidenceVerificationAgent** post-synthesis checks. **25 featured seed diseases** have an offline Qdrant corpus; **Orphanet-scale catalog** diseases resolve via registry and live-first retrieval. See [docs/orphanet-scaleout.md](docs/orphanet-scaleout.md).

Full design: [docs/architecture.md](docs/architecture.md). Visual overview: [docs/architecture/01_system_architecture.png](docs/architecture/01_system_architecture.png) (copy in [pictures/system_architecture.png](pictures/system_architecture.png)).

---

## Prerequisites

- **Python 3.11+** and **Node.js 18+**
- **Cloud (full stack):** Qdrant Cloud, Upstash Redis, Postgres (e.g. Neon) — trials, watchlist, digests, disease registry
- **Local:** Chroma disease index under `chroma_db/` (built from project scripts; see docs)
- **API keys:** configure in `.env` from [`.env.example`](.env.example) — LLM (NVIDIA / OpenAI / Anthropic as needed), Qdrant, Redis, Postgres, optional Langfuse
- **PubMed:** `YOUR_EMAIL` (and optional `NCBI_API_KEY`) in `.env`
- **Optional:** Celery worker + beat for watchlist digests (`REDIS_URL`); Docker only if you use [docker/](docker/) compose deploys

---

## Quick start

```bash
git clone https://github.com/HrutikPisal/RareDiseaseInsight-public.git
cd RareDiseaseInsight-public
cp .env.example .env   # fill in values — see .env.example comments
pip install -r requirements.txt
```

**API** — stop any process already on port **8000** (Windows: `netstat -ano | findstr ":8000"`, then `taskkill /F /PID <pid>` if needed):

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend:**

```bash
cd frontend && npm install && npm run dev
```

Open http://localhost:3000 · API docs http://127.0.0.1:8000/docs

Windows shortcut: `powershell -File scripts/start_dev.ps1` (add `-WithWorkers` for Celery).

After `git pull`, **restart uvicorn** so new routes and `/health` fields load.

---

## Demo surfaces

| Surface | URL |
|---------|-----|
| Query UI | http://localhost:3000 |
| Trials | http://localhost:3000/trials |
| Watchlist | http://localhost:3000/watchlist |
| Status | http://localhost:3000/status |
| Admin traces | http://localhost:3000/admin/traces |
| OpenAPI | http://127.0.0.1:8000/docs |
| Disease search | `GET /diseases/search?q=` · counts in `GET /health` |

**Smoke:** featured disease (e.g. Fabry) → cited answer; catalog disease → resolves + live sources; `/status` shows Chroma, Qdrant, `catalog_diseases`, infra flags.

```bash
curl http://127.0.0.1:8000/health
python -m scripts.smoke_seed_queries --no-llm
```

Eval and corpus build: [docs/Testing.md](docs/Testing.md).

---

## Configuration

Copy [`.env.example`](.env.example) to `.env` and set variables there. Do not commit `.env`.

This public tree ships **seed metadata and scripts**, not full offline corpora. After clone, build Chroma locally (`build_vectorstore.py`) and/or point at Qdrant Cloud; ingest helpers live under `scripts/` (see [docs/Testing.md](docs/Testing.md)).

API responses use `evidence_verification_skipped`, `verification_flags`, `verification_check_results`, and `verification_status` on query payloads.

---

## Developer infrastructure

| Service | Role |
|---------|------|
| **Qdrant Cloud** | Featured-seed vector corpus |
| **Upstash Redis** | Watchlist, caches, Celery broker |
| **Postgres** | Trials, document registry, Orphanet registry, graph entities |

1. Set `QDRANT_*`, `REDIS_URL`, `POSTGRES_URL` in `.env` (see `.env.example`).
2. Verify: `python scripts/check_infra_env.py`
3. Optional backfill: `python -m scripts.backfill_postgres_from_corpus`
4. Workers: `powershell -File scripts/start_workers.ps1` · `python scripts/check_celery.py`

Celery (via Redis): ingest (`POST /ingest/{disease}?async_mode=true`), digests (`POST /digest/{disease}`), scheduled watchlist checks and nightly scrape beat.

Deploy notes: [docs/Deployment.md](docs/Deployment.md).

---

## Project structure

```
Rare Disease Agent/
├── api/                    # FastAPI entry (main.py, admin metrics/traces, feedback)
├── agents/                 # Scraper, Research, Clinical, EvidenceVerification, …
├── services/               # orchestrator.py (LangGraph), query_router, disease_registry, …
├── tools/                  # llm_synthesis, citation_guard, medical_qa_checks, …
├── connectors/             # PubMed, ClinicalTrials.gov, Orphanet, NORD, FDA, arXiv
├── config/                 # settings.py, agent_models.py
├── db/                     # Qdrant, Postgres, Redis clients; schema.sql
├── observability/          # Langfuse instrumentation, agent metrics store
├── pipelines/              # Ingest, chunking, contextualize, RAPTOR, prevector
├── scheduler/              # Celery digest_jobs, cron_jobs
├── eval/                   # run_eval.py, golden/seed fixtures, pytest helpers
├── scripts/                # start_dev.ps1, orphanet registry, smoke, infra checks
├── frontend/               # Next.js — src/app/, src/components/, src/services/api.ts
├── data/                   # seed list, disease CSVs, ontology, orphanet cache (rebuild corpus via scripts)
├── docs/                   # Architecture, testing, deployment, scale-out
├── chroma_db/              # Local Chroma disease index (generated)
├── docker/                 # Container definitions
├── build_vectorstore.py    # Chroma build helper
├── .env.example
└── requirements.txt
```

---

## Documentation

| Doc | Topic |
|-----|--------|
| [docs/architecture.md](docs/architecture.md) | Pipeline, agents, CRAG, observability |
| [docs/orphanet-scaleout.md](docs/orphanet-scaleout.md) | Catalog registry, live retrieval |
| [docs/API.md](docs/API.md) | HTTP surface overview |
| [docs/Testing.md](docs/Testing.md) | pytest, eval tiers, E2E |
| [docs/Deployment.md](docs/Deployment.md) | Local + git remote |
| [docs/REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md) | Recruiter / code-review tour |

Langfuse: set keys in `.env`; admin UI at `/admin/traces` when `ADMIN_API_KEY` is set.

---

## Disclaimer

This system is for research and educational purposes only and does not replace professional medical advice. Always consult a qualified healthcare professional for medical decisions.

---

*Built by Hrutik Pisal — AI Engineer*
