# Orphanet-scale rare disease coverage

## Model

- **Catalog:** `rare_disease_registry` (Postgres) + `data/orphanet/registry_cache.json`, built from 25 featured seeds + `data/rare_disease_dataset_clean.csv`.
- **Featured (25 seeds):** Hybrid Qdrant corpus + live connectors (unchanged pilot path).
- **Catalog (non-featured):** **Live retrieval** — PubMed live + ClinicalTrials/Orphanet connectors; Qdrant skipped.

## Build catalog

```bash
python scripts/build_orphanet_registry.py          # full CSV + seeds
python scripts/build_orphanet_registry.py --csv-limit 500   # smoke
```

## API

- `GET /diseases/search?q=&limit=&offset=&featured_only=` — autocomplete
- `GET /seed-diseases` — featured list (backward compatible)

## Pipeline fields

Responses include `orpha_code`, `catalog_tier` (`featured` | `catalog` | `unknown`), `retrieval_mode` (`live` | `hybrid`), `is_catalog_disease`.

## Settings (`.env`)

| Variable | Default | Meaning |
|----------|---------|---------|
| `SEED_ONLY_MODE` | `false` | Block non-seed (legacy demo wall) |
| `CORPUS_MODE` | `hybrid` | `live_only` skips Qdrant for all |
| `QDRANT_REQUIRES_FEATURED` | `true` | Qdrant only for featured seeds |

## Graph

- **Lazy:** `ensure_disease_graph_node` on resolve when ORPHA known.
- **Batch:** `python -m scripts.build_disease_graph --all-orphanet`

## Eval

```bash
pytest eval/test_disease_registry.py -q
```

Stratified non-featured retrieval cases (9 questions, 3 diseases × 3 intents):

```bash
python -m eval.run_eval --orphanet-catalog --retrieval
```
