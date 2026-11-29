# RareDiseaseInsight — Testing

```bash
# Prefer project venv
pytest tests/ -q
# Plus any eval/ scripts for retrieval grading
```

Focus areas:

| Layer | What to assert |
|-------|----------------|
| Retrieval | Relevant chunks for seed diseases |
| CRAG grader | Insufficient → corrective path |
| Evidence verification | Citations present; verification flags when unsupported |
| Graph | Relationship queries hit graph path |

Avoid committing live API-key-dependent golden files with secrets.

```bash
python -m eval.run_eval --seed-50              # routing
python -m eval.run_eval --seed-50 --retrieval
python scripts/run_e2e_checklist.py --with-api
```
