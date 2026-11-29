# RareDiseaseInsight — Deployment

## Local

Follow root README: venv, `requirements.txt`, vectorstore build scripts, then API + frontend.

Run a **single** uvicorn on `127.0.0.1:8000` (`python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload`). After `git pull` or backend changes, restart that process so routes and `/health` match the code on disk. On Windows, if bind fails with “address already in use”, free port 8000 (see README quick start) before starting again.

## Vector stores

- Chroma local dir / Qdrant — ensure disk and memory sized for corpus
- Rebuild with `build_vectorstore.py` / pipeline scripts after ingest changes

## Git

Remote: `https://github.com/HrutikPisal/RareDiseaseInsight.git` (`main`).

Push only docs / safe code. Exclude secrets, personal PDFs, and accidental large archives unless intentional.
