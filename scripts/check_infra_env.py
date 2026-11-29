"""Verify cloud/local infrastructure: Qdrant, Redis, Postgres."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    from config.settings import get_settings

    settings = get_settings()
    ok = True

    print("=== RareDiseaseInsight infrastructure check ===\n")

    # Qdrant
    try:
        from db.qdrant_client import QdrantStore

        qdrant = QdrantStore()
        q_count = qdrant.count()
        print(f"Qdrant:     OK  (points={q_count}, cloud={settings.qdrant_is_cloud})")
    except Exception as exc:
        ok = False
        print(f"Qdrant:     FAIL  ({exc})")

    # Redis
    if settings.redis_url.startswith("redis://") and "upstash" in settings.redis_url.lower():
        print(
            "Redis:      WARN  (REDIS_URL is redis:// but host looks like Upstash — use rediss://)"
        )
    try:
        from db.redis_client import RedisStore

        redis_ok = RedisStore().ping()
        if redis_ok:
            print(f"Redis:      OK  ({settings.redis_url[:40]}...)")
        else:
            ok = False
            print("Redis:      FAIL  (ping returned false)")
    except Exception as exc:
        ok = False
        print(f"Redis:      FAIL  ({exc})")

    # Postgres
    try:
        import importlib.util

        psycopg_spec = importlib.util.find_spec("psycopg")
        # #region agent log
        import json
        import time

        _dbg = Path(__file__).resolve().parents[1] / "debug-99b67c.log"
        try:
            with _dbg.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "sessionId": "99b67c",
                            "hypothesisId": "H1",
                            "location": "check_infra_env",
                            "message": "psycopg_find_spec",
                            "data": {
                                "found": psycopg_spec is not None,
                                "python": sys.executable,
                                "postgres_url_set": bool(settings.postgres_url),
                            },
                            "timestamp": int(time.time() * 1000),
                        }
                    )
                    + "\n"
                )
        except OSError:
            pass
        # #endregion

        from db.postgres_client import PostgresStore

        pg = PostgresStore()
        if pg.ping():
            pg.ensure_schema()
            seeds = pg.count_seed_diseases()
            trials = pg.count_trials()
            docs = pg.count_documents()
            print(
                f"Postgres:   OK  (seeds={seeds}, trials={trials}, documents={docs})"
            )
        else:
            ok = False
            if psycopg_spec is None:
                print("Postgres:   FAIL  (psycopg not installed — run: pip install \"psycopg[binary]>=3.2\")")
            else:
                print("Postgres:   FAIL  (ping returned false — check POSTGRES_URL)")
    except Exception as exc:
        ok = False
        print(f"Postgres:   FAIL  ({exc})")

    print()
    if ok:
        print("All infrastructure checks passed.")
    else:
        print("One or more checks failed. Set QDRANT_*, REDIS_URL, POSTGRES_URL in .env")
        print("See README 'Complete Infra Setup (Cloud)' for Upstash + Neon setup.")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
