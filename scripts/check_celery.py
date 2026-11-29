"""Verify Celery broker connectivity and optionally a running worker."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    from config.settings import get_settings
    from dotenv import load_dotenv

    load_dotenv()
    settings = get_settings()
    ok = True

    print("=== Celery check ===\n")
    print(f"REDIS_URL: {settings.redis_url[:40]}...")

    # 1. Broker TCP/SSL connect
    try:
        from kombu import Connection

        with Connection(settings.redis_url) as conn:
            conn.connect()
        print("Broker:     OK  (kombu connect)")
    except Exception as exc:
        ok = False
        print(f"Broker:     FAIL  ({exc})")

    # 2. Worker inspect (optional — needs running worker)
    try:
        from scheduler.cron_jobs import celery_app, ping_task

        inspector = celery_app.control.inspect(timeout=3.0)
        ping = inspector.ping()
        if ping:
            workers = list(ping.keys())
            print(f"Workers:    OK  ({len(workers)} online: {', '.join(workers)})")
            result = ping_task.apply_async()
            try:
                payload = result.get(timeout=15)
                print(f"Ping task:  OK  ({payload})")
            except Exception as exc:
                ok = False
                print(f"Ping task:  FAIL  (queued but no result: {exc})")
        else:
            print("Workers:    WARN  (no workers detected — run scripts/start_workers.ps1)")
    except Exception as exc:
        print(f"Workers:    WARN  (inspect skipped: {exc})")

    print()
    if ok:
        print("Celery broker check passed.")
    else:
        print("Celery check failed — verify REDIS_URL and start workers.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
