"""Diagnose Qdrant connectivity (local Docker or Qdrant Cloud)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path when run as `python scripts/check_qdrant_env.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

LOG_PATH = _ROOT / "debug-99b67c.log"


def _dbg(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    # #region agent log
    entry = {
        "sessionId": "99b67c",
        "runId": "diagnose",
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    # #endregion


def _analyze_api_key(key: str) -> dict:
    """Return non-secret metadata about the configured API key."""
    lowered = key.lower()
    is_placeholder = (
        not key
        or "paste" in lowered
        or "your-api-key" in lowered
        or "your_api_key" in lowered
        or key.startswith("********")
    )
    parts = key.split(".") if key else []
    return {
        "length": len(key),
        "is_placeholder": is_placeholder,
        "looks_like_jwt": len(parts) == 3 and key.startswith("eyJ"),
        "jwt_parts": len(parts),
        "has_whitespace": key != key.strip() if key else False,
    }


def main() -> int:
    from config.settings import get_settings
    from db.qdrant_client import build_qdrant_client

    settings = get_settings()
    host = settings.qdrant_host
    port = settings.qdrant_port
    cloud_mode = settings.qdrant_is_cloud
    has_api_key = bool(settings.qdrant_api_key)
    key_meta = _analyze_api_key(settings.qdrant_api_key)

    _dbg(
        "D",
        "check_qdrant_env:config",
        "Qdrant env config",
        {
            "QDRANT_HOST": host,
            "QDRANT_PORT": port,
            "QDRANT_URL_set": bool(settings.qdrant_url_override),
            "QDRANT_API_KEY_set": has_api_key,
            "QDRANT_USE_TLS": settings.qdrant_use_tls,
            "QDRANT_COLLECTION": settings.qdrant_collection,
            "cloud_mode": cloud_mode,
            "resolved_url": settings.qdrant_url if not settings.qdrant_url_override else "(override)",
            "key_meta": key_meta,
        },
    )

    docker_path = shutil.which("docker")
    _dbg(
        "A",
        "check_qdrant_env:docker",
        "docker CLI lookup",
        {"found": bool(docker_path), "path": docker_path},
    )

    sock_ok = False
    if not cloud_mode:
        try:
            with socket.create_connection((host, port), timeout=3):
                sock_ok = True
        except OSError as exc:
            _dbg(
                "B",
                "check_qdrant_env:socket",
                "TCP connect failed",
                {"host": host, "port": port, "error": str(exc)},
            )
        else:
            _dbg("B", "check_qdrant_env:socket", "TCP connect ok", {"host": host, "port": port})

    api_ok = False
    api_error = ""
    collections: list[str] = []
    if cloud_mode or sock_ok:
        try:
            client = build_qdrant_client(settings)
            cols = client.get_collections()
            collections = [c.name for c in cols.collections]
            api_ok = True
            _dbg(
                "F",
                "check_qdrant_env:api",
                "Qdrant API reachable",
                {"collection_count": len(collections), "collections": collections[:5]},
            )
        except Exception as exc:
            api_error = str(exc)
            _dbg("F", "check_qdrant_env:api", "Qdrant API failed", {"error": api_error[:300]})

    print("=== Qdrant environment check ===")
    print(f"Mode:           {'Qdrant Cloud' if cloud_mode else 'Local (Docker)'}")
    print(f"Resolved URL:   {settings.qdrant_url_override or settings.qdrant_url}")
    print(f"API key set:    {'yes' if has_api_key else 'no'}")
    if cloud_mode and has_api_key:
        print(
            f"API key shape:  len={key_meta['length']}, "
            f"jwt={'yes' if key_meta['looks_like_jwt'] else 'no'}, "
            f"placeholder={'yes' if key_meta['is_placeholder'] else 'no'}"
        )
    print(f"Collection:     {settings.qdrant_collection}")

    if cloud_mode:
        print(f"Cloud API:      {'OK' if api_ok else 'FAILED'}")
        if api_ok:
            print(f"Collections:    {collections or '(none yet)'}")
        elif api_error:
            print(f"API error:      {api_error[:200]}")
    else:
        print(f"Docker CLI:     {'FOUND' if docker_path else 'NOT FOUND'}")
        print(f"Qdrant TCP:     {host}:{port} -> {'OPEN' if sock_ok else 'REFUSED'}")
        print(f"Qdrant API:     {'OK' if api_ok else 'FAILED'}")

    print(f"Log written to: {LOG_PATH}")

    if cloud_mode and not has_api_key:
        print("\nPrimary issue: QDRANT_API_KEY is missing for Qdrant Cloud.")
        print("Copy the API key from cloud.qdrant.io -> Cluster -> Data Access -> API Keys")
    elif cloud_mode and key_meta["is_placeholder"]:
        print("\nPrimary issue: QDRANT_API_KEY is still a placeholder.")
        print("Replace it with a real key from Qdrant Cloud -> API Keys.")
    elif cloud_mode and not api_ok and "403" in api_error:
        print("\nPrimary issue: Qdrant rejected the API key (403 Forbidden).")
        print("The cluster URL is reachable, but authentication failed.")
        print("Fix: In Qdrant Cloud -> RareDiseaseInsight -> API Keys:")
        print("  1. Create a NEW API key (full key is shown only once at creation)")
        print("  2. Copy the entire key (starts with eyJ..., three dot-separated parts)")
        print("  3. Paste into .env as QDRANT_API_KEY= with no quotes")
        print("Do NOT use the masked value from the table (********...).")
    elif cloud_mode and not api_ok:
        print("\nPrimary issue: Cannot reach Qdrant Cloud.")
        print("Check QDRANT_URL (must be https://....cloud.qdrant.io:6333) and QDRANT_API_KEY.")
    elif not cloud_mode and not sock_ok:
        print("\nPrimary issue: Local Qdrant is not running.")
        print("Either run: docker compose up -d qdrant")
        print("Or switch to Qdrant Cloud — set QDRANT_URL + QDRANT_API_KEY in .env")

    success = api_ok if cloud_mode else (sock_ok and api_ok)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
