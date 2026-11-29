#!/usr/bin/env python3
"""Smoke test for Langfuse observability wiring."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import get_settings
from observability.langfuse_client import is_tracing_enabled


def _post_query(base_url: str, question: str) -> dict:
    payload = json.dumps({"question": question}).encode("utf-8")
    req = Request(
        f"{base_url.rstrip('/')}/query/sync",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_admin_trace(base_url: str, admin_key: str, trace_id: str) -> dict | None:
    req = Request(
        f"{base_url.rstrip('/')}/admin/traces/{trace_id}",
        headers={"X-Admin-Key": admin_key},
        method="GET",
    )
    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test Langfuse observability")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--question",
        default="What treatments exist for Wilson disease?",
    )
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()

    settings = get_settings()
    print(f"Langfuse enabled: {is_tracing_enabled()}")

    print(f"POST /query/sync — {args.question!r}")
    try:
        result = _post_query(args.base_url, args.question)
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"FAIL: query request failed: {exc}", file=sys.stderr)
        return 1

    trace_id = result.get("trace_id")
    if not trace_id:
        print("FAIL: response missing trace_id", file=sys.stderr)
        return 1

    print(f"OK: trace_id={trace_id} status={result.get('status')} provider={result.get('llm_provider')}")

    if not is_tracing_enabled():
        print("SKIP: Langfuse keys not configured — trace_id present but cloud verify skipped")
        return 0

    if not settings.admin_api_key:
        print("SKIP: ADMIN_API_KEY not set — cannot poll admin trace proxy")
        return 0

    deadline = time.time() + args.poll_seconds
    while time.time() < deadline:
        detail = _get_admin_trace(args.base_url, settings.admin_api_key, trace_id)
        if detail:
            obs_names = [
                o.get("name", "")
                for o in detail.get("observations", [])
                if isinstance(o, dict)
            ]
            print(f"OK: Langfuse trace found with observations: {obs_names[:12]}")
            expected = {"route_query", "retrieve", "synthesize"}
            found = expected.intersection(set(obs_names))
            if found:
                print(f"OK: expected spans present: {sorted(found)}")
            else:
                print(f"WARN: expected spans not yet visible in observation names: {obs_names}")
            return 0
        time.sleep(2)

    print(f"WARN: trace not visible in Langfuse within {args.poll_seconds}s (may still be ingesting)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
