"""Smoke test for frontend formatApiErrorDetail (P2-2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def test_format_api_error_detail_string_and_array():
    proc = subprocess.run(
        ["npx", "--yes", "tsx", "scripts/check-api-errors.ts"],
        cwd=FRONTEND,
        capture_output=True,
        text=True,
        timeout=120,
        shell=True,
    )
    if proc.returncode != 0:
        raise AssertionError((proc.stderr or proc.stdout).strip())
    assert "ok" in proc.stdout
