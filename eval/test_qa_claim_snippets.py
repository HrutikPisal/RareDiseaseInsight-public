"""Backend claim snippet normalization (aligns with frontend qaClaimDisplay)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from tools.medical_qa_checks import is_meaningful_claim_snippet, normalize_claim_snippet

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "qa_unsupported_claims_samples.json"


def test_fixture_meaningful_classification():
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    for row in data["samples"]:
        norm = normalize_claim_snippet(row["raw"])
        got = is_meaningful_claim_snippet(row["raw"])
        assert got == row["expected_meaningful"], row


def test_extend_filters_junk():
    from tools.medical_qa_checks import extend_meaningful_claims

    out: list[str] = []
    extend_meaningful_claims(
        out,
        ["-", "Real sentence about Fabry disease and renal monitoring here."],
    )
    assert len(out) == 1
    assert "Fabry" in out[0]


def test_frontend_qa_claim_display_script():
    proc = subprocess.run(
        ["npx", "--yes", "tsx", "scripts/check-qa-claim-display.ts"],
        cwd=FRONTEND,
        capture_output=True,
        text=True,
        timeout=120,
        shell=True,
    )
    if proc.returncode != 0:
        raise AssertionError((proc.stderr or proc.stdout).strip())
    assert "ok" in proc.stdout
