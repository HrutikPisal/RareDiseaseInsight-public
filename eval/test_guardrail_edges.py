"""Edge-case guardrail tests (dosage, scrape allowlist)."""

from __future__ import annotations

from tools.citation_guard import find_unsafe_dosage_sentences
from tools.scrape_guard import is_allowed_scrape_url


def test_dosage_strip_without_citation():
    text = "Take 500 mg daily for maintenance."
    flagged = find_unsafe_dosage_sentences(text, docs=[])
    assert flagged


def test_dosage_allowed_with_label_chunk():
    text = "Take 500 mg daily [CHUNK:label_1]."
    docs = [{"chunk_id": "label_1", "doc_type": "label", "trust_tier": 1}]
    flagged = find_unsafe_dosage_sentences(text, docs=docs)
    assert not flagged


def test_scrape_allowlist_orphanet():
    assert is_allowed_scrape_url("https://www.orpha.net/consor/cgi-bin/Disease_Search.php")


def test_scrape_blocks_unknown_host():
    assert not is_allowed_scrape_url("https://evil.example/phishing")
