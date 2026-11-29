"""Citation normalize and extract_cited_ids (offline)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.citation_guard import (
    extract_cited_ids,
    find_investigational_presented_as_established,
    normalize_citations,
)


def test_normalize_bare_pubmed_id():
    chunk_map = {"pubmed_31179303": "Wilson treatment text."}
    raw = "Chelation helps [pubmed_31179303]."
    out = normalize_citations(raw, chunk_map)
    assert out == "Chelation helps [CHUNK:pubmed_31179303]."


def test_normalize_leaves_unknown():
    chunk_map = {"pubmed_1": "x"}
    raw = "See [unknown_id] for details."
    assert normalize_citations(raw, chunk_map) == raw


def test_extract_both_formats():
    text = "A [CHUNK:pubmed_1] and B [orphanet_905]."
    ids = extract_cited_ids(text)
    assert ids == ["pubmed_1", "orphanet_905"]


def test_tier2_literature_not_investigational_violation():
    text = "Established chelation is standard therapy [CHUNK:pubmed_1]."
    trust = {"pubmed_1": 2}
    doc_type = {"pubmed_1": "literature"}
    assert find_investigational_presented_as_established(text, trust, doc_type) == []


def test_web_source_investigational_violation():
    text = "This is the standard cure [CHUNK:scrape_abc]."
    trust = {"scrape_abc": 2}
    doc_type = {"scrape_abc": "web"}
    hits = find_investigational_presented_as_established(text, trust, doc_type)
    assert len(hits) == 1


if __name__ == "__main__":
    test_normalize_bare_pubmed_id()
    test_normalize_leaves_unknown()
    test_extract_both_formats()
    test_tier2_literature_not_investigational_violation()
    test_web_source_investigational_violation()
    print("ok")
