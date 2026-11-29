"""Offline normalize checks for new connectors (no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connectors.arxiv import ArxivConnector
from connectors.fda_orphan import FdaOrphanConnector
from connectors.base import ConnectorQuery


def test_fda_normalize_indications():
    raw = [
        {
            "set_id": "abc-123",
            "openfda": {"brand_name": ["TestDrug"], "generic_name": ["testium"]},
            "indications_and_usage": ["For Wilson disease chelation therapy."],
        }
    ]
    query = ConnectorQuery(disease_name="Wilson disease", max_results=5)
    envs = FdaOrphanConnector().normalize(raw, query)
    assert len(envs) == 1
    assert envs[0].source == "fda"
    assert "Wilson" in envs[0].text


def test_arxiv_normalize():
    raw = [
        {
            "id": "http://arxiv.org/abs/2301.00001",
            "title": "Fabry disease models",
            "summary": "Study of Fabry disease pathology.",
            "published": "2023-01-01T00:00:00Z",
        }
    ]
    query = ConnectorQuery(disease_name="Fabry disease", max_results=5)
    envs = ArxivConnector().normalize(raw, query)
    assert len(envs) == 1
    assert envs[0].source == "arxiv"


if __name__ == "__main__":
    test_fda_normalize_indications()
    test_arxiv_normalize()
    print("connector normalize tests ok")
