#!/usr/bin/env python3
"""Load rare-disease catalog into Postgres + JSON cache (seeds + clean CSV)."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from db.postgres_client import PostgresStore
from services.seed_loader import load_seed_diseases

logger = logging.getLogger(__name__)
CACHE_PATH = ROOT / "data" / "orphanet" / "registry_cache.json"
CSV_PATH = ROOT / "data" / "rare_disease_dataset_clean.csv"


def _parse_synonyms(raw: str) -> list[str]:
    if not raw or (isinstance(raw, float) and pd.isna(raw)):
        return []
    parts = re.split(r"[|;]", str(raw))
    return [p.strip() for p in parts if p.strip()]


def build_entries(*, csv_limit: int | None = None) -> list[dict]:
    featured_names = {s["canonical_name"].lower() for s in load_seed_diseases()}
    entries: dict[str, dict] = {}

    for seed in load_seed_diseases():
        name = seed["canonical_name"].strip()
        entries[name.lower()] = {
            "canonical_name": name,
            "orpha_code": seed.get("orpha_code") or None,
            "synonyms": list(seed.get("synonyms") or []),
            "category": seed.get("category", ""),
            "is_featured": True,
            "source": "seed",
        }

    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        n = 0
        for _, row in df.iterrows():
            if csv_limit is not None and n >= csv_limit:
                break
            name = str(row.get("Disease Name", "")).strip()
            if not name or name.lower() in entries:
                continue
            entries[name.lower()] = {
                "canonical_name": name,
                "orpha_code": None,
                "synonyms": _parse_synonyms(row.get("Synonyms", "")),
                "category": "",
                "is_featured": name.lower() in featured_names,
                "source": "csv",
            }
            n += 1

    return list(entries.values())


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Build rare_disease_registry from seeds + CSV")
    parser.add_argument("--csv-limit", type=int, default=None, help="Limit CSV rows (dev smoke)")
    parser.add_argument("--skip-postgres", action="store_true")
    args = parser.parse_args()

    entries = build_entries(csv_limit=args.csv_limit)
    logger.info("Prepared %d registry entries", len(entries))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps({"version": 1, "count": len(entries), "diseases": entries}, indent=0),
        encoding="utf-8",
    )
    logger.info("Wrote cache %s", CACHE_PATH)

    if not args.skip_postgres:
        store = PostgresStore()
        store.ensure_schema()
        n = store.upsert_registry_batch(entries)
        logger.info("Upserted %d rows into rare_disease_registry", n)
        for seed in load_seed_diseases():
            store.upsert_seed_disease(seed)


if __name__ == "__main__":
    main()
