"""Compare Chroma disease-index synonyms to seed_diseases.json (offline report)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.seed_loader import get_seed_by_name, load_seed_diseases, normalize_synonym_list
from tools.disease_store import get_disease_by_name


def main() -> None:
    for entry in load_seed_diseases():
        canonical = str(entry.get("canonical_name", "")).strip()
        if not canonical:
            continue
        chroma = get_disease_by_name(canonical) or {}
        raw = chroma.get("synonyms", "")
        seed_syns = normalize_synonym_list(entry.get("synonyms", []))
        chroma_syns = normalize_synonym_list(raw if isinstance(raw, str) else list(raw))
        extra = [s for s in chroma_syns if s.lower() not in {x.lower() for x in seed_syns + [canonical]}]
        if extra or len(chroma_syns) != len(seed_syns):
            print(f"\n=== {canonical} ===")
            print(f"  seed:   {seed_syns}")
            print(f"  chroma: {chroma_syns[:20]}")
            if extra:
                print(f"  chroma-only (retrieval aliases): {extra[:15]}")


if __name__ == "__main__":
    main()
