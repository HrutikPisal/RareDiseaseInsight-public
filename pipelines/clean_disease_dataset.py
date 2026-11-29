"""
clean_disease_dataset.py
------------------------
Local-only preprocessing for rare_disease_dataset.csv:
  - dedupe diseases (case-insensitive)
  - normalize names and synonyms
  - flag missing descriptions (no external enrichment)

Outputs:
  data/rare_disease_dataset_clean.csv
  data/dataset_quality_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

RAW_CSV_PATH = Path("data") / "rare_disease_dataset.csv"
CLEAN_CSV_PATH = Path("data") / "rare_disease_dataset_clean.csv"
REPORT_PATH = Path("data") / "dataset_quality_report.json"

REQUIRED_COLUMNS = {"Disease Name", "Description", "Synonyms"}


def normalize_disease_name(name: str) -> str:
    """Trim, collapse whitespace, normalize quotes, strip edge punctuation."""
    text = str(name or "")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(".,;:- ")
    return text


def _is_mostly_lowercase(name: str) -> bool:
    letters = [c for c in name if c.isalpha()]
    if not letters:
        return True
    return sum(1 for c in letters if c.islower()) / len(letters) > 0.85


def _canonical_name_score(name: str, description: str, synonym_count: int) -> tuple:
    """Higher tuple wins when choosing the display name among duplicates."""
    return (
        len(description.strip()),
        synonym_count,
        0 if _is_mostly_lowercase(name) else 1,
        len(name),
    )


def normalize_synonyms(
    raw_synonyms: str,
    disease_name: str,
) -> tuple[list[str], int]:
    """
    Split, dedupe (case-insensitive), and drop synonyms equal to disease name.

    Returns:
        (cleaned_synonyms, removed_duplicate_count)
    """
    if not raw_synonyms or pd.isna(raw_synonyms):
        return [], 0

    tokens = [t.strip() for t in str(raw_synonyms).split("|") if t.strip()]
    raw_count = len(tokens)

    seen_lower: set[str] = set()
    cleaned: list[str] = []
    disease_key = disease_name.lower()

    for token in tokens:
        key = token.lower()
        if key == disease_key or key in seen_lower:
            continue
        seen_lower.add(key)
        cleaned.append(token)

    removed = raw_count - len(cleaned)
    return cleaned, removed


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and dedupe the dataset; return cleaned DataFrame and quality report."""
    if not REQUIRED_COLUMNS.issubset(df.columns):
        missing = REQUIRED_COLUMNS - set(df.columns)
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    deduped: dict[str, dict[str, Any]] = {}
    skipped_empty = 0
    synonym_fixes = 0
    merged_groups: list[dict[str, Any]] = []

    for row_idx, row in df.iterrows():
        raw_name = str(row.get("Disease Name", "") or "")
        disease_name = normalize_disease_name(raw_name)
        if not disease_name:
            skipped_empty += 1
            continue

        description = "" if pd.isna(row.get("Description")) else str(row["Description"]).strip()
        synonyms_raw = "" if pd.isna(row.get("Synonyms")) else str(row["Synonyms"])
        synonyms_list, removed = normalize_synonyms(synonyms_raw, disease_name)
        if removed:
            synonym_fixes += 1

        key = disease_name.lower()
        if key not in deduped:
            deduped[key] = {
                "Disease Name": disease_name,
                "Description": description,
                "Synonyms": " | ".join(synonyms_list),
                "disease_name_normalized": key,
                "_synonym_list": synonyms_list,
            }
            continue

        existing = deduped[key]
        merged_from = existing["Disease Name"]
        existing["_synonym_list"] = list(
            dict.fromkeys(existing["_synonym_list"] + synonyms_list)
        )
        existing["Synonyms"] = " | ".join(existing["_synonym_list"])

        if len(description) > len(existing["Description"]):
            existing["Description"] = description

        new_score = _canonical_name_score(disease_name, description, len(synonyms_list))
        old_score = _canonical_name_score(
            existing["Disease Name"],
            existing["Description"],
            len(existing["_synonym_list"]),
        )
        if new_score > old_score:
            existing["Disease Name"] = disease_name

        merged_groups.append(
            {
                "normalized_key": key,
                "merged_from": merged_from,
                "merged_with": disease_name,
                "source_row": int(row_idx),
            }
        )

    rows: list[dict[str, str]] = []
    missing_descriptions: list[str] = []

    for entry in deduped.values():
        name = entry["Disease Name"]
        description = entry["Description"]
        if not description:
            missing_descriptions.append(name)
        rows.append(
            {
                "Disease Name": name,
                "Description": description,
                "Synonyms": entry["Synonyms"],
            }
        )

    clean_df = pd.DataFrame(rows).sort_values("Disease Name", key=lambda s: s.str.lower())
    clean_df = clean_df.reset_index(drop=True)

    report: dict[str, Any] = {
        "input_rows": len(df),
        "output_rows": len(clean_df),
        "duplicates_merged": len(df) - len(clean_df) - skipped_empty,
        "skipped_empty_names": skipped_empty,
        "synonym_rows_fixed": synonym_fixes,
        "missing_descriptions_count": len(missing_descriptions),
        "with_descriptions_count": len(clean_df) - len(missing_descriptions),
        "sample_missing_descriptions": sorted(missing_descriptions)[:20],
        "sample_merged_duplicates": merged_groups[:20],
    }
    return clean_df, report


def run(
    input_path: Path = RAW_CSV_PATH,
    output_path: Path = CLEAN_CSV_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    logger.info("Loading %s", input_path)
    df = pd.read_csv(input_path)
    clean_df, report = clean_dataframe(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False)
    logger.info("Wrote cleaned CSV (%d rows) -> %s", len(clean_df), output_path)

    report["input_path"] = str(input_path)
    report["output_path"] = str(output_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote quality report -> %s", report_path)

    logger.info(
        "Summary: %d input rows -> %d unique diseases | %d missing descriptions | %d synonym rows fixed",
        report["input_rows"],
        report["output_rows"],
        report["missing_descriptions_count"],
        report["synonym_rows_fixed"],
    )
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Clean rare disease dataset CSV (local only)")
    parser.add_argument("--input", type=Path, default=RAW_CSV_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_CSV_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    run(input_path=args.input, output_path=args.output, report_path=args.report)


if __name__ == "__main__":
    main()
