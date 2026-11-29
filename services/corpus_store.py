"""On-disk storage for gathered envelopes and pre-vector chunks."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from models.document_envelope import DocumentEnvelope

CORPUS_ROOT = Path("data") / "corpus"
VALIDATION_DIR = Path("data") / "validation"


def slugify_disease(name: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", name.lower())
    slug = re.sub(r"[-\s]+", "_", slug).strip("_")
    return slug or "unknown"


def envelope_path(disease_name: str, source: str) -> Path:
    return CORPUS_ROOT / slugify_disease(disease_name) / source / "envelopes.jsonl"


def prevector_chunks_path(disease_name: str) -> Path:
    return CORPUS_ROOT / slugify_disease(disease_name) / "prevector" / "chunks.jsonl"


def manifest_path(disease_name: str) -> Path:
    return CORPUS_ROOT / slugify_disease(disease_name) / "manifest.json"


def save_envelopes(
    disease_name: str,
    source: str,
    envelopes: list[DocumentEnvelope],
    *,
    phase: int,
) -> Path:
    path = envelope_path(disease_name, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for envelope in envelopes:
            f.write(json.dumps(envelope.model_dump(mode="json"), ensure_ascii=False) + "\n")
    tmp.replace(path)

    _update_manifest(
        disease_name,
        {
            f"phase_{phase}_{source}": {
                "path": str(path.as_posix()),
                "envelope_count": len(envelopes),
                "gathered_at": datetime.now(timezone.utc).isoformat(),
            }
        },
    )
    return path


def load_envelopes(disease_name: str, source: str) -> list[DocumentEnvelope]:
    path = envelope_path(disease_name, source)
    if not path.exists():
        return []
    envelopes: list[DocumentEnvelope] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            envelopes.append(DocumentEnvelope.model_validate(json.loads(line)))
        except json.JSONDecodeError:
            skipped += 1
    if skipped:
        import logging

        logging.getLogger(__name__).warning(
            "[corpus_store] Skipped %d invalid JSONL lines in %s", skipped, path
        )
    return envelopes


def load_all_envelopes(disease_name: str, sources: list[str] | None = None) -> list[tuple[str, DocumentEnvelope]]:
    slug_dir = CORPUS_ROOT / slugify_disease(disease_name)
    if not slug_dir.exists():
        return []

    source_dirs = sources or [
        p.name for p in slug_dir.iterdir() if p.is_dir() and p.name != "prevector"
    ]
    out: list[tuple[str, DocumentEnvelope]] = []
    for source in sorted(source_dirs):
        for envelope in load_envelopes(disease_name, source):
            out.append((source, envelope))
    return out


def save_prevector_chunks(
    disease_name: str,
    chunks: list[dict[str, Any]],
) -> Path:
    path = prevector_chunks_path(disease_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    tmp.replace(path)

    summary = {
        "disease_name": disease_name,
        "chunk_count": len(chunks),
        "by_source": _count_by_key(chunks, "source"),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "path": str(path.as_posix()),
    }
    summary_path = path.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _update_manifest(disease_name, {"prevector": summary})
    return path


def load_prevector_chunks(disease_name: str) -> list[dict[str, Any]]:
    path = prevector_chunks_path(disease_name)
    if not path.exists():
        return []
    chunks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            chunks.append(json.loads(line))
    return chunks


def write_report(name: str, report: dict[str, Any]) -> Path:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    path = VALIDATION_DIR / name
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def _count_by_key(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        val = str(item.get(key, "unknown"))
        counts[val] = counts.get(val, 0) + 1
    return counts


def _update_manifest(disease_name: str, patch: dict[str, Any]) -> None:
    path = manifest_path(disease_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.setdefault("disease_name", disease_name)
    manifest.setdefault("slug", slugify_disease(disease_name))
    manifest.update(patch)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
