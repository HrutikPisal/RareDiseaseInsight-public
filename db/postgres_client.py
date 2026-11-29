"""
PostgreSQL client for structured seed disease, trial, and document registry data.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config.settings import get_settings

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class PostgresStore:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or get_settings().postgres_url

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            yield conn

    def ping(self) -> bool:
        try:
            import psycopg
        except ImportError as exc:
            logger.warning("[PostgresStore] ping failed: %s", exc)
            return False
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            return True
        except Exception as exc:
            logger.warning("[PostgresStore] ping failed: %s", exc)
            return False

    def ensure_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()

    def upsert_seed_disease(self, entry: dict[str, Any]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO seed_diseases (
                        canonical_name, orpha_code, category, synonyms,
                        expected_data_richness, has_fda_orphan, has_active_trials, updated_at
                    ) VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, NOW())
                    ON CONFLICT (canonical_name) DO UPDATE SET
                        orpha_code = EXCLUDED.orpha_code,
                        category = EXCLUDED.category,
                        synonyms = EXCLUDED.synonyms,
                        expected_data_richness = EXCLUDED.expected_data_richness,
                        has_fda_orphan = EXCLUDED.has_fda_orphan,
                        has_active_trials = EXCLUDED.has_active_trials,
                        updated_at = NOW()
                    """,
                    (
                        entry["canonical_name"],
                        entry.get("orpha_code"),
                        entry.get("category"),
                        json.dumps(entry.get("synonyms") or []),
                        entry.get("expected_data_richness"),
                        bool(entry.get("has_fda_orphan")),
                        bool(entry.get("has_active_trials")),
                    ),
                )
            conn.commit()

    def upsert_clinical_trial(self, disease_name: str, trial: dict[str, Any]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO clinical_trials (
                        nct_id, disease_name, title, status, phase,
                        eligibility_summary, url, start_date, completion_date
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (nct_id, disease_name) DO UPDATE SET
                        title = EXCLUDED.title,
                        status = EXCLUDED.status,
                        phase = EXCLUDED.phase,
                        eligibility_summary = EXCLUDED.eligibility_summary,
                        url = EXCLUDED.url,
                        start_date = EXCLUDED.start_date,
                        completion_date = EXCLUDED.completion_date
                    """,
                    (
                        trial.get("nct_id") or trial.get("source_id", ""),
                        disease_name,
                        trial.get("title", ""),
                        trial.get("status", ""),
                        trial.get("phase", ""),
                        trial.get("eligibility_summary") or trial.get("eligibility", ""),
                        trial.get("url", ""),
                        trial.get("start_date"),
                        trial.get("completion_date"),
                    ),
                )
            conn.commit()

    def upsert_document(self, disease_name: str, doc: dict[str, Any]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (
                        source, source_id, disease_name, title,
                        content_hash, doc_type, trust_tier, url, ingested_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s::timestamptz, NOW()))
                    ON CONFLICT (source, source_id, disease_name) DO UPDATE SET
                        title = EXCLUDED.title,
                        content_hash = EXCLUDED.content_hash,
                        doc_type = EXCLUDED.doc_type,
                        trust_tier = EXCLUDED.trust_tier,
                        url = EXCLUDED.url,
                        ingested_at = EXCLUDED.ingested_at
                    """,
                    (
                        doc.get("source", ""),
                        doc.get("source_id", ""),
                        disease_name,
                        doc.get("title", ""),
                        doc.get("content_hash", ""),
                        doc.get("doc_type", ""),
                        doc.get("trust_tier"),
                        doc.get("url", ""),
                        doc.get("ingested_at"),
                    ),
                )
            conn.commit()

    def start_ingestion_run(self, disease_name: str, source: str = "") -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO ingestion_runs (disease_name, source, status)
                    VALUES (%s, %s, 'running')
                    RETURNING id
                    """,
                    (disease_name, source),
                )
                run_id = cur.fetchone()[0]
            conn.commit()
            return int(run_id)

    def finish_ingestion_run(
        self,
        run_id: int,
        *,
        status: str,
        chunks_upserted: int = 0,
        error_message: str | None = None,
    ) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE ingestion_runs
                    SET status = %s, chunks_upserted = %s, finished_at = NOW(), error_message = %s
                    WHERE id = %s
                    """,
                    (status, chunks_upserted, error_message, run_id),
                )
            conn.commit()

    def record_html_fetch(self, url: str, local_path: str, content_hash: str) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO html_fetches (url, local_path, content_hash, fetched_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (url, content_hash) DO UPDATE SET
                        local_path = EXCLUDED.local_path,
                        fetched_at = NOW()
                    """,
                    (url, local_path, content_hash),
                )
            conn.commit()

    def get_trials_for_disease(self, disease_name: str, *, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT nct_id, title, status, phase, eligibility_summary, url,
                           start_date, completion_date
                    FROM clinical_trials
                    WHERE disease_name = %s
                    ORDER BY nct_id
                    LIMIT %s
                    """,
                    (disease_name, limit),
                )
                rows = cur.fetchall()
        return [
            {
                "nct_id": r[0],
                "title": r[1] or "",
                "status": r[2] or "",
                "phase": r[3] or "",
                "eligibility": r[4] or "",
                "locations": [],
                "url": r[5] or "",
                "start_date": r[6],
                "completion_date": r[7],
            }
            for r in rows
        ]

    def count_seed_diseases(self) -> int:
        return self._count("seed_diseases")

    def count_trials(self) -> int:
        return self._count("clinical_trials")

    def count_documents(self) -> int:
        return self._count("documents")

    def count_html_fetches(self) -> int:
        return self._count("html_fetches")

    def _count(self, table: str) -> int:
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT COUNT(*) FROM {table}")
                    return int(cur.fetchone()[0])
        except Exception:
            return 0

    # --- Knowledge graph (entity_nodes / entity_edges) ---

    def upsert_entity_node(self, node: dict[str, Any]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                self._exec_upsert_entity_node(cur, node)
            conn.commit()

    def upsert_entity_edge(self, edge: dict[str, Any]) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                self._exec_upsert_entity_edge(cur, edge)
            conn.commit()

    def upsert_graph_batch(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        *,
        retries: int = 3,
    ) -> None:
        """Upsert many nodes/edges in one transaction (Neon-friendly)."""
        import time

        import psycopg

        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                with psycopg.connect(self.dsn) as conn:
                    with conn.cursor() as cur:
                        for node in nodes:
                            self._exec_upsert_entity_node(cur, node)
                        for edge in edges:
                            self._exec_upsert_entity_edge(cur, edge)
                    conn.commit()
                return
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "[PostgresStore] graph batch attempt %d/%d failed: %s",
                    attempt,
                    retries,
                    exc,
                )
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 8))
        if last_exc:
            raise last_exc

    @staticmethod
    def _exec_upsert_entity_node(cur: Any, node: dict[str, Any]) -> None:
        cur.execute(
            """
            INSERT INTO entity_nodes (
                id, kind, label, orpha_code, mondo_id, umls_cui,
                external_id, metadata, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
            ON CONFLICT (id) DO UPDATE SET
                kind = EXCLUDED.kind,
                label = EXCLUDED.label,
                orpha_code = EXCLUDED.orpha_code,
                mondo_id = EXCLUDED.mondo_id,
                umls_cui = EXCLUDED.umls_cui,
                external_id = EXCLUDED.external_id,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
            """,
            (
                node["id"],
                node["kind"],
                node["label"],
                node.get("orpha_code"),
                node.get("mondo_id"),
                node.get("umls_cui"),
                node.get("external_id"),
                json.dumps(node.get("metadata") or {}),
            ),
        )

    @staticmethod
    def _exec_upsert_entity_edge(cur: Any, edge: dict[str, Any]) -> None:
        cur.execute(
            """
            INSERT INTO entity_edges (
                src_id, dst_id, rel_type, source, confidence, metadata
            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (src_id, dst_id, rel_type) DO UPDATE SET
                source = EXCLUDED.source,
                confidence = EXCLUDED.confidence,
                metadata = EXCLUDED.metadata
            """,
            (
                edge["src_id"],
                edge["dst_id"],
                edge["rel_type"],
                edge.get("source", "build_script"),
                float(edge.get("confidence", 1.0)),
                json.dumps(edge.get("metadata") or {}),
            ),
        )

    def find_nodes_by_orpha(self, orpha_code: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, kind, label, orpha_code, mondo_id, umls_cui, external_id, metadata
                    FROM entity_nodes
                    WHERE orpha_code = %s
                    """,
                    (orpha_code,),
                )
                rows = cur.fetchall()
        return [self._node_row_to_dict(r) for r in rows]

    def find_nodes_by_kind_label(self, kind: str, label: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, kind, label, orpha_code, mondo_id, umls_cui, external_id, metadata
                    FROM entity_nodes
                    WHERE kind = %s AND UPPER(label) = UPPER(%s)
                    """,
                    (kind, label),
                )
                rows = cur.fetchall()
        return [self._node_row_to_dict(r) for r in rows]

    def get_neighbors(
        self,
        node_id: str,
        *,
        rel_type: str | None = None,
        direction: str = "both",
    ) -> list[dict[str, Any]]:
        """Return neighbor nodes with edge metadata."""
        clauses: list[str] = []
        params: list[Any] = []

        if direction in ("out", "both"):
            out_sql = """
                SELECT e.rel_type, e.confidence, e.source, n.id, n.kind, n.label,
                       n.orpha_code, n.mondo_id, n.umls_cui, n.external_id, n.metadata
                FROM entity_edges e
                JOIN entity_nodes n ON n.id = e.dst_id
                WHERE e.src_id = %s
            """
            params.append(node_id)
            if rel_type:
                out_sql += " AND e.rel_type = %s"
                params.append(rel_type)
            clauses.append(out_sql)

        if direction in ("in", "both"):
            in_sql = """
                SELECT e.rel_type, e.confidence, e.source, n.id, n.kind, n.label,
                       n.orpha_code, n.mondo_id, n.umls_cui, n.external_id, n.metadata
                FROM entity_edges e
                JOIN entity_nodes n ON n.id = e.src_id
                WHERE e.dst_id = %s
            """
            params.append(node_id)
            if rel_type:
                in_sql += " AND e.rel_type = %s"
                params.append(rel_type)
            clauses.append(in_sql)

        sql = " UNION ALL ".join(clauses)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            meta = r[10] if isinstance(r[10], dict) else json.loads(r[10] or "{}")
            out.append(
                {
                    "rel_type": r[0],
                    "confidence": r[1],
                    "edge_source": r[2],
                    "id": r[3],
                    "kind": r[4],
                    "label": r[5],
                    "orpha_code": r[6],
                    "mondo_id": r[7],
                    "umls_cui": r[8],
                    "external_id": r[9],
                    "metadata": meta,
                }
            )
        return out

    def bfs_expand(
        self,
        start_ids: list[str],
        *,
        hops: int = 2,
        rel_types: list[str] | None = None,
    ) -> dict[str, Any]:
        """BFS over graph; returns visited nodes and edges."""
        visited_nodes: dict[str, dict[str, Any]] = {}
        visited_edges: list[dict[str, Any]] = []
        frontier = list(start_ids)
        depth = 0

        while frontier and depth < hops:
            next_frontier: list[str] = []
            for node_id in frontier:
                if node_id in visited_nodes:
                    continue
                neighbors = self.get_neighbors(node_id)
                for nb in neighbors:
                    if rel_types and nb["rel_type"] not in rel_types:
                        continue
                    visited_edges.append(
                        {
                            "src_id": node_id,
                            "dst_id": nb["id"],
                            "rel_type": nb["rel_type"],
                            "confidence": nb["confidence"],
                        }
                    )
                    visited_nodes[nb["id"]] = {
                        "id": nb["id"],
                        "kind": nb["kind"],
                        "label": nb["label"],
                        "orpha_code": nb.get("orpha_code"),
                        "external_id": nb.get("external_id"),
                    }
                    if nb["id"] not in visited_nodes and nb["id"] not in next_frontier:
                        next_frontier.append(nb["id"])
                visited_nodes.setdefault(
                    node_id,
                    {"id": node_id, "kind": "", "label": node_id},
                )
            frontier = next_frontier
            depth += 1

        return {"nodes": list(visited_nodes.values()), "edges": visited_edges}

    def count_graph_nodes(self) -> int:
        return self._count("entity_nodes")

    def count_graph_edges(self) -> int:
        return self._count("entity_edges")

    def upsert_registry_disease(self, entry: dict[str, Any]) -> None:
        orpha = entry.get("orpha_code") or None
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO rare_disease_registry (
                        orpha_code, canonical_name, synonyms, category,
                        is_featured, source, updated_at
                    ) VALUES (%s, %s, %s::jsonb, %s, %s, %s, NOW())
                    ON CONFLICT (canonical_name) DO UPDATE SET
                        orpha_code = COALESCE(EXCLUDED.orpha_code, rare_disease_registry.orpha_code),
                        synonyms = EXCLUDED.synonyms,
                        category = COALESCE(EXCLUDED.category, rare_disease_registry.category),
                        is_featured = EXCLUDED.is_featured OR rare_disease_registry.is_featured,
                        source = EXCLUDED.source,
                        updated_at = NOW()
                    """,
                    (
                        orpha,
                        entry["canonical_name"],
                        json.dumps(entry.get("synonyms") or []),
                        entry.get("category"),
                        bool(entry.get("is_featured")),
                        entry.get("source", "csv"),
                    ),
                )
            conn.commit()

    def upsert_registry_batch(self, entries: list[dict[str, Any]], *, batch_size: int = 500) -> int:
        count = 0
        for i in range(0, len(entries), batch_size):
            chunk = entries[i : i + batch_size]
            with self._connection() as conn:
                with conn.cursor() as cur:
                    for entry in chunk:
                        orpha = entry.get("orpha_code") or None
                        cur.execute(
                            """
                            INSERT INTO rare_disease_registry (
                                orpha_code, canonical_name, synonyms, category,
                                is_featured, source, updated_at
                            ) VALUES (%s, %s, %s::jsonb, %s, %s, %s, NOW())
                            ON CONFLICT (canonical_name) DO UPDATE SET
                                orpha_code = COALESCE(EXCLUDED.orpha_code, rare_disease_registry.orpha_code),
                                synonyms = EXCLUDED.synonyms,
                                category = COALESCE(EXCLUDED.category, rare_disease_registry.category),
                                is_featured = EXCLUDED.is_featured OR rare_disease_registry.is_featured,
                                source = EXCLUDED.source,
                                updated_at = NOW()
                            """,
                            (
                                orpha,
                                entry["canonical_name"],
                                json.dumps(entry.get("synonyms") or []),
                                entry.get("category"),
                                bool(entry.get("is_featured")),
                                entry.get("source", "csv"),
                            ),
                        )
                        count += 1
                conn.commit()
        return count

    def search_registry_diseases(
        self,
        query: str,
        *,
        limit: int = 20,
        offset: int = 0,
        featured_only: bool = False,
    ) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if q:
            pattern = f"%{q}%"
            sql = """
                SELECT orpha_code, canonical_name, synonyms, category, is_featured
                FROM rare_disease_registry
                WHERE (
                    LOWER(canonical_name) LIKE LOWER(%s)
                    OR synonyms::text ILIKE %s
                )
            """
            params: list[Any] = [pattern, pattern]
        else:
            sql = """
                SELECT orpha_code, canonical_name, synonyms, category, is_featured
                FROM rare_disease_registry
                WHERE TRUE
            """
            params = []
        if featured_only:
            sql += " AND is_featured = TRUE"
        sql += " ORDER BY is_featured DESC, LENGTH(canonical_name), canonical_name LIMIT %s OFFSET %s"
        params.extend([limit, offset])
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("[PostgresStore] registry search failed: %s", exc)
            return []
        return [
            {
                "orpha_code": r[0] or "",
                "canonical_name": r[1],
                "synonyms": r[2] if isinstance(r[2], list) else json.loads(r[2] or "[]"),
                "category": r[3] or "",
                "is_featured": bool(r[4]),
            }
            for r in rows
        ]

    def get_registry_by_name(self, name: str) -> dict[str, Any] | None:
        key = (name or "").strip()
        if not key:
            return None
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT orpha_code, canonical_name, synonyms, category, is_featured
                        FROM rare_disease_registry
                        WHERE LOWER(canonical_name) = LOWER(%s)
                        LIMIT 1
                        """,
                        (key,),
                    )
                    row = cur.fetchone()
        except Exception:
            return None
        if not row:
            return None
        return {
            "orpha_code": row[0] or "",
            "canonical_name": row[1],
            "synonyms": row[2] if isinstance(row[2], list) else json.loads(row[2] or "[]"),
            "category": row[3] or "",
            "is_featured": bool(row[4]),
        }

    def count_registry_diseases(self) -> int:
        return self._count("rare_disease_registry")

    @staticmethod
    def _node_row_to_dict(row: tuple) -> dict[str, Any]:
        meta = row[7] if isinstance(row[7], dict) else json.loads(row[7] or "{}")
        return {
            "id": row[0],
            "kind": row[1],
            "label": row[2],
            "orpha_code": row[3],
            "mondo_id": row[4],
            "umls_cui": row[5],
            "external_id": row[6],
            "metadata": meta,
        }
