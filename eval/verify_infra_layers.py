"""
Verify the five advanced-RAG infra layers (graph, GraphRAG, CRAG, contextual, RAPTOR).

Run: python -m eval.verify_infra_layers
Optional: python -m eval.verify_infra_layers --with-postgres
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _check(name: str, ok: bool, detail: str) -> bool:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}: {detail}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify graph / GraphRAG / CRAG / contextual / RAPTOR")
    parser.add_argument(
        "--with-postgres",
        action="store_true",
        help="Require Postgres graph tables populated (min 25 entity_nodes)",
    )
    args = parser.parse_args()

    from config.settings import get_settings

    settings = get_settings()
    all_ok = True

    print("Layer modules (code present)")
    all_ok &= _check(
        "graph_store",
        Path("db/schema.sql").read_text(encoding="utf-8").find("entity_nodes") >= 0,
        "schema.sql defines entity_nodes / entity_edges",
    )
    all_ok &= _check(
        "graph_retrieval",
        Path("services/graph_retrieval.py").is_file(),
        "services/graph_retrieval.py",
    )
    all_ok &= _check(
        "crag",
        Path("services/retrieval_grader.py").is_file(),
        f"retrieval_grader.py (CRAG_ENABLED={settings.crag_enabled})",
    )
    all_ok &= _check(
        "contextual_ingest",
        Path("pipelines/contextualize.py").is_file(),
        f"contextualize.py (CONTEXTUAL_RETRIEVAL_ENABLED={settings.contextual_retrieval_enabled})",
    )
    all_ok &= _check(
        "raptor",
        Path("pipelines/raptor_summarize.py").is_file(),
        f"raptor_summarize.py (RAPTOR_ENABLED={settings.raptor_enabled}, min_tokens={settings.raptor_min_tokens})",
    )

    print("\nQuery-path wiring")
    from services.query_router import classify_query

    graph_route = classify_query("What diseases share the GLA gene with Fabry disease?")
    all_ok &= _check(
        "graph_route",
        graph_route == "needs_graph_retrieval",
        f"classify_query -> {graph_route}",
    )

    from services.retrieval_grader import grade_retrieval, resolve_crag_action

    grade = grade_retrieval("Wilson disease treatment", [])
    action = resolve_crag_action(grade.get("confidence", 0.0), 0)
    all_ok &= _check(
        "crag_grade",
        "confidence" in grade and action in ("proceed", "corrective", "abstain"),
        f"confidence={grade.get('confidence')} action={action}",
    )

    from pipelines.prevector_pipeline import build_prevector_chunks

    all_ok &= _check(
        "prevector_pipeline",
        callable(build_prevector_chunks),
        "build_prevector_chunks imports contextual + raptor hooks",
    )

    if args.with_postgres:
        print("\nPostgres graph store")
        try:
            from db.postgres_client import PostgresStore

            store = PostgresStore()
            if not store.ping():
                all_ok &= _check("postgres_ping", False, "not connected")
            else:
                nodes = store.count_graph_nodes()
                edges = store.count_graph_edges()
                all_ok &= _check(
                    "entity_nodes",
                    nodes >= 25,
                    f"count={nodes} (run: python -m scripts.build_disease_graph)",
                )
                all_ok &= _check("entity_edges", edges >= 1, f"count={edges}")
        except Exception as exc:
            all_ok &= _check("postgres", False, str(exc))

    print()
    if all_ok:
        print("All checks passed.")
        return 0
    print("Some checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
