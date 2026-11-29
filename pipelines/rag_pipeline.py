"""
rag_pipeline.py
---------------
FastAPI / CLI wrapper around the LangGraph orchestrator.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from observability.trace_context import set_trace_id
from services.orchestrator import run_pipeline, stream_pipeline_events

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Async-friendly wrapper for the LangGraph query pipeline."""

    async def run(
        self,
        query: str,
        disease_filter: str | None = None,
        date_from: str | None = None,
        trace_id: str | None = None,
        patient_context: dict | None = None,
        patient_document_text: str | None = None,
        patient_mode: bool = False,
    ) -> dict[str, Any]:
        loop = asyncio.get_event_loop()
        if trace_id:
            set_trace_id(trace_id)
        return await loop.run_in_executor(
            None,
            lambda: run_pipeline(
                query,
                disease_filter=disease_filter,
                date_from=date_from,
                trace_id=trace_id,
                patient_context=patient_context,
                patient_document_text=patient_document_text,
                patient_mode=patient_mode,
            ),
        )

    async def stream_events(
        self,
        query: str,
        disease_filter: str | None = None,
        date_from: str | None = None,
        trace_id: str | None = None,
        patient_context: dict | None = None,
        patient_document_text: str | None = None,
        patient_mode: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield LangGraph node progress and final API payload from a worker thread."""
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _worker() -> None:
            try:
                if trace_id:
                    set_trace_id(trace_id)
                for event in stream_pipeline_events(
                    query,
                    disease_filter=disease_filter,
                    date_from=date_from,
                    trace_id=trace_id,
                    patient_context=patient_context,
                    patient_document_text=patient_document_text,
                    patient_mode=patient_mode,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "error", "message": str(exc)},
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, _worker)
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    async def stream(
        self,
        query: str,
        disease_filter: str | None = None,
        date_from: str | None = None,
        trace_id: str | None = None,
        patient_context: dict | None = None,
        patient_document_text: str | None = None,
        patient_mode: bool = False,
    ):
        """Legacy: yields answer text only after full pipeline completes."""
        async for event in self.stream_events(
            query,
            disease_filter=disease_filter,
            date_from=date_from,
            trace_id=trace_id,
            patient_context=patient_context,
            patient_document_text=patient_document_text,
            patient_mode=patient_mode,
        ):
            if event.get("type") == "result":
                yield event.get("payload", {}).get("answer", "")


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="RareDiseaseInsight Phase I RAG")
    parser.add_argument("--query", required=True, help="Question about a rare disease")
    parser.add_argument("--disease", default=None, help="Optional disease name override")
    args = parser.parse_args()

    result = run_pipeline(args.query, disease_filter=args.disease)
    print("\n" + "=" * 60)
    print(result["answer"])
    print("\nDisease:", result.get("disease_name"))
    print("Sources:", len(result.get("sources", [])))
