"""StructMem document ingest processing — called by the ARQ worker."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import or_, select, update

from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document
from src.agentrag.graph.structmem_service import StructMemService
from src.agentrag.graph.structmem_sync import index_structmem_views
from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.ingestion.embedders.factory import build_embedding_provider
from src.agentrag.ingestion.parsers.excel_parser import ExcelParser
from src.agentrag.ingestion.parsers.markitdown_parser import MarkItDownParser
from src.agentrag.ingestion.parsers.text_file import read_text
from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
from src.agentrag.services.document_service import purge_if_deleted
from src.agentrag.worker.pool import time_is_up

if TYPE_CHECKING:
    from arq import ArqRedis

logger = logging.getLogger(__name__)

_structmem_service: StructMemService | None = None


@dataclass(frozen=True)
class GraphIngestJob:
    document_id: uuid.UUID
    folder_path: str
    source_id: str
    title: str
    parsed_cache_path: str | None = None
    content_hash: str | None = None  # the version of the file this is about


async def _get_structmem_service() -> StructMemService:
    global _structmem_service
    if _structmem_service is None:
        _structmem_service = StructMemService()
    return _structmem_service


def _remove_parsed_copy(path: Path | None) -> None:
    if path:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


async def _outdated(job: GraphIngestJob) -> bool:
    """The document was deleted, or a newer version of the file was ingested. That has a job of
    its own, which would leave the facts of this one where they are: the old dose next to the
    new one."""
    async with AsyncSessionLocal() as session:
        current = (await session.execute(
            select(Document.content_hash).where(Document.id == job.document_id)
        )).first()
    return current is None or job.content_hash not in (None, current.content_hash)


async def _update_row(document_id: uuid.UUID, **values: Any) -> None:
    """What is "failed" stays that way. While this job runs, the vision job can find that nobody
    can describe the pictures of a scan, and a delete that not all of the search index lets go.
    So does what Retry has put back to "pending": the next ingest would find it finished."""
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Document)
            .where(Document.id == document_id, or_(
                Document.graph_status.is_(None), Document.graph_status.not_in(("failed", "pending", "parsing"))))
            .values(**values)
        )
        await session.commit()


async def process_graph_job(job: GraphIngestJob, arq_pool: ArqRedis | None = None) -> None:
    started = time.monotonic()
    # Set by pipeline.py: the whole text of the document.
    cache_path = Path(job.parsed_cache_path) if job.parsed_cache_path else None
    if await _outdated(job):
        _remove_parsed_copy(cache_path)
        return

    svc = await _get_structmem_service()
    embedder = build_embedding_provider(settings)
    es_store = ElasticsearchStore()
    chunker = HybridChunker(
        max_tokens=settings.STRUCTMEM_CHUNK_MAX_TOKENS,
        overlap_tokens=settings.STRUCTMEM_CHUNK_OVERLAP_TOKENS,
        tokenizer_model=settings.CHUNK_TOKENIZER_MODEL,
        split_on_headings=True,
        split_on_paragraphs=False,
    )
    # Use cached parsed content if available (set by pipeline.py to avoid re-parsing
    # and to survive temp-dir cleanup in the upload endpoint).
    if cache_path and cache_path.exists():
        content = cache_path.read_text(encoding="utf-8")
    else:
        path = Path(job.folder_path) / job.source_id
        suffix = path.suffix.lower()
        # Fallback: tmp upload dir may have been cleaned up by the upload
        # endpoint's BackgroundTask finally block. Prefer the persistent
        # originals path written by adapter/routers/sources.py.
        if not path.exists() and settings.ORIGINALS_DIR:
            originals_dir = Path(settings.ORIGINALS_DIR)
            candidate = originals_dir / f"{job.document_id}{suffix}"
            if candidate.exists():
                path = candidate
        if suffix in (".xlsx", ".xls"):
            parse_result = await asyncio.to_thread(ExcelParser().parse, str(path), mode=settings.EXCEL_INGEST_MODE)
            content = parse_result["parsed_content"]
        elif suffix == ".csv":
            parse_result = await asyncio.to_thread(ExcelParser().parse, str(path), mode="markdown")
            content = parse_result["parsed_content"]
        elif suffix in (".pdf", ".docx", ".pptx", ".html", ".epub"):
            parse_result = await asyncio.to_thread(MarkItDownParser().parse, str(path))
            content = parse_result["parsed_content"]
        else:
            content = read_text(path)
    chunks = chunker.chunk(content, metadata={"document_title": job.title})
    total_chunks = len(chunks)

    from src.agentrag.common.progress import publish_progress

    async with AsyncSessionLocal() as session:
        doc_row = await session.get(Document, job.document_id)
        owner_id = str(doc_row.user_id) if doc_row and doc_row.user_id else None
    await _update_row(
        job.document_id,
        graph_status="enriching",
        graph_total_chunks=total_chunks,
        graph_processed_chunks=0,
        graph_failed_chunks=0,
        graph_last_error=None,
    )
    await publish_progress(owner_id, str(job.document_id), "enriching")

    try:
        async def on_progress(payload: dict) -> None:
            await _update_row(
                job.document_id,
                graph_status="enriching",
                graph_total_chunks=payload["total"],
                graph_processed_chunks=payload["completed"],
                graph_failed_chunks=0,
            )

        structmem_results = await svc.sync_chunks(
            chunks=chunks,
            group_id=job.source_id,
            document_ref=str(job.document_id),
            progress_callback=on_progress,
        )
        if await _outdated(job):
            _remove_parsed_copy(cache_path)
            return
        group_id = StructMemService.normalize_group_id(job.source_id)
        index_stats = await index_structmem_views(
            es_store=es_store,
            embedder=embedder,
            structmem_results=structmem_results,
            document_title=job.title,
            group_id=group_id,
            document_id=job.document_id,
        )
        if await purge_if_deleted(job.document_id, job.title, job.source_id):
            _remove_parsed_copy(cache_path)
            return
        logger.info(
            "StructMem indexed %s entries for document %s",
            index_stats.get("entries_indexed", 0),
            job.document_id,
        )

        if total_chunks >= settings.STRUCTMEM_CONSOLIDATION_THRESHOLD and arq_pool is not None:
            try:
                await arq_pool.enqueue_job(
                    "consolidate",
                    group_id=group_id,
                    document_id=str(job.document_id),
                    trigger_chunk_count=total_chunks,
                )
            except Exception as ce:
                logger.warning("Failed to enqueue consolidation job: %s", ce)

    except (Exception, asyncio.CancelledError) as e:
        cancelled = isinstance(e, asyncio.CancelledError)
        if cancelled and not time_is_up(started):
            raise  # the worker stops, and the queue runs the job again
        reason = str(e) or type(e).__name__
        if cancelled:
            reason = (f"The facts were not extracted within {settings.STRUCTMEM_JOB_TIMEOUT_SECONDS} seconds "
                      "(STRUCTMEM_JOB_TIMEOUT_SECONDS).")
        logger.exception("Graph ingest failed for document %s", job.document_id)
        # The text segments were already indexed in the pipeline (status was
        # 'searchable'), so the doc stays usable for chat — mark done_partial,
        # not failed. Only the StructMem/graph enrichment is missing.
        await _update_row(
            job.document_id,
            graph_status="done_partial",
            graph_last_error=reason[:8000],
            graph_synced=False,
            graph_total_chunks=total_chunks,
            graph_failed_chunks=max(total_chunks, 1),
        )
        await publish_progress(owner_id, str(job.document_id), "done_partial")
        _remove_parsed_copy(cache_path)
        if cancelled:
            raise
        return

    await _update_row(
        job.document_id,
        graph_status="done",
        graph_synced=True,
        graph_last_error=None,
        graph_total_chunks=total_chunks,
        graph_processed_chunks=total_chunks,
        graph_failed_chunks=0,
    )
    await publish_progress(owner_id, str(job.document_id), "done")

    _remove_parsed_copy(cache_path)
