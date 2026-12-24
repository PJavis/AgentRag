"""Ingest for a UI upload — runs in the ARQ worker (default) or in-process.

The adapter's `POST /sources` writes the upload to a staging directory and
creates a skeleton Document; this module does the rest: parse + index via
`ingest_folder`, link the document to its notebooks, record the activity event
and remove the staging directory.

It used to run only as a FastAPI BackgroundTask inside the api process, where
sync parsers (PDF/DOCX/OCR) block the event loop for every other request, and
an api restart mid-ingest silently drops the job, leaving the document
"pending" forever. As an ARQ job it runs in the worker and survives restarts.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import time
import uuid

from sqlalchemy import literal, select
from sqlalchemy.dialects.postgresql import insert

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document

logger = logging.getLogger(__name__)


async def link_to_notebooks(session, doc_id: uuid.UUID, notebook_ids: list[str]) -> None:
    """Skips a notebook that is gone: it can be deleted while its upload is ingested."""
    for nb_id in notebook_ids:
        try:
            nb_uuid = uuid.UUID(nb_id)
        except (ValueError, TypeError):
            continue
        notebook = select(AdapterNotebook.id, literal(doc_id)).where(AdapterNotebook.id == nb_uuid)
        await session.execute(
            insert(adapter_notebook_sources)
            .from_select(["notebook_id", "document_id"], notebook)
            .on_conflict_do_nothing()
        )


async def move_document_links(session, from_id: uuid.UUID, to_id: uuid.UUID) -> dict[str, list]:
    """Point one document's notebook links and insights at another document.

    Call before deleting `from_id`: both foreign keys cascade, so the links and
    the insights would be deleted with the row. Returns what was moved."""
    notebooks = [str(n) for n in (await session.execute(
        select(adapter_notebook_sources.c.notebook_id)
        .where(adapter_notebook_sources.c.document_id == from_id)
    )).scalars()]
    await link_to_notebooks(session, to_id, notebooks)
    insights = (await session.execute(
        select(AdapterSourceInsight).where(AdapterSourceInsight.source_id == from_id)
    )).scalars().all()
    for insight in insights:
        insight.source_id = to_id
    await session.flush()
    return {
        "notebooks": notebooks,
        "insights": [
            {"id": str(i.id), "insight_type": i.insight_type, "content": i.content} for i in insights
        ],
    }


async def _skeleton_exists(skeleton_id: str) -> bool:
    try:
        async with AsyncSessionLocal() as session:
            return await session.get(Document, uuid.UUID(skeleton_id)) is not None
    except (ValueError, TypeError):
        return True  # not a uuid — nothing to check against, proceed
    except Exception:
        logger.exception("upload ingest: skeleton lookup failed; proceeding")
        return True


async def _mark_failed(doc_id: str | None, error: str) -> None:
    """A job that dies before the pipeline touches the skeleton must not leave
    it "pending" forever — the UI would spin on it indefinitely."""
    if not doc_id:
        return
    try:
        async with AsyncSessionLocal() as session:
            doc = await session.get(Document, uuid.UUID(doc_id))
            if doc is not None and doc.graph_status in (None, "pending", "parsing"):
                doc.graph_status = "failed"
                doc.graph_last_error = error[:8000]
                await session.commit()
    except Exception:
        logger.exception("upload ingest: could not mark %s failed", doc_id)


async def run_upload_ingest(
    file_path: str,
    user_id: str,
    notebook_ids: list[str],
    content_hash: str | None,
    *,
    skeleton_id: str | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> str | None:
    """Ingest one staged upload. Returns the document id, or None on failure.

    Never raises: the caller is a background task or a worker job, and a
    failure is recorded on the document and in the activity log instead. A source
    that is deleted in the meantime is no failure: nothing is recorded for it.
    """
    from src.agentrag.ingestion.pipeline import ingest_folder
    from src.agentrag.observability.activity import record_event

    parent_dir = os.path.dirname(file_path)
    # New layout: <staging root>/<skeleton id>/<filename>. Ingest from the root
    # so source_id is "<skeleton id>/<filename>", the key the skeleton row was
    # created with. Jobs queued before that layout staged the file directly in
    # the root and still ingest from there.
    if skeleton_id and os.path.basename(parent_dir) == str(skeleton_id):
        parent_dir = os.path.dirname(parent_dir)
    started = time.perf_counter()
    doc_id: str | None = None
    segment_count: int | None = None
    error_msg: str | None = None
    cancelled = False
    deleted = False
    try:
        if skeleton_id and not await _skeleton_exists(skeleton_id):
            # Deleted while the job sat in the queue: reading it is wasted work.
            logger.info("upload ingest: skeleton %s deleted before ingest; dropping", skeleton_id)
            deleted = True
            return None
        if not os.path.exists(file_path):
            error_msg = f"staged upload missing: {file_path}"
            logger.error("upload ingest: %s (is the staging dir shared with the worker?)", error_msg)
            return None
        async with semaphore if semaphore is not None else contextlib.nullcontext():
            result = await ingest_folder(
                parent_dir,
                user_id=user_id,
                defer_enrichment=settings.INGEST_DEFER_ENRICHMENT,
                # The skeleton already holds this content; the upload's own
                # dedupe (UPLOAD_DEDUPE_BY_HASH) decided to ingest it anyway.
                skip_content_duplicates=False,
                document_id=skeleton_id,
            )
        docs = result.get("documents", [])
        if not docs:
            logger.error("upload ingest returned no documents for %s", file_path)
            error_msg = "no documents produced"
            return None
        if docs[0].get("status") == "deleted":
            deleted = True
            return None
        doc_id = docs[0].get("document_id")
        segment_count = docs[0].get("segments_indexed") or docs[0].get("chunks")
        if not doc_id or docs[0].get("status") == "failed":
            error_msg = (docs[0].get("skip_reason") or "the ingest stored nothing")[:500]
            return None
        async with AsyncSessionLocal() as session:
            doc = await session.get(Document, uuid.UUID(doc_id))
            if doc is None:
                deleted = True
                return None
            if not doc.content_hash and content_hash:
                doc.content_hash = content_hash
            await link_to_notebooks(session, doc.id, notebook_ids)
            await session.commit()
        return doc_id
    except asyncio.CancelledError:
        # ARQ job_timeout (or worker shutdown) cancels the task. CancelledError
        # is not an Exception, so this used to fall through to "ingest_done"
        # with the doc stuck pending. Keep the staged file: ARQ retries the job.
        cancelled = True
        error_msg = "upload ingest cancelled (job timeout or worker shutdown)"
        raise
    except Exception as exc:
        logger.exception("upload ingest failed for %s", file_path)
        error_msg = str(exc)[:500]
        return None
    finally:
        if not cancelled:
            shutil.rmtree(parent_dir, ignore_errors=True)
        if error_msg:
            await _mark_failed(doc_id or skeleton_id, error_msg)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
        try:
            if not deleted:
                await record_event(
                    user_id=user_id,
                    event_type="ingest_failed" if error_msg else "ingest_done",
                    target_kind="document",
                    target_id=doc_id or skeleton_id,
                    payload={
                        "duration_ms": duration_ms,
                        "segment_count": segment_count,
                        "error": error_msg,
                    },
                )
        except Exception:
            logger.debug("upload ingest: activity event failed", exc_info=True)
