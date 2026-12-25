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
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path

from sqlalchemy import Select, func, select, update
from sqlalchemy.dialects.postgresql import insert

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.locks import STAYS
from src.agentrag.database.models import Document
from src.agentrag.ingestion.ingest_lock import ingest_lock
from src.agentrag.worker.pool import get_pool, is_waiting, time_is_up

logger = logging.getLogger(__name__)

#: An upload whose row has not changed for this long is given up, if nobody works on it.
INTERRUPTED_AFTER = timedelta(minutes=10)
_INTERRUPTED = "The ingest of this file was interrupted, for example by a restart. Please retry."


def upload_job_id(document_id: uuid.UUID | str) -> str:
    """One job per upload, and a way to ask the queue for it."""
    return f"upload_ingest:{document_id}"


def staging_dir(file_path: str, document_id: str | None) -> str:
    """The folder made for this upload, which is removed as a whole after the ingest.

    Layout: <staging root>/<document id>/<filename>. The ingest runs from the root, so
    source_id is "<document id>/<filename>", the key the skeleton row was created with.
    Jobs queued before that layout staged the file directly in the root."""
    parent = os.path.dirname(file_path)
    return os.path.dirname(parent) if document_id and os.path.basename(parent) == str(document_id) else parent


async def lock_notebooks(session, ids: Select | list[uuid.UUID]) -> list[uuid.UUID]:
    """Those of them that are there, and stay until the caller commits. To be called before
    anything locks a document, see `database/locks.py`."""
    return list(await session.scalars(
        select(AdapterNotebook.id)
        .where(AdapterNotebook.id.in_(ids))
        .order_by(AdapterNotebook.id)
        .with_for_update(**STAYS)
    ))


async def link_to_notebooks(session, doc_id: uuid.UUID, notebook_ids: list[str]) -> list[str]:
    """Returns those it is linked to. One can be gone: deleted while its upload is ingested."""
    there = await lock_notebooks(session, [uuid.UUID(n) for n in notebook_ids])
    if there:
        await session.execute(
            insert(adapter_notebook_sources)
            .values([{"notebook_id": n, "document_id": doc_id} for n in there])
            .on_conflict_do_nothing()
        )
    return [str(n) for n in there]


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


async def fail_interrupted_uploads() -> int:
    """Uploads that nobody works on any more become "failed", which offers Retry.

    The process that read them was killed: the api was restarted, or a big file killed the
    worker twice and the queue gave it up. Nothing is marked when the queue cannot be asked."""
    abandoned = (
        Document.graph_status.in_(("pending", "parsing")),
        func.coalesce(Document.updated_at, Document.created_at) < func.now() - INTERRUPTED_AFTER,
    )
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(select(Document.id, Document.source_id).where(*abandoned))).all()
    failed = 0
    for document_id, source_id in rows:
        if await is_waiting(get_pool(), upload_job_id(document_id)):
            continue
        async with ingest_lock(source_id, wait=False) as free:
            if not free:
                continue  # somebody is reading it
            async with AsyncSessionLocal() as session:
                marked = await session.execute(
                    update(Document).where(Document.id == document_id, *abandoned).values(
                        graph_status="failed",
                        graph_last_error=_INTERRUPTED,
                    )
                )
                if marked.rowcount:  # Retry reads the stored original. It waits for this row
                    for copy in Path(settings.UPLOAD_STAGING_DIR).glob(f"*/{document_id}"):
                        shutil.rmtree(copy.parent, ignore_errors=True)
                await session.commit()
            if marked.rowcount:
                failed += 1
                logger.warning("the ingest of document %s was interrupted; marked as failed", document_id)
    return failed


async def watch_uploads() -> None:
    """For the api, as long as it runs. The worker has a cron job for this, but there may be
    no worker. Not only at the start: what a restart has cut off is not old enough then."""
    while True:
        try:
            await fail_interrupted_uploads()
        except Exception as exc:  # noqa: BLE001 — the api must not suffer from it
            logger.warning("could not look for interrupted uploads: %s", exc)
        await asyncio.sleep(INTERRUPTED_AFTER.total_seconds())


@contextlib.asynccontextmanager
async def _turn(places: asyncio.Semaphore | None, document_id: str | None) -> AsyncIterator[None]:
    """Wait for one of the places. That can take longer than INTERRUPTED_AFTER, so the row
    is touched meanwhile; a lock would cost a connection for every upload that waits."""
    async def _touch() -> None:
        while waiting:
            await asyncio.sleep(INTERRUPTED_AFTER.total_seconds() / 3)
            try:
                async with AsyncSessionLocal() as session:
                    await session.execute(
                        update(Document).where(Document.id == uuid.UUID(document_id)).values(updated_at=func.now())
                    )
                    await session.commit()
            except Exception:  # noqa: BLE001 — at worst it is shown as interrupted until its turn
                logger.warning("upload ingest: could not touch %s", document_id, exc_info=True)

    if places is None:
        yield
        return
    waiting = True
    touching = asyncio.create_task(_touch())
    try:
        await places.acquire()
    finally:
        waiting = False  # the database driver can turn the cancel into an error of its own
        touching.cancel()
    try:
        yield
    finally:
        places.release()


async def run_upload_ingest(
    file_path: str,
    user_id: str,
    notebook_ids: list[str],
    content_hash: str | None,
    *,
    skeleton_id: str | None = None,
    semaphore: asyncio.Semaphore | None = None,
    queued: bool = False,
) -> str | None:
    """Ingest one staged upload. Returns the document id, or None on failure.

    Never raises: the caller is a background task or a worker job, and a
    failure is recorded on the document and in the activity log instead. A source
    that is deleted in the meantime is no failure: nothing is recorded for it.
    `queued`: a job of the worker. The queue runs it again if the worker stops.
    """
    from src.agentrag.ingestion.pipeline import ingest_folder
    from src.agentrag.observability.activity import record_event

    parent_dir = staging_dir(file_path, skeleton_id)
    started = time.monotonic()
    doc_id: str | None = None
    segment_count: int | None = None
    error_msg: str | None = None
    run_again = False
    deleted = False
    try:
        async with _turn(semaphore, skeleton_id):
            if skeleton_id and not await _skeleton_exists(skeleton_id):
                # Deleted while it waited: reading it is wasted work.
                logger.info("upload ingest: skeleton %s deleted before ingest; dropping", skeleton_id)
                deleted = True
                return None
            if not os.path.exists(file_path):
                error_msg = f"staged upload missing: {file_path}"
                logger.error("upload ingest: %s (is the staging dir shared with the worker?)", error_msg)
                return None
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
        segment_count = docs[0].get("segments_indexed")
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
            if not skeleton_id:  # an upload is linked at once, and can be removed from a notebook since
                await link_to_notebooks(session, doc.id, notebook_ids)
            await session.commit()
        return doc_id
    except asyncio.CancelledError:
        if not queued:
            error_msg = _INTERRUPTED
        elif time_is_up(started):
            error_msg = (f"The file was not read within {settings.STRUCTMEM_JOB_TIMEOUT_SECONDS} seconds "
                         "(STRUCTMEM_JOB_TIMEOUT_SECONDS).")
        else:
            run_again = True  # and needs the staged file
        raise
    except Exception as exc:
        logger.exception("upload ingest failed for %s", file_path)
        error_msg = (str(exc) or type(exc).__name__)[:500]
        return None
    finally:
        if not run_again:
            shutil.rmtree(parent_dir, ignore_errors=True)
        if error_msg:
            await _mark_failed(doc_id or skeleton_id, error_msg)
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        try:
            if not deleted and not run_again:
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
