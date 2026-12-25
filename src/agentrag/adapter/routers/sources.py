"""Source endpoints: map open-notebook Sources to AgentRag Documents."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.adapter.models import Limit, Offset, SourceResponse, SourceStatusResponse, SourceUpdate
from src.agentrag.adapter.upload_dedupe import find_existing_document, hash_bytes
from src.agentrag.common.streaming import stream_response
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.locks import CHANGES
from src.agentrag.database.models import Document, Project, Segment
from src.agentrag.ingestion.connectors.folder import (
    SOURCE_TYPE_BY_EXT,
    content_cache_key,
)
from src.agentrag.ingestion.ingest_lock import ingest_lock
from src.agentrag.ingestion.upload_jobs import (
    link_to_notebooks,
    lock_notebooks,
    run_upload_ingest,
    staging_dir,
    upload_job_id,
)
from src.agentrag.services.document_service import rename_document

router = APIRouter(prefix="/sources")
logger = logging.getLogger(__name__)


def _parse_source_id(source_id: str) -> uuid.UUID:
    """Strip optional 'source:' prefix and parse UUID."""
    clean = source_id.removeprefix("source:")
    return uuid.UUID(clean)


# queued = ES indexing done (searchable); only "pending" means still processing
_STATUS_MAP = {
    "pending": "processing",
    "parsing": "processing",
    "queued": "completed",
    "processing": "processing",
    # searchable+ = text indexed → usable for chat (enrichment may still run).
    "searchable": "completed",
    "enriching": "completed",
    "done": "completed",
    "done_partial": "completed",
    "failed": "failed",
    None: "processing",
}


async def _segment_count(session, doc_id) -> int:
    row = await session.execute(
        select(func.count()).where(Segment.document_id == doc_id)
    )
    return row.scalar() or 0


async def _counts(session, column, doc_ids: list[uuid.UUID]) -> dict[uuid.UUID, int]:
    """Rows per document; `column` is the foreign key to the document."""
    rows = await session.execute(select(column, func.count()).where(column.in_(doc_ids)).group_by(column))
    return {doc_id: count for doc_id, count in rows}


import re as _re

# Matches empty-src markdown image refs like ![alt]() that some PDF parsers emit
# for figures they couldn't extract; we drop these from the rendered preview.
_EMPTY_IMG_RE = _re.compile(r"!\[([^\]]*)\]\(\s*\)")


async def _stitched_full_text(session, doc_id) -> str | None:
    """Concatenate all segment contents ordered by position for preview UI.

    Image-type segments (vision-described page bitmaps) are emitted as
    `![alt](url)` markdown so the frontend renders the actual figure. Empty
    `![]()` refs in text segments are stripped to avoid broken <img> elements.
    """
    rows = (
        await session.execute(
            select(
                Segment.content,
                Segment.section_path,
                Segment.position,
                Segment.segment_type,
                Segment.extra_metadata,
            )
            .where(Segment.document_id == doc_id)
            .order_by(Segment.position.asc())
        )
    ).all()
    if not rows:
        return None
    parts: list[str] = []
    for content, section_path, _pos, segment_type, metadata in rows:
        if segment_type == "image":
            url = ""
            if isinstance(metadata, dict):
                url = metadata.get("image_url") or metadata.get("image_path") or ""
            alt = (content or "image").splitlines()[0][:200]
            if url:
                parts.append(f"![{alt}]({url})")
            else:
                parts.append(f"_[image]_ {content or ''}")
            continue
        if section_path:
            parts.append(f"## {section_path}")
        if content:
            parts.append(_EMPTY_IMG_RE.sub("", content))
    return "\n\n".join(p for p in parts if p) if parts else None


def _original_path(doc: Document) -> str | None:
    """The stored file: `<document id><extension>` for an upload, the source id
    for a document ingested from the originals folder itself. The extension is the
    file's: `source_type` ("word", "image", …) names no file after the ingest."""
    if not settings.ORIGINALS_DIR or not doc.source_id:
        return None
    upload = f"{doc.id}{os.path.splitext(doc.source_id)[1]}"
    for name in (upload, doc.source_id):
        path = os.path.join(settings.ORIGINALS_DIR, name)
        if os.path.isfile(path):
            return path
    return None


def _refuse_unreadable(filename: str) -> None:
    """Say so now. The ingest skips such a file, minutes later and out of sight."""
    ext = os.path.splitext(filename)[1].lower()
    kind = SOURCE_TYPE_BY_EXT.get(ext)
    if kind is None:
        raise HTTPException(
            415, f"{ext or 'Files without an extension'}: not supported. Readable: {' '.join(sorted(SOURCE_TYPE_BY_EXT))}"
        )
    if kind == "image" and not settings.VISION_PROVIDER:
        raise HTTPException(415, "Pictures need a vision model, and none is set up (VISION_PROVIDER).")


async def _existing_notebooks(ids: set[str]) -> list[str]:
    """404 when one of them is gone, for example deleted in another tab."""
    try:
        wanted = {uuid.UUID(i) for i in ids}
    except ValueError:
        raise HTTPException(404, "Notebook not found") from None
    async with AsyncSessionLocal() as session:
        found = await session.execute(select(AdapterNotebook.id).where(AdapterNotebook.id.in_(wanted)))
        if set(found.scalars()) != wanted:
            raise HTTPException(404, "Notebook not found")
    return [str(i) for i in wanted]


async def _doc_to_source(
    session,
    doc: Document,
    notebook_ids: list[str] | None = None,
    *,
    include_full_text: bool = False,
    segments: dict[uuid.UUID, int] | None = None,
    insights: dict[uuid.UUID, int] | None = None,
) -> dict:
    """`segments` and `insights`: counts a list has already read for all its rows."""
    status = _STATUS_MAP.get(doc.graph_status, "processing")
    if segments is None:
        segments = await _counts(session, Segment.document_id, [doc.id])
    if insights is None:
        insights = await _counts(session, AdapterSourceInsight.source_id, [doc.id])
    seg_count = segments.get(doc.id, 0)
    full_text = await _stitched_full_text(session, doc.id) if include_full_text else None
    original_path = _original_path(doc)
    asset = None
    if original_path:
        asset = {"file_path": f"{doc.title}{Path(original_path).suffix}", "url": None}
    return SourceResponse(
        id=str(doc.id),
        title=doc.title,
        topics=None,
        asset=asset,
        full_text=full_text,
        embedded=seg_count > 0,
        embedded_chunks=seg_count,
        insights_count=insights.get(doc.id, 0),
        created=doc.created_at.isoformat() if doc.created_at else "",
        updated=(doc.updated_at or doc.created_at).isoformat() if (doc.updated_at or doc.created_at) else "",
        status=status,
        message=doc.graph_last_error or "",
        notebooks=notebook_ids,
        ingest_stage=doc.graph_status,
        parse_total_pages=doc.parse_total_pages,
        parse_done_pages=doc.parse_done_pages,
        graph_total_chunks=doc.graph_total_chunks,
        graph_processed_chunks=doc.graph_processed_chunks,
    ).model_dump()


@router.get("")
async def list_sources(
    notebook_id: str | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
    sort_by: str = "created",
    sort_order: str = "desc",
):
    async with AsyncSessionLocal() as session:
        if notebook_id:
            doc_ids = (
                await session.execute(
                    select(adapter_notebook_sources.c.document_id).where(
                        adapter_notebook_sources.c.notebook_id == uuid.UUID(notebook_id)
                    )
                )
            ).scalars().all()
            q = select(Document).where(Document.id.in_(doc_ids))
        else:
            q = select(Document)

        # updated_at is empty until the first change; the id keeps pages apart when
        # several sources carry the same moment.
        order_col = Document.created_at if sort_by == "created" else func.coalesce(Document.updated_at, Document.created_at)
        q = q.order_by(order_col.desc() if sort_order == "desc" else order_col.asc(), Document.id)
        q = q.offset(offset).limit(limit)
        docs = (await session.execute(q)).scalars().all()

        ids = [doc.id for doc in docs]
        segments = await _counts(session, Segment.document_id, ids)
        insights = await _counts(session, AdapterSourceInsight.source_id, ids)
        links = adapter_notebook_sources.c
        notebooks: dict[uuid.UUID, list[str]] = {}
        for doc_id, nb_id in await session.execute(
            select(links.document_id, links.notebook_id).where(links.document_id.in_(ids))
        ):
            notebooks.setdefault(doc_id, []).append(str(nb_id))
        return [
            await _doc_to_source(
                session, doc, notebooks.get(doc.id, []), segments=segments, insights=insights
            )
            for doc in docs
        ]


# Concurrent-upload throttle: prevent the same user spamming uploads from
# all running in parallel and saturating the ingestion pipeline.
_UPLOAD_SEMAPHORES: dict[str, asyncio.Semaphore] = {}


def _user_upload_semaphore(user_id: str) -> asyncio.Semaphore:
    sem = _UPLOAD_SEMAPHORES.get(user_id)
    if sem is None:
        sem = asyncio.Semaphore(2)  # at most 2 concurrent ingests per user
        _UPLOAD_SEMAPHORES[user_id] = sem
    return sem


# arq's default health-check key for the default queue.
_WORKER_HEALTH_KEY = "arq:queue:health-check"


def _short_name(filename: str) -> str:
    """File systems allow 255 bytes in a name, and a Vietnamese letter takes up to three."""
    stem, ext = os.path.splitext(filename)
    if len(filename.encode()) <= 200 or len(ext) > 20:
        return filename.encode()[:200].decode(errors="ignore")
    return stem.encode()[: 200 - len(ext.encode())].decode(errors="ignore").rstrip() + ext


def _stage_upload(raw: bytes, source_id: str) -> str:
    """Write a file where the worker finds it: <staging>/<new folder>/<source_id>.
    The ingest scans the new folder, so the path below it becomes the source_id."""
    os.makedirs(settings.UPLOAD_STAGING_DIR, exist_ok=True)
    dest = os.path.join(tempfile.mkdtemp(prefix="upload_", dir=settings.UPLOAD_STAGING_DIR), source_id)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(raw)
    return dest


async def _start_ingest(
    background_tasks: BackgroundTasks,
    dest: str,
    user_id: str,
    notebook_ids: list[str],
    content_hash: str,
    doc_id: str,
    retry_of: str | None = None,
) -> None:
    """In the worker when one is running, else in this process after the response.
    `retry_of`: the source_id of an upload that failed before."""
    if not await _enqueue_upload_ingest(dest, user_id, notebook_ids, content_hash, doc_id, retry_of):
        background_tasks.add_task(
            run_upload_ingest, dest, user_id, notebook_ids, content_hash,
            skeleton_id=doc_id, semaphore=_user_upload_semaphore(user_id),
        )


async def _enqueue_upload_ingest(
    dest: str, user_id: str, notebook_ids: list[str], content_hash: str, skeleton_id: str,
    retry_of: str | None = None,
) -> bool:
    """Hand the staged upload to the ARQ worker. False → caller runs it in-process."""
    if not settings.UPLOAD_INGEST_VIA_WORKER:
        return False
    try:
        from src.agentrag.worker.pool import drop_dead_job, enqueue_once, get_pool

        pool = get_pool()
        if retry_of:
            # A refused delete also marks a source as failed that is being read: that job goes on.
            async with ingest_lock(retry_of, wait=False) as nobody_reads_it:
                if nobody_reads_it:
                    await drop_dead_job(pool, upload_job_id(skeleton_id))
        # A queue with no consumer accepts the job and the doc sits "pending"
        # forever. The worker refreshes this key every health_check_interval.
        if not await pool.exists(_WORKER_HEALTH_KEY):
            import logging

            logging.getLogger(__name__).warning(
                "no live ARQ worker (%s missing); ingesting upload in-process", _WORKER_HEALTH_KEY
            )
            return False
        queued = await enqueue_once(
            pool, "upload_ingest", upload_job_id(skeleton_id),
            file_path=os.path.abspath(dest),
            user_id=user_id,
            notebook_ids=notebook_ids,
            content_hash=content_hash,
            skeleton_id=skeleton_id,
        )
        if not queued:
            # Its job is still in the queue: the worker was restarted in the middle of
            # it. It has its own copy of the file.
            shutil.rmtree(staging_dir(dest, skeleton_id), ignore_errors=True)
        return True
    except Exception:
        import logging

        logging.getLogger(__name__).exception(
            "upload_ingest enqueue failed; ingesting in-process"
        )
        return False


@router.post("")
async def create_source(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(None),
    type: str = Form("upload"),
    notebooks: list[str] = Form(default=[]),
    notebook_id: str = Form(None),
    title: str = Form(None),
    url: str = Form(None),
    content: str = Form(None),
):
    """Upload a file. Returns a placeholder ASAP; ingest runs in background."""
    if file is None and content is None and url is None:
        raise HTTPException(400, "file, content, or url is required")

    identity = getattr(request.state, "auth_identity", None)
    user_id = identity.user_id if identity else "anonymous"

    # Frontend sends `notebooks` as a single JSON-stringified form field
    # (multipart with one entry, not repeated fields). FastAPI then hands us
    # `['["uuid","uuid"]']` instead of `["uuid","uuid"]`. Unwrap that.
    flat_notebooks: list[str] = []
    for raw in (notebooks or []):
        if not isinstance(raw, str):
            continue
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    flat_notebooks.extend(str(x) for x in parsed if x)
                    continue
            except json.JSONDecodeError:
                pass
        flat_notebooks.append(s)
    all_notebooks = await _existing_notebooks({n for n in ([notebook_id] + flat_notebooks) if n})

    if file is not None:
        raw = await file.read()
        if len(raw) == 0:
            raise HTTPException(400, "Uploaded file is empty")
        if len(raw) > settings.UPLOAD_MAX_BYTES:
            raise HTTPException(
                413, f"File exceeds maximum size of {settings.UPLOAD_MAX_BYTES} bytes"
            )
        filename = file.filename or "upload"
    elif content:
        raw = content.encode("utf-8")
        filename = (title or "note") + ".md"
    else:
        raise HTTPException(400, "URL ingestion not yet supported")
    _refuse_unreadable(filename)

    # Same key the ingest stores as Document.content_hash (bytes + parse
    # settings for PDFs), so the skeleton row below matches its ingest.
    content_hash = content_cache_key(raw, os.path.splitext(filename)[1])
    bytes_sha = hash_bytes(raw)
    owner_uuid: uuid.UUID | None = None
    if user_id and user_id != "anonymous":
        try:
            owner_uuid = uuid.UUID(str(user_id))
        except (ValueError, TypeError):
            owner_uuid = None

    # Dedupe: the same owner already has these bytes indexed → link + return it.
    if settings.UPLOAD_DEDUPE_BY_HASH:
        async with AsyncSessionLocal() as session:
            await lock_notebooks(session, [uuid.UUID(n) for n in all_notebooks])
            doc = await find_existing_document(session, bytes_sha, owner_uuid)
            if doc is not None:
                linked = await link_to_notebooks(session, doc.id, all_notebooks)
                payload = await _doc_to_source(session, doc, linked)
                await session.commit()
                payload["deduplicated"] = True
                return payload

    # basename: a client-supplied "../x" must not escape the staging dir.
    filename = _short_name(os.path.basename(filename) or "upload")
    # The document id is minted here so that its source_id is unique per upload.
    # It used to be the bare filename: two users' "report.pdf" then shared a
    # source_id (one StructMem group) and a re-ingest of either purged both.
    doc_uuid = uuid.uuid4()
    source_id = f"{doc_uuid}/{filename}"
    dest = _stage_upload(raw, source_id)

    # Pre-create skeleton Document (status=pending, no segments). Pipeline's
    # postgres_store will detect it by source_id+hash and POPULATE in place
    # → frontend GET /sources sees this row immediately.
    doc_title = (title or "").strip() or os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1].lstrip(".")
    async with AsyncSessionLocal() as session:
        # documents.project_id is NOT NULL — reuse / create default project
        # (pipeline's postgres_store does the same).
        proj = (await session.execute(
            select(Project).where(Project.name == "Default Project").limit(1)
        )).scalar_one_or_none()
        if proj is None:
            proj = Project(name="Default Project", description="Auto created")
            session.add(proj)
            await session.flush()
        # S6 — owner tagging (NULL for anonymous bucket): owner_uuid above
        skeleton = Document(
            id=doc_uuid,
            project_id=proj.id,
            user_id=owner_uuid,
            title=doc_title,
            source_type=ext,
            source_id=source_id,
            content_hash=content_hash,
            source_bytes_sha=bytes_sha,
            graph_synced=False,
            graph_status="pending",
        )
        session.add(skeleton)
        await session.flush()
        linked = await link_to_notebooks(session, skeleton.id, all_notebooks)
        await session.refresh(skeleton)
        payload = await _doc_to_source(session, skeleton, linked)
        await session.commit()

    # S6 — record activity event for the upload
    from src.agentrag.observability.activity import record_event as _record_event
    await _record_event(
        user_id=user_id,
        event_type="source_uploaded",
        target_kind="document",
        target_id=skeleton.id,
        payload={
            "filename": filename,
            "size_bytes": len(raw),
            "content_hash": content_hash,
            "source_type": ext,
        },
    )

    # Persist the raw bytes under data/originals/<doc_id>.<ext> so the user can
    # re-download or open the original in a native viewer. Mirrors the temp file
    # we just wrote — keeps it after the ingest worker tears down its tmp dir.
    if settings.ORIGINALS_DIR:
        try:
            originals_root = os.path.join(settings.ORIGINALS_DIR)
            os.makedirs(originals_root, exist_ok=True)
            original_path = os.path.join(originals_root, f"{skeleton.id}.{ext}")
            with open(original_path, "wb") as fout:
                fout.write(raw)
        except OSError:
            pass  # not fatal — download endpoint will 404 if missing

    await _start_ingest(background_tasks, dest, user_id, all_notebooks, content_hash, str(skeleton.id))
    payload["status"] = "processing"
    return payload


_MIME_BY_EXT = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "doc": "application/msword",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "xls": "application/vnd.ms-excel",
    "csv": "text/csv",
    "md": "text/markdown; charset=utf-8",
    "txt": "text/plain; charset=utf-8",
    "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "png": "image/png", "webp": "image/webp", "gif": "image/gif",
}


@router.get("/{source_id}/download")
async def download_source(source_id: str, request: Request):
    """Serve the original uploaded bytes. Used by the UI 'Open original' button.
    PDFs render inline (browser viewer); other types prompt download.
    """
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, _parse_source_id(source_id))
        if not doc:
            raise HTTPException(404, "Source not found")
        path = _original_path(doc)
        if path is None:
            raise HTTPException(404, "Original file not available")
        suffix = Path(path).suffix
        ext = suffix.lower().lstrip(".")
        mime = _MIME_BY_EXT.get(ext, "application/octet-stream")
        # PDFs / images / text → inline. Office formats → attachment so the
        # browser triggers download instead of showing binary blob.
        inline_types = {"pdf", "md", "txt", "csv", "jpg", "jpeg", "png", "webp", "gif"}
        disposition = "inline" if ext in inline_types else "attachment"
        filename_for_download = f"{doc.title}{suffix}"
        # RFC 5987: non-ASCII filenames must be percent-encoded with charset.
        # HTTP headers are latin-1; raw Vietnamese chars crash starlette.
        from urllib.parse import quote as _q
        ascii_fallback = filename_for_download.encode("ascii", "replace").decode("ascii")
        encoded = _q(filename_for_download, safe="")
        # NOTE: don't pass `filename=` (starlette latin-1 encodes it). Set
        # Content-Disposition manually with RFC 5987 fallback.
        return FileResponse(
            path,
            media_type=mime,
            headers={
                "Content-Disposition": (
                    f'{disposition}; filename="{ascii_fallback}"; '
                    f"filename*=UTF-8''{encoded}"
                )
            },
        )


@router.get("/{source_id}")
async def get_source(source_id: str):
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, _parse_source_id(source_id))
        if not doc:
            raise HTTPException(404, "Source not found")
        nb_ids = (
            await session.execute(
                select(adapter_notebook_sources.c.notebook_id).where(
                    adapter_notebook_sources.c.document_id == doc.id
                )
            )
        ).scalars().all()
        return await _doc_to_source(
            session, doc, [str(n) for n in nb_ids], include_full_text=True
        )


@router.put("/{source_id}")
async def update_source(source_id: str, body: SourceUpdate):
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, _parse_source_id(source_id), with_for_update=CHANGES)
        if not doc:
            raise HTTPException(404, "Source not found")
        title = (body.title or "").strip()
        if title:
            try:
                await rename_document(session, doc, title)
            except Exception:
                logger.exception("rename of %s did not reach the search index", doc.id)
                raise HTTPException(
                    503, "The search index did not take the new name. The source keeps its old one; try again."
                ) from None
        await session.flush()
        await session.refresh(doc)
        payload = await _doc_to_source(session, doc)
        await session.commit()
        return payload


@router.delete("/{source_id}")
async def delete_source(source_id: str):
    from src.agentrag.services import document_service

    try:
        doc_id = _parse_source_id(source_id)
    except ValueError:
        raise HTTPException(404, "Source not found") from None
    try:
        result = await document_service.delete_document(doc_id)
    except document_service.SearchIndexDown:
        raise HTTPException(503, document_service.SEARCH_INDEX_DOWN) from None
    if result is None:
        raise HTTPException(404, "Source not found")
    return {"message": "Source deleted", "purged": result["purged"]}


@router.get("/{source_id}/status")
async def source_status(source_id: str):
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, _parse_source_id(source_id))
        if not doc:
            raise HTTPException(404, "Source not found")
        seg_count = await _segment_count(session, doc.id)
        return SourceStatusResponse(
            id=str(doc.id),
            status=_STATUS_MAP.get(doc.graph_status, "processing"),
            embedded=seg_count > 0,
            embedded_chunks=seg_count,
            message=doc.graph_last_error or "",
        ).model_dump()


@router.get("/progress/stream")
async def progress_stream(request: Request):
    """SSE stream of ingest stage transitions for the current user.

    Each `event: progress` carries `{source_id, stage}`; the frontend refreshes
    its source list on receipt so status chips update live (no polling lag).

    Without Redis it answers 503, so that the browser asks less and less often.
    A stream that breaks after its headers also breaks other requests which
    the web app's proxy sends over the same connections.
    """
    identity = getattr(request.state, "auth_identity", None)
    user_id = identity.user_id if identity else "anonymous"
    if not settings.REDIS_URL:
        raise HTTPException(503, "Live updates are off (REDIS_URL is empty)")
    from redis.asyncio import Redis
    from redis.exceptions import RedisError

    from src.agentrag.common.progress import channel_for
    from src.agentrag.common.redis_options import REDIS_OPTIONS

    client = Redis.from_url(settings.REDIS_URL, **REDIS_OPTIONS)
    ps = client.pubsub()
    try:
        await ps.subscribe(channel_for(user_id))
    except (RedisError, OSError) as exc:
        await client.aclose()
        raise HTTPException(503, "Live updates are unavailable") from exc

    async def gen():
        try:
            yield ": connected\n\n"
            while not await request.is_disconnected():
                msg = await ps.get_message(ignore_subscribe_messages=True, timeout=15.0)
                if msg and msg.get("type") == "message":
                    yield f"event: progress\ndata: {msg['data']}\n\n"
                else:
                    yield ": hb\n\n"  # heartbeat keeps the connection alive
        except (RedisError, OSError) as exc:
            logger.warning("live updates: lost Redis: %s", exc)
        finally:
            try:
                await ps.unsubscribe(channel_for(user_id))
                await ps.aclose()
            except Exception:  # noqa: BLE001
                pass
            await client.aclose()

    return stream_response(gen())


@router.post("/{source_id}/retry")
async def retry_source(source_id: str, background_tasks: BackgroundTasks):
    """Ingest a failed upload again from its stored original. Keeps its id."""
    async with AsyncSessionLocal() as session:
        # Of two quick clicks the second waits here, and then finds nothing to retry.
        doc = await session.get(Document, _parse_source_id(source_id), with_for_update=CHANGES)
        if not doc:
            raise HTTPException(404, "Source not found")
        if doc.graph_status != "failed":
            return await _doc_to_source(session, doc)
        original = _original_path(doc)
        if original is None:
            raise HTTPException(
                409, "The original file is no longer stored. Delete this source and upload the file again."
            )
        doc.graph_status, doc.graph_last_error = "pending", None
        await session.flush()
        await session.refresh(doc)
        payload = await _doc_to_source(session, doc)
        await session.commit()
    await _start_ingest(
        background_tasks,
        _stage_upload(Path(original).read_bytes(), doc.source_id),
        str(doc.user_id or "anonymous"),
        [],
        doc.content_hash,
        str(doc.id),
        retry_of=doc.source_id,
    )
    return payload
