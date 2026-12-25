from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
import time
from typing import Any, Literal
import uuid

import elasticsearch
from sqlalchemy import select, update

from src.agentrag.database.models import Document
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.config import settings

from .connectors.folder import FolderConnector
from .parsers.markitdown_parser import MarkItDownParser
from .parsers.excel_parser import ExcelParser
from .parsers.text_file import read_text
from .parsers.pdf_parser import PDFParser
from .parsers.image_parser import ImageParser
from .chunkers.hybrid_chunker import HybridChunker
from .embedders.factory import build_embedding_provider
from .ingest_lock import ingest_lock
from .stores.postgres_store import PostgresStore
from .stores.elasticsearch_store import ElasticsearchStore
from src.agentrag.graph.structmem_service import StructMemService

logger = logging.getLogger(__name__)
from src.agentrag.graph.structmem_sync import index_structmem_views
from src.agentrag.services.document_service import (
    PurgeRef,
    SearchIndexDown,
    current_title,
    groups_of_others,
    known_titles,
    purge_document_artifacts,
    purge_failed,
    purge_if_deleted,
    titles_of_others,
)
from src.agentrag.worker.pool import enqueue_once, get_pool, is_waiting

# Định dạng parse qua PyMuPDF (page-aware, trả về page_data cho image extraction)
_PYMUPDF_SOURCE_TYPES = {"pdf"}


def build_chunk_metadata(source_type: str, document_title: str) -> dict:
    """Metadata stamped onto every search segment.

    PDFs carry which probe arm produced their text. Without that stamp an answer
    cannot be attributed to an arm after the fact, and "measure it on production
    traffic" is not measurable — only assertable. Cheap, and it costs nothing
    while `PDF_PRESERVE_TABLES` stays off (the flag is simply recorded as False).
    """
    meta: dict = {"document_title": document_title}
    if source_type in _PYMUPDF_SOURCE_TYPES:
        meta["pdf_preserve_tables"] = bool(settings.PDF_PRESERVE_TABLES)
    return meta
# Định dạng parse qua MarkItDown (Word, PPTX, HTML)
_MARKITDOWN_SOURCE_TYPES = {"word", "slides", "html", "epub"}
# Định dạng Excel/CSV
_EXCEL_SOURCE_TYPES = {"excel", "csv"}
# Standalone image files — described via Vision LLM
_IMAGE_SOURCE_TYPES = {"image"}
# Audio formats — Whisper transcription
_AUDIO_SOURCE_TYPES = {"audio"}
# The embedding server or the search index cannot be reached, or refuses. That is not the
# fault of the file: the next ones would be read, scans by a model that costs money, and fail too.
_SERVER_AWAY = (ConnectionError, elasticsearch.ConnectionError, SearchIndexDown)


def _embed_input_for_chunk(chunk: dict[str, Any]) -> str:
    """Text to embed/BM25: contextualized when WS1 produced a context_text,
    else the raw content. The original `content` is always what gets cited."""
    ctx = chunk.get("context_text")
    if ctx:
        return f"{ctx}\n\n{chunk['content']}"
    return chunk["content"]


async def _build_and_index_raptor(
    builder: Any,
    es_store: Any,
    leaf_chunks: list[dict[str, Any]],
    document_title: str,
    document_id: str | None = None,
) -> int:
    """Build RAPTOR summary nodes from leaves and index them. Returns count."""
    summary_nodes = await builder.build(leaf_chunks, document_title)
    if not summary_nodes:
        return 0
    title = await current_title(document_id, document_title)
    await es_store.index_segments(summary_nodes, title, document_id=document_id)
    return len(summary_nodes)


def _passages(chunks: list[dict[str, Any]], source_type: str) -> list[dict[str, Any]]:
    """The chunks that search may find. One under 80 characters, often a bare heading, is only
    noise as a hit of its own, so it goes in front of the next one. It used to be dropped, and
    a slide or a section like "Chống chỉ định: eGFR < 30" was nowhere.

    A PDF still drops them: its text has no headings, so they are scraps of a page, and the
    corpus of docs/eval was cut that way.
    """
    if source_type in _PYMUPDF_SOURCE_TYPES:
        return [chunk for chunk in chunks if len(chunk["content"].strip()) >= 80]

    def with_text(chunk: dict[str, Any], *parts: str) -> dict[str, Any]:
        text = "\n\n".join(parts)
        return {**chunk, "content": text, "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()}

    kept: list[dict[str, Any]] = []
    short: list[str] = []
    for chunk in chunks:
        short.append(chunk["content"].strip())
        if len("\n\n".join(short)) >= 80:
            kept.append(with_text(chunk, *short))
            short = []
    if short and kept:
        kept[-1] = with_text(kept[-1], kept[-1]["content"], *short)
    return kept


def _contextualize_skip_reason(source_type: str, n_chunks: int) -> str | None:
    """Why contextual retrieval is skipped for this document, or None.

    Spreadsheet rows already carry their column headers, and one LLM call per
    row-chunk made a 5.9k-row workbook cost a corpus pass (~1 h). Past
    CONTEXTUAL_MAX_CHUNKS the prefix (first CONTEXTUAL_MAX_DOC_CHARS of the
    document) no longer situates most chunks, so the calls buy little."""
    if source_type in _EXCEL_SOURCE_TYPES:
        return "spreadsheet"
    cap = settings.CONTEXTUAL_MAX_CHUNKS
    if cap and n_chunks > cap:
        return f"{n_chunks} chunks > CONTEXTUAL_MAX_CHUNKS={cap}"
    return None


async def _mark_ingest_progress(source_id: str, done: int, total: int) -> None:
    """Show progress on an upload's skeleton row while it is parsed/embedded.

    The row used to stay "pending" until the chunks were saved, so a long
    ingest looked stuck. Only a row still pending/parsing is touched (a folder
    ingest has no skeleton row: nothing to update). Best effort."""
    try:
        async with AsyncSessionLocal() as s:
            await s.execute(
                update(Document)
                .where(
                    Document.source_id == source_id,
                    Document.graph_status.in_(("pending", "parsing")),
                )
                .values(graph_status="parsing", parse_done_pages=done, parse_total_pages=total)
            )
            await s.commit()
    except Exception:  # noqa: BLE001 — progress is cosmetic
        logger.debug("ingest progress update failed for %s", source_id, exc_info=True)


async def _kept_title(session: Any, doc: dict[str, Any]) -> str | None:
    """The name this document already has: given at upload, or by a rename. A
    file only knows its file name. Rows are preferred as in PostgresStore."""
    rows = await session.execute(
        select(Document.title)
        .where(Document.source_id == doc["source_id"])
        .order_by(
            Document.user_id.is_(None).desc(),
            Document.graph_status.in_(("pending", "parsing")).desc(),
            (Document.content_hash == doc["content_hash"]).desc(),
            Document.created_at,
        )
        .limit(1)
    )
    return rows.scalar()


async def _indexed_duplicate_of(source_bytes_sha: str | None, source_id: str) -> str | None:
    """Id of a shared-corpus document holding the same file bytes under another
    source_id, with segments; None means ingest the file.

    Only for a source_id never ingested before: an existing one always goes
    through the normal replace path, or editing a file into a copy of a
    sibling would keep serving its old content. Shared corpus only (user_id
    NULL — folder ingest never sets an owner): a user's private upload must
    not make the shared copy disappear. A copy without segments (failed
    parse) is no copy to fall back on.
    """
    if not source_bytes_sha:
        return None
    from sqlalchemy import exists

    from src.agentrag.database.models import Segment

    async with AsyncSessionLocal() as session:
        known = await session.execute(
            select(Document.id).where(Document.source_id == source_id).limit(1)
        )
        if known.scalar_one_or_none() is not None:
            return None
        row = await session.execute(
            select(Document.id)
            .where(
                Document.source_bytes_sha == source_bytes_sha,
                Document.user_id.is_(None),
                exists().where(Segment.document_id == Document.id),
                Document.graph_status.is_distinct_from("pending"),
                Document.graph_status.is_distinct_from("parsing"),
            )
            .order_by(Document.created_at)
            .limit(1)
        )
        found = row.scalar_one_or_none()
    return str(found) if found else None


def _vision_job_id(document_id: Any, content_hash: str) -> str:
    """One per version of a document: a second job would store every description twice."""
    return f"vision_extract:{document_id}:{content_hash}"


async def _pictures_waiting(document_id: Any, content_hash: str) -> bool:
    try:
        return await is_waiting(get_pool(), _vision_job_id(document_id, content_hash))
    except Exception:  # noqa: BLE001 — no queue, so nothing waits in it
        logger.warning("could not ask for the vision job of %s", document_id, exc_info=True)
        return False


async def _report_failure(report: dict[str, Any], reason: str) -> None:
    """Say why, in the report and on the document if the file came that far."""
    report["status"], report["skip_reason"] = "failed", reason
    if "document_id" not in report:
        return
    if await purge_if_deleted(report["document_id"], report["title"], report["source_id"]):
        report["status"] = "deleted"
        return
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Document)
            .where(Document.id == report["document_id"])
            .values(
                graph_synced=False,
                graph_status="failed",
                graph_last_error=reason[:8000],
                graph_failed_chunks=report.get("graph_chunks", 0),
            )
        )
        await session.commit()


async def ingest_folder(
    folder_path: str,
    graph_ingest_mode: Literal["sync", "async"] | None = None,
    user_id: str | None = None,
    only: set[str] | None = None,
    defer_enrichment: bool = False,
    skip_content_duplicates: bool = True,
    document_id: str | None = None,
) -> dict[str, Any]:
    """
    Ingest thư mục: hỗ trợ .md, .pdf, .docx, .xlsx, .xls, .csv
    graph_ingest_mode: override env STRUCTMEM_INGEST_MODE (sync = chờ Graphiti xong; async = hàng đợi).
    defer_enrichment: (async mode only) index plain chunks, mark the document
        searchable, and run contextual retrieval + RAPTOR in the background
        `enrich_segments` job instead of ahead of "searchable".
    skip_content_duplicates: skip a NEW source_id whose file bytes are already
        indexed in the shared corpus (status "duplicate", document_id = the
        existing copy). Dedupe used to be by source_id only, and UI uploads are
        stored as <uuid>.pdf, so re-ingesting data/originals turned 35 files
        into 122 documents (2026-09-07). Uploads pass False: their dedupe is
        UPLOAD_DEDUPE_BY_HASH (owner-scoped), before the skeleton.
    document_id: the row that an upload created for its one file. That row is
        filled, never a new one: if it is gone, somebody deleted the source, and
        the report says "deleted".
    """
    mode = graph_ingest_mode or settings.STRUCTMEM_INGEST_MODE
    defer_mode = defer_enrichment and mode == "async"

    connector = FolderConnector(folder_path)
    documents = connector.list_documents()
    if only:
        # Targeted re-ingest. Repairing a handful of damaged documents should
        # not cost a whole-corpus pass — contextualisation alone is ~1 LLM call
        # per chunk, so a full run is thousands of calls and real money. Filter
        # by source_id so the folder root (and therefore every source_id) stays
        # identical; ingesting a subset from a different directory would mint
        # new source_ids and duplicate the documents instead of replacing them.
        documents = [d for d in documents if d["source_id"] in only]
        logger.info("ingest_folder: restricted to %d of the scanned documents",
                    len(documents))

    pdf_parser = PDFParser()
    markitdown_parser = MarkItDownParser()
    excel_parser = ExcelParser()

    # Image parser — only instantiated when VISION_PROVIDER is configured
    image_parser: ImageParser | None = None
    if settings.VISION_PROVIDER is not None:
        from src.agentrag.services.llm_gateway import LLMGateway
        image_parser = ImageParser(LLMGateway())
    search_chunker = HybridChunker(
        max_tokens=settings.SEARCH_CHUNK_MAX_TOKENS,
        overlap_tokens=settings.SEARCH_CHUNK_OVERLAP_TOKENS,
        tokenizer_model=settings.CHUNK_TOKENIZER_MODEL,
        split_on_headings=True,
        split_on_paragraphs=settings.SEARCH_CHUNK_BY_PARAGRAPH,
    )
    graph_chunker = HybridChunker(
        max_tokens=settings.STRUCTMEM_CHUNK_MAX_TOKENS,
        overlap_tokens=settings.STRUCTMEM_CHUNK_OVERLAP_TOKENS,
        tokenizer_model=settings.CHUNK_TOKENIZER_MODEL,
        split_on_headings=True,
        split_on_paragraphs=False,
    )
    embedder = build_embedding_provider(settings)
    pg_store = PostgresStore()
    es_store = ElasticsearchStore()

    structmem_service: StructMemService | None = None
    if mode == "sync":
        structmem_service = StructMemService()

    async def ingest_file(doc: dict[str, Any], report: dict[str, Any]) -> None:
        """Read, store and index one file. `report` is filled on the way: when this
        raises, it tells how far the file came."""
        if "error" in doc:
            raise doc["error"]
        async with AsyncSessionLocal() as session:
            doc["title"] = report["title"] = await _kept_title(session, doc) or doc["title"]
            file_path = doc["file_path"]
            timings: dict[str, float] = {}
            report["timings_ms"] = timings
            _pdf_images: list[dict] = []

            if skip_content_duplicates:
                dup_of = await _indexed_duplicate_of(doc.get("source_bytes_sha"), doc["source_id"])
                if dup_of:
                    report["status"] = "duplicate"
                    report["duplicate_of"] = dup_of
                    report["document_id"] = dup_of
                    logger.info("ingest: %r has the same content as document %s; skipped",
                                doc["source_id"], dup_of)
                    return

            unchanged = await pg_store.unchanged_document(
                session, doc, _pictures_waiting, uuid.UUID(document_id) if document_id else None)
            await session.rollback()  # reading the file can take an hour: not inside a transaction
            if unchanged:
                report["status"] = "skipped"
                report["document_id"] = str(unchanged)
                report["skip_reason"] = (
                    "This file is indexed already. New chunk, context or embedding settings "
                    "reach it only after you delete the document and ingest it again."
                )
                return

            # ── Parse theo source_type ─────────────────────────────────────
            # In a thread. That can take minutes, in which the worker renews its sign of life
            # and the api answers others.
            source_type = doc.get("source_type", "markdown")
            await _mark_ingest_progress(doc["source_id"], 0, 0)
            t0 = time.perf_counter()

            if source_type in _IMAGE_SOURCE_TYPES:
                if image_parser is None:
                    report["status"] = "skipped"
                    report["skip_reason"] = "VISION_PROVIDER not configured"
                    return
                parse_result = await image_parser.parse(file_path, doc["source_id"])
                content = parse_result["parsed_content"]
                report["pages"] = 1
                # Inject image URL into metadata so it survives chunking → ES
                doc["_image_url"] = parse_result.get("image_url", "")
                doc["_image_path"] = parse_result.get("image_path", "")

            elif source_type in _PYMUPDF_SOURCE_TYPES:
                try:
                    parse_result = await asyncio.to_thread(pdf_parser.parse, file_path)
                    if image_parser is not None:
                        _pdf_images = await asyncio.to_thread(
                            pdf_parser.extract_images, file_path, doc["source_id"])
                except asyncio.CancelledError:
                    pdf_parser.stop()
                    raise
                content = parse_result["parsed_content"]
                report["pages"] = parse_result.get("pages", 1)

            elif source_type in _MARKITDOWN_SOURCE_TYPES:
                parse_result = await asyncio.to_thread(markitdown_parser.parse, file_path)
                content = parse_result["parsed_content"]
                report["pages"] = parse_result.get("pages", 1)

            elif source_type in _EXCEL_SOURCE_TYPES:
                parse_result = await asyncio.to_thread(
                    excel_parser.parse, file_path, mode=settings.EXCEL_INGEST_MODE)
                content = parse_result["parsed_content"]
                report["sheets"] = parse_result.get("sheets", [])
                report["total_rows"] = parse_result.get("total_rows", 0)

            elif source_type in _AUDIO_SOURCE_TYPES:
                from .parsers.audio_parser import AudioParser
                audio_parser = AudioParser()
                parse_result = await asyncio.to_thread(audio_parser.parse, file_path, doc["title"])
                content = parse_result["content"]
                _md = parse_result.get("metadata", {}) or {}
                report["audio_duration_s"] = _md.get("duration_s")
                report["audio_language"] = _md.get("language")
                report["audio_segments"] = len(_md.get("segments", []) or [])

            else:
                # markdown — đọc trực tiếp
                content = read_text(file_path)

            timings["parse_ms"] = (time.perf_counter() - t0) * 1000
            # ──────────────────────────────────────────────────────────────

            t0 = time.perf_counter()
            chunks_search = search_chunker.chunk(
                content, metadata=build_chunk_metadata(source_type, doc["title"])
            )
            chunks_search = _passages(chunks_search, source_type)
            timings["chunk_search_ms"] = (time.perf_counter() - t0) * 1000

            # Enrich standalone image chunks with segment_type + image metadata
            if source_type in _IMAGE_SOURCE_TYPES:
                img_url = doc.get("_image_url", "")
                img_path = doc.get("_image_path", "")
                for c in chunks_search:
                    c["segment_type"] = "image"
                    c.setdefault("metadata", {})
                    c["metadata"]["image_url"] = img_url
                    c["metadata"]["image_path"] = img_path
                    if c.get("page_start") is None:
                        c["page_start"] = 1
                        c["page_end"] = 1

            # Tag spreadsheet chunks as tabular so retrieval + the structured
            # SQL pipeline's corpus-aware gate can recognise them as structured
            # data (the content already carries `### Sheet:` / ```csv markers).
            if source_type in _EXCEL_SOURCE_TYPES:
                for c in chunks_search:
                    c["segment_type"] = "table"

            # Add image chunks extracted from PDF pages.
            # In async mode: skip vision LLM describe inline; queue ARQ job sau
            # khi PG/ES text segments saved (search ready ngay).
            _pending_vision_records: list[dict] = []
            if _pdf_images:
                if settings.VISION_INGEST_MODE == "sync":
                    next_pos = len(chunks_search)
                    for img in _pdf_images:
                        description = await image_parser.describe(  # type: ignore[union-attr]
                            img["bytes"], img["mime"], context=doc["title"]
                        )
                        if not description or description.startswith("[image"):
                            continue
                        img_chunk: dict = {
                            "content": description,
                            "content_hash": hashlib.sha256(description.encode("utf-8")).hexdigest(),
                            "segment_type": "image",
                            "section_path": f"page_{img['page']}_image",
                            "position": next_pos,
                            "page_start": img["page"],
                            "page_end": img["page"],
                            "metadata": {
                                "document_title": doc["title"],
                                "image_url": img["url"],
                                "image_path": img["path"],
                            },
                        }
                        chunks_search.append(img_chunk)
                        next_pos += 1
                else:
                    # async: persist refs only (no bytes — worker reads from disk)
                    _pending_vision_records = [
                        {"page": img["page"], "path": img["path"],
                         "url": img["url"], "mime": img["mime"]}
                        for img in _pdf_images
                    ]
                report["pdf_images"] = len(_pdf_images)

            if not chunks_search and not _pending_vision_records:
                # Saving it would replace what is indexed with nothing and call it done.
                report["status"] = "skipped"
                report["skip_reason"] = (
                    "No readable text was found: nothing in this file is at least 80 characters long. "
                    "A scan needs OCR."
                )
                return

            t0 = time.perf_counter()
            chunks_graph = graph_chunker.chunk(
                content, metadata={"document_title": doc["title"]}
            )
            timings["chunk_graph_ms"] = (time.perf_counter() - t0) * 1000

            # S5 — tag chunks with system_tag / specialty_tag / canonical_terms
            # via SectionTagger (lazy import to avoid hard dep when feature off).
            if settings.TAGGING_ENABLED:
                t0 = time.perf_counter()
                from .section_tagger import SectionTagger
                _tagger = SectionTagger()
                chunks_search = [await _tagger.tag_chunk(c) for c in chunks_search]
                timings["tagging_ms"] = (time.perf_counter() - t0) * 1000

            # WS1 — Contextual Retrieval: add a situating context sentence per
            # chunk BEFORE embedding so dense + BM25 see the contextualized text.
            await _mark_ingest_progress(doc["source_id"], 0, len(chunks_search))
            ctx_skip = _contextualize_skip_reason(source_type, len(chunks_search))
            # Image-only documents are all image segments, which the deferred
            # job does not read (vision adds those later) — keep them inline.
            defer = defer_mode and source_type not in _IMAGE_SOURCE_TYPES
            want_contextualize = settings.CONTEXTUAL_RETRIEVAL_ENABLED and not ctx_skip
            # A summary tree over table rows is not useful, and on a big
            # workbook it is hundreds more LLM calls.
            want_raptor = settings.RAPTOR_ENABLED and source_type not in _EXCEL_SOURCE_TYPES
            if settings.CONTEXTUAL_RETRIEVAL_ENABLED and ctx_skip:
                report["contextualize_skipped"] = ctx_skip
                logger.info("contextualize skipped for %r: %s", doc["title"], ctx_skip)
            elif want_contextualize and defer:
                report["contextualize"] = "deferred"
            elif want_contextualize:
                t0 = time.perf_counter()
                from src.agentrag.ingestion.contextualizer import Contextualizer
                from src.agentrag.services.llm_gateway import LLMGateway

                _sid = doc["source_id"]

                async def _progress(done: int, total: int, _sid: str = _sid) -> None:
                    await _mark_ingest_progress(_sid, done, total)

                chunks_search = await Contextualizer(LLMGateway()).contextualize_chunks(
                    doc_text=content,
                    chunks=chunks_search,
                    document_title=doc["title"],
                    doc_key=doc.get("source_bytes_sha"),
                    on_progress=_progress,
                )
                timings["contextualize_ms"] = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            texts = [_embed_input_for_chunk(c) for c in chunks_search]
            embeddings = await embedder.embed(texts)
            for c, emb in zip(chunks_search, embeddings):
                c["embedding"] = emb
            timings["embed_ms"] = (time.perf_counter() - t0) * 1000

            # Before the save: the passages it replaces know what the document was first called.
            titles = await known_titles(
                session, Document.id == uuid.UUID(document_id) if document_id else Document.source_id == doc["source_id"]
            )
            merged_ids: list[str] = []
            doc_id, status = await pg_store.save_document_and_segments(
                session, doc, chunks_search, merged_ids=merged_ids,
                document_id=uuid.UUID(document_id) if document_id else None,
            )
            report["document_id"] = str(doc_id)
            if status == "replaced":
                # The same path is a new version. It can also be the file of another folder.
                logger.info("%s replaced the older file of that name", doc["source_id"])
                report["replaced"], status = True, "ingested"
            report["status"] = status

            if status == "skipped":
                return

            if status not in ("retry", "deleted"):
                t0 = time.perf_counter()
                doc["title"] = await current_title(doc_id, doc["title"])
                # index_segments assigns a fresh uuid4 _id per chunk, so it
                # APPENDS — re-ingesting a document leaves its previous chunks in
                # place and retrieval then serves both generations at once. Purge
                # the document's ES docs first so a re-ingest replaces rather
                # than accumulates.
                titles.add(doc["title"])
                group_id = StructMemService.normalize_group_id(doc["source_id"])
                purged = await es_store.delete_document(
                    titles - await titles_of_others(session, titles, doc_id),
                    document_id=str(doc_id),
                    group_id=None if await groups_of_others(session, {group_id}, doc_id) else group_id,
                    stop_at_error=True,
                )
                if purge_failed(purged):
                    raise SearchIndexDown("The search index does not answer. Try again in a moment.")
                if merged_ids:
                    await purge_document_artifacts([PurgeRef(merged_id, None) for merged_id in merged_ids])
                await es_store.index_segments(
                    chunks_search, doc["title"], document_id=str(doc_id)
                )
                report["segments_indexed"] = len(chunks_search)
                timings["elasticsearch_ms"] = (time.perf_counter() - t0) * 1000
                if want_raptor and defer:
                    report["raptor"] = "deferred"
                elif want_raptor:
                    t0 = time.perf_counter()
                    from src.agentrag.ingestion.raptor import RaptorBuilder
                    from src.agentrag.services.llm_gateway import LLMGateway
                    raptor_count = await _build_and_index_raptor(
                        RaptorBuilder(LLMGateway(), embedder),
                        es_store, chunks_search, doc["title"],
                        document_id=str(doc_id),
                    )
                    timings["raptor_ms"] = (time.perf_counter() - t0) * 1000
                    report["raptor_summary_nodes"] = raptor_count
            else:
                timings["elasticsearch_ms"] = 0.0

            # Deleted while it was read or indexed. The reading also left pictures.
            if await purge_if_deleted(doc_id, doc["title"], doc["source_id"]):
                report["status"] = "deleted"
                return

            skip_graph = not settings.STRUCTMEM_ENABLED or (
                settings.STRUCTMEM_SKIP_SPREADSHEETS and source_type in _EXCEL_SOURCE_TYPES
            )
            try:
                if skip_graph:
                    # Searchable now, and nothing else will run: done.
                    _pages = int(report.get("pages") or 0)
                    await session.execute(
                        update(Document)
                        .where(Document.id == doc_id)
                        .values(
                            graph_synced=False,
                            graph_status="done",
                            graph_last_error=None,
                            graph_total_chunks=0,
                            graph_processed_chunks=0,
                            graph_failed_chunks=0,
                            parse_total_pages=_pages,
                            parse_done_pages=_pages,
                        )
                    )
                    report["graph_status"] = "done"
                    report["graph_skipped"] = "spreadsheet"
                    timings["structmem_ms"] = 0.0
                    try:
                        from src.agentrag.common.progress import publish_progress
                        await publish_progress(user_id, str(doc_id), "done")
                    except Exception:
                        pass
                elif mode == "sync":
                    assert structmem_service is not None
                    t0 = time.perf_counter()
                    structmem_results = await structmem_service.sync_chunks(
                        chunks=chunks_graph,
                        group_id=doc["source_id"],
                        document_ref=str(doc_id),
                    )
                    group_id = StructMemService.normalize_group_id(doc["source_id"])
                    sm_stats = await index_structmem_views(
                        es_store=es_store,
                        embedder=embedder,
                        structmem_results=structmem_results,
                        document_title=doc["title"],
                        group_id=group_id,
                        document_id=doc_id,
                        content_hash=doc["content_hash"],
                    )
                    if await purge_if_deleted(doc_id, doc["title"], doc["source_id"]):
                        report["status"] = "deleted"
                        return
                    timings["structmem_ms"] = (time.perf_counter() - t0) * 1000
                    await session.execute(
                        update(Document)
                        .where(Document.id == doc_id)
                        .values(
                            graph_synced=True,
                            graph_status="done",
                            graph_last_error=None,
                            graph_total_chunks=len(chunks_graph),
                            graph_processed_chunks=len(chunks_graph),
                            graph_failed_chunks=0,
                        )
                    )
                    report["graph_status"] = "done"
                    report["graph_chunks"] = len(chunks_graph)
                    report["entries_indexed"] = sm_stats["entries_indexed"]
                else:
                    # Text segments are in ES now → the doc is searchable. Mark
                    # it so immediately (chat works); the StructMem extract +
                    # any enrichment runs as the async tail (status → enriching
                    # → done in the worker).
                    _pages = int(report.get("pages") or 0)
                    await session.execute(
                        update(Document)
                        .where(Document.id == doc_id)
                        .values(
                            graph_synced=False,
                            graph_status="searchable",
                            graph_last_error=None,
                            graph_total_chunks=len(chunks_graph),
                            graph_processed_chunks=0,
                            graph_failed_chunks=0,
                            parse_total_pages=_pages,
                            parse_done_pages=_pages,
                        )
                    )
                    report["graph_status"] = "searchable"
                    report["graph_chunks"] = len(chunks_graph)
                    timings["structmem_ms"] = 0.0
                    try:
                        from src.agentrag.common.progress import publish_progress
                        await publish_progress(user_id, str(doc_id), "searchable")
                    except Exception:
                        pass

                await session.commit()

                if mode == "async" and not skip_graph:
                    # Cache parsed content so the ARQ worker can read it without
                    # re-parsing (also fixes upload endpoint where temp dir is
                    # deleted before the worker runs).
                    parsed_cache_path: str | None = None
                    try:
                        _cache_dir = Path(settings.STRUCTMEM_CACHE_DIR) / "parsed"
                        _cache_dir.mkdir(parents=True, exist_ok=True)
                        _cache_key = hashlib.sha256(content.encode()).hexdigest()
                        _cache_file = _cache_dir / f"{_cache_key}.txt"
                        if not _cache_file.exists():
                            _cache_file.write_text(content, encoding="utf-8")
                        parsed_cache_path = str(_cache_file)
                    except Exception:
                        pass  # fall back to re-parse in worker
                    await get_pool().enqueue_job(
                        "graph_ingest",
                        document_id=str(doc_id),
                        folder_path=str(Path(folder_path).resolve()),
                        source_id=doc["source_id"],
                        title=doc["title"],
                        parsed_cache_path=parsed_cache_path,
                        content_hash=doc["content_hash"],
                    )

                if defer and status != "retry" and (want_contextualize or want_raptor):
                    # Own copy of the parsed text: graph_ingest deletes its
                    # cache file when it finishes, possibly before this job
                    # reads it.
                    enrich_cache_path: str | None = None
                    try:
                        _cache_dir = Path(settings.STRUCTMEM_CACHE_DIR) / "parsed"
                        _cache_dir.mkdir(parents=True, exist_ok=True)
                        # Per document: two uploads with the same text must
                        # not share (and delete) one file.
                        _f = _cache_dir / f"{doc_id}.enrich.txt"
                        _f.write_text(content, encoding="utf-8")
                        enrich_cache_path = str(_f)
                    except Exception:
                        pass  # the job falls back to the indexed segments
                    try:
                        from .enrich_sweep import enqueue_enrich

                        # Same job id the sweep uses, so it cannot queue a
                        # second copy while this one waits or runs.
                        queued = await enqueue_enrich(
                            get_pool(),
                            document_id=str(doc_id),
                            content_hash=doc.get("content_hash"),
                            title=doc["title"],
                            doc_key=doc.get("source_bytes_sha"),
                            contextualize=want_contextualize,
                            raptor=want_raptor,
                            parsed_cache_path=enrich_cache_path,
                        )
                        # Not queued = the previous generation's job is still
                        # queued/running for this row; it reads the segments
                        # just replaced and stops as stale. The sweep re-queues.
                        report["enrich_status"] = "queued" if queued else "already_queued"
                    except Exception as exc:
                        # Already searchable on plain chunks: losing the
                        # enrichment must not mark the document failed.
                        logger.warning("enrich_segments enqueue failed for %r: %s", doc["title"], exc)
                        report["enrich_status"] = "enqueue_failed"

                # Queue vision describe job nếu async + có pending images
                if _pending_vision_records:
                    queued = await enqueue_once(
                        get_pool(), "vision_extract", _vision_job_id(doc_id, doc["content_hash"]),
                        document_id=str(doc_id),
                        title=doc["title"],
                        image_records=_pending_vision_records,
                        content_hash=doc["content_hash"],
                    )
                    report["vision_status"] = "queued" if queued else "already_queued"
                    report["pdf_images_pending"] = len(_pending_vision_records)
            except Exception:
                report["graph_status"] = "failed"
                report["graph_chunks"] = len(chunks_graph)
                raise

    doc_reports: list[dict[str, Any]] = []
    stopped_by: str | None = None
    for doc in documents:
        report = {"source_id": doc["source_id"], "title": doc["title"]}
        doc_reports.append(report)
        if stopped_by:
            report["status"], report["skip_reason"] = "failed", f"Not read: {stopped_by}"
            continue
        # Until the document has the last status of this run. Another ingest of the same
        # file waits here, and then finds it unchanged.
        async with ingest_lock(doc["source_id"]):
            try:
                await ingest_file(doc, report)
            except Exception as exc:  # noqa: BLE001 — a bad file must not stop the others
                logger.exception("ingest of %r failed", doc["source_id"])
                # Readers see it: with the name of the file, not with its place on the server.
                reason = str(exc).replace(doc["file_path"], Path(doc["file_path"]).name)
                await _report_failure(report, reason or type(exc).__name__)
                if isinstance(exc, _SERVER_AWAY):
                    stopped_by = report["skip_reason"]

    statuses = [report["status"] for report in doc_reports]
    failed = statuses.count("failed")
    totals_ms: dict[str, float] = {}
    for report in doc_reports:
        for k, v in report.get("timings_ms", {}).items():
            totals_ms[k] = totals_ms.get(k, 0.0) + v

    # A new corpus generation now exists — publish it so anything caching an
    # answer derived from the old one stops matching. Best-effort: a failure
    # here must not fail an otherwise successful ingest.
    corpus_version = None
    try:
        from src.agentrag.common.corpus_version import bump_corpus_version

        corpus_version = bump_corpus_version()
    except Exception:
        logger.exception("corpus version bump failed")

    return {
        "status": "success" if not failed else "partial" if failed < len(statuses) else "failed",
        "ingested": statuses.count("ingested"),
        "failed": failed,
        "total": len(documents),
        "left_out": connector.left_out,
        "stopped_by": stopped_by,
        "corpus_version": corpus_version,
        "graph_ingest_mode": mode,
        "chunking": {
            "search_max_tokens": settings.SEARCH_CHUNK_MAX_TOKENS,
            "graph_max_tokens": settings.STRUCTMEM_CHUNK_MAX_TOKENS,
        },
        "timings_ms_totals": totals_ms,
        "documents": doc_reports,
    }
