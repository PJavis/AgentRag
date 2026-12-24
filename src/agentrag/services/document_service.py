"""Deleting and renaming a document — the one implementation every path uses.

Before this, four routes deleted documents four different ways:

- root `DELETE /documents/{id}` removed the Postgres rows only, so the
  document's segments stayed in Elasticsearch and kept being retrieved and
  cited by `/chat`;
- adapter `DELETE /sources/{id}` purged ES and the image folder, but never
  invalidated the answer cache;
- notebook delete with `delete_exclusive_sources` deleted Document rows only;
- account deletion purged ES per title on its own.

A deleted document must stop being retrievable everywhere at once: Postgres,
its ES docs (segments by document_id, memory by StructMem group), its extracted images, and any cached
answer built while it existed (bumping the corpus version re-keys the cache).
"""
from __future__ import annotations

import logging
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select

from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document, Segment

logger = logging.getLogger(__name__)


def legacy_picture_folder(title: str) -> str:
    """The folder of pictures ingested before 2026-12-23. Now: `picture_folder`."""
    return re.sub(r"[^\w\-]", "_", title)[:80]


def delete_original(document_id: str) -> None:
    """Remove the uploaded file kept for "Open original":
    `<ORIGINALS_DIR>/<document id>.<ext>`."""
    if not settings.ORIGINALS_DIR:
        return
    for path in Path(settings.ORIGINALS_DIR).glob(f"{uuid.UUID(document_id)}*"):
        path.unlink(missing_ok=True)


@dataclass(frozen=True)
class PurgeRef:
    """What purging needs from a deleted Document row (read before the delete)."""

    document_id: str
    title: str | None
    source_id: str | None = None
    #: Where its passages say its pictures are. Before 2026-12-23 the folder was
    #: the title at that time, which a rename does not change.
    picture_folders: tuple[str, ...] = ()

    @classmethod
    def of(cls, doc: Any, picture_folders: Any = ()) -> "PurgeRef":
        return cls(str(doc.id), doc.title, getattr(doc, "source_id", None), tuple(picture_folders))


async def search_index_answers() -> bool:
    """Ask before a delete. Without its row nothing can purge the passages of a
    document any more, and they are quoted again when Elasticsearch is back."""
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    return await ElasticsearchStore().client.ping()


SEARCH_INDEX_DOWN = "The search index does not answer, so nothing was deleted. Try again in a moment."


def purge_failed(purged: Any) -> bool:
    """Whether something of a document is still searchable: its entry in the
    result of `purge_document_artifacts`."""
    parts = purged.values() if isinstance(purged, dict) else [purged]
    return any(str(part).startswith("error") for part in parts)


#: "/images/<folder>/<file>" of a passage that describes a picture.
_picture_folder_of_segment = func.split_part(Segment.extra_metadata["image_url"].as_string(), "/", 3)


async def _picture_folders_still_used(folders: set[str]) -> set[str]:
    if not folders:
        return set()
    async with AsyncSessionLocal() as session:
        rows = await session.scalars(
            select(_picture_folder_of_segment).where(_picture_folder_of_segment.in_(folders)).distinct()
        )
        return set(rows)


async def _titles_still_used(titles: list[str]) -> set[str]:
    """Titles another document still carries. Segments are purged by
    document_id, but legacy segments (indexed before that field), entities,
    relationships and older picture folders are keyed by title only, and must
    not be purged while another document uses the title. One query for all titles."""
    if not titles:
        return set()
    async with AsyncSessionLocal() as session:
        rows = await session.execute(
            select(Document.title).where(Document.title.in_(titles)).distinct()
        )
        return {t for (t,) in rows.all()}


async def _source_ids_still_used(source_ids: list[str]) -> set[str]:
    """source_ids another document still carries. StructMem memory is grouped
    by source_id, and legacy uploads used the bare filename, so two users'
    "report.pdf" share one group: purging it would delete the other's memory."""
    if not source_ids:
        return set()
    async with AsyncSessionLocal() as session:
        rows = await session.execute(
            select(Document.source_id).where(Document.source_id.in_(source_ids)).distinct()
        )
        return {s for (s,) in rows.all()}


async def purge_document_artifacts(refs: list[PurgeRef]) -> dict[str, Any]:
    """Best-effort purge of a deleted document's ES docs and images, after the
    Postgres rows are gone. Bumps the corpus version once, only if something
    was purged. Returns per-document results keyed by document id."""
    import asyncio

    from src.agentrag.graph.structmem_service import StructMemService

    unique = list({r.document_id: r for r in refs if r.document_id}.values())
    still_used = await _titles_still_used([r.title for r in unique if r.title])
    groups_used = await _source_ids_still_used([r.source_id for r in unique if r.source_id])
    purged: dict[str, Any] = {}
    folders: set[str] = set()
    removed_any = False
    for ref in unique:
        shared = ref.title in still_used
        removed_any = True
        try:
            from src.agentrag.ingestion.stores.elasticsearch_store import (
                ElasticsearchStore,
            )

            purged[ref.document_id] = await ElasticsearchStore().delete_document(
                ref.title or "",
                document_id=ref.document_id,
                group_id=(
                    StructMemService.normalize_group_id(ref.source_id)
                    if ref.source_id and ref.source_id not in groups_used else None
                ),
                title_shared=shared or not ref.title,
            )
        except Exception as exc:
            logger.warning("ES purge failed for %s (%r): %s", ref.document_id, ref.title, exc)
            purged[ref.document_id] = f"error: {type(exc).__name__}"
        if purge_failed(purged[ref.document_id]):
            logger.error("Document %s is deleted but still searchable. When Elasticsearch works again, run "
                         "scripts/ops/purge_orphan_segments.py --apply", ref.document_id)
        folders.update(ref.picture_folders)
        if ref.source_id and ref.source_id not in groups_used:
            folders.add(picture_folder(ref.source_id))
        if ref.title and not shared:
            folders.add(legacy_picture_folder(ref.title))
    for folder in folders - await _picture_folders_still_used(folders):
        if folder.strip("."):  # "" and ".." would take everything with them
            shutil.rmtree(Path(settings.IMAGE_STORAGE_DIR) / folder, ignore_errors=True)
    if removed_any:
        try:
            from src.agentrag.common.corpus_version import bump_corpus_version

            # Sync redis call — keep it off the event loop.
            await asyncio.to_thread(bump_corpus_version)
        except Exception as exc:
            logger.warning("corpus version bump failed after delete: %s", exc)
    return purged


async def current_title(document_id: Any, otherwise: str) -> str:
    """For work that takes minutes: people rename a document right after uploading it."""
    async with AsyncSessionLocal() as session:
        title = await session.scalar(select(Document.title).where(Document.id == document_id))
    return title or otherwise


async def purge_if_deleted(document_id: Any, title: str, source_id: str | None = None) -> bool:
    """For the same kind of work, after it wrote to the search index: what is written
    after somebody deleted the document would stay there, and no delete could reach it.
    Returns whether the document is gone."""
    async with AsyncSessionLocal() as session:
        if await session.scalar(select(Document.id).where(Document.id == document_id)):
            return False
    logger.info("document %s was deleted while it was being worked on; purged", document_id)
    await purge_document_artifacts([PurgeRef(str(document_id), title, source_id)])
    return True


async def rename_document(session: Any, doc: Document, title: str) -> None:
    """Rename in the search index and on the row; the caller commits.

    The index comes first and may raise. Searches match on its title, so a new
    name in Postgres only made the document impossible to find."""
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    namesake = await session.scalar(
        select(Document.id).where(Document.title == doc.title, Document.id != doc.id).limit(1)
    )
    await ElasticsearchStore().rename_document(
        str(doc.id), None if namesake else doc.title, title
    )
    doc.title = title


async def delete_document(document_id: uuid.UUID) -> dict[str, Any] | None:
    """Delete one document everywhere. Returns None when it does not exist."""
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, document_id)
        if doc is None:
            return None
        ref, = await delete_documents_in_session(session, [doc])
        await session.commit()
    purged = await purge_document_artifacts([ref])
    return {"document_id": str(document_id), "title": ref.title, "purged": purged.get(ref.document_id, {})}


async def delete_documents_in_session(session, docs: list[Document]) -> list[PurgeRef]:
    """Delete Document rows (and their segments) inside a caller's transaction.

    Returns the refs to hand to `purge_document_artifacts` AFTER the caller
    commits — purging before the commit would leave ES empty for rows a failed
    transaction kept.
    """
    # The rows first: an ingest that is saving passages for one of them comes before
    # this, so that they are deleted too, or after it, and finds no row any more.
    await session.execute(
        select(Document.id).where(Document.id.in_([d.id for d in docs])).order_by(Document.id).with_for_update()
    )
    refs: list[PurgeRef] = []
    for doc in docs:
        folders = await session.scalars(
            select(_picture_folder_of_segment).where(Segment.document_id == doc.id).distinct()
        )
        refs.append(PurgeRef.of(doc, (f for f in folders if f)))
        await session.execute(delete(Segment).where(Segment.document_id == doc.id))
        await session.delete(doc)
    return refs
