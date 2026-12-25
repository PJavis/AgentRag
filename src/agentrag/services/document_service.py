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

import asyncio
import logging
import re
import shutil
import uuid
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.agentrag.chat.history import CHAT_UPLOADS
from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.locks import STAYS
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
    #: What its passages were called when they were ingested, see `known_titles`.
    first_titles: tuple[str, ...] = ()
    #: Where its passages say its pictures are. Before 2026-12-23 the folder was
    #: the title at that time, which a rename does not change.
    picture_folders: tuple[str, ...] = ()

    @classmethod
    def of(cls, doc: Any, first_titles: Any = (), picture_folders: Any = ()) -> "PurgeRef":
        return cls(str(doc.id), doc.title, getattr(doc, "source_id", None), tuple(first_titles), tuple(picture_folders))

    @property
    def titles(self) -> set[str]:
        return {t for t in (self.title, *self.first_titles) if t}

    @property
    def group_id(self) -> str | None:
        """Where its StructMem memory is."""
        from src.agentrag.graph.structmem_service import StructMemService

        return StructMemService.normalize_group_id(self.source_id) if self.source_id else None


SEARCH_INDEX_DOWN = "The search index does not answer, so the delete is not complete. Try again in a moment."
_HALF_DELETED = ("This source is not completely deleted, because the search index did not answer. Answers may miss "
                 "parts of it. Delete it again, or retry to keep it.")


class SearchIndexDown(Exception):
    """A document could not be taken out of the search index. When it is deleted, its row is
    kept then as well: without it no second delete could reach the passages, and they would be
    quoted for ever. When it is read again, the new version is not added next to the old one."""

    def __init__(self, what: str, begun: Collection[str] = ()):
        super().__init__(what)
        #: Ids of documents that the index may have let go of, in part or completely.
        self.begun = begun


def purge_failed(purged: Any) -> bool:
    """Whether something of a document is still searchable: its entry in the
    result of `purge_document_artifacts`."""
    parts = purged.values() if isinstance(purged, dict) else [purged]
    return any(str(part).startswith("error") for part in parts)


def _purge_begun(purged: Any) -> bool:
    """Whether something of it may be gone. Not when no index could be reached. One that gave
    no answer in time counts: Elasticsearch goes on with what it was told, also later."""
    parts = purged.values() if isinstance(purged, dict) else [purged]
    return any(part and part != "error:ConnectionError" and not str(part).startswith("kept") for part in parts)


#: "/images/<folder>/<file>" of a passage that describes a picture.
_picture_folder_of_segment = func.split_part(Segment.extra_metadata["image_url"].as_string(), "/", 3)


async def _picture_folders_still_used(session: Any, folders: set[str]) -> set[str]:
    if not folders:
        return set()
    return set(await session.scalars(
        select(_picture_folder_of_segment).where(_picture_folder_of_segment.in_(folders)).distinct()
    ))


#: The title a passage was ingested under. A rename does not change it.
_title_of_segment = Segment.extra_metadata["document_title"].as_string()


async def known_titles(session: Any, *of: Any) -> set[str]:
    """What these documents are called, and what they were called when they were ingested.

    Segments are found by document_id, but those indexed before that field (2026-11-09),
    entities, relationships and older picture folders have a title only. That is the present
    one or the first one: before 2026-12-23 a rename did not change the index."""
    first = select(_title_of_segment).join(Document, Document.id == Segment.document_id)
    titles = await session.scalars(select(Document.title).where(*of).union(first.where(*of)))
    return {t for t in titles if t}


async def titles_of_others(session: Any, titles: Any, document_id: Any = None) -> set[str]:
    """Those of `titles` by which a document other than `document_id` is known too. What has
    only such a title may be that document's, and stays."""
    if not titles:
        return set()
    present = select(Document.title).where(Document.title.in_(titles), Document.id.is_distinct_from(document_id))
    first = select(_title_of_segment).where(
        _title_of_segment.in_(titles), Segment.document_id.is_distinct_from(document_id))
    return set(await session.scalars(present.union(first)))


async def owners_of_titles(session: Any) -> dict[str, list[str]]:
    """Every title that a document is known by, and the ids of those documents."""
    present = select(Document.title, Document.id)
    first = select(_title_of_segment, Segment.document_id)
    owners: dict[str, list[str]] = {}
    for title, document_id in await session.execute(present.union(first)):
        if title:
            owners.setdefault(title, []).append(str(document_id))
    return owners


async def groups_of_others(session: Any, groups: Any, document_id: Any = None) -> set[str]:
    """Those of the StructMem `groups` that hold memory of a document other than
    `document_id` too. A group is named after the source_id. Legacy uploads used the bare
    filename, so two users' "report.pdf" share one, and so do "Bỏng.pdf" and "Băng.pdf":
    what is no ASCII letter or digit becomes "_"."""
    from src.agentrag.graph.structmem_service import StructMemService

    source_ids = await session.scalars(select(Document.source_id).where(
        Document.source_id.is_not(None), Document.id.is_distinct_from(document_id)))
    return set(groups) & {StructMemService.normalize_group_id(s) for s in source_ids}


class _Others(NamedTuple):
    """Names of deleted documents that documents which stay have too."""

    titles: set[str]
    groups: set[str]
    source_ids: set[str]


async def _names_of_others(session: Any, refs: list[PurgeRef]) -> _Others:
    source_ids = {r.source_id for r in refs if r.source_id}
    return _Others(
        titles=await titles_of_others(session, {t for r in refs for t in r.titles}),
        groups=await groups_of_others(session, {r.group_id for r in refs}),
        source_ids=set(await session.scalars(
            select(Document.source_id).where(Document.source_id.in_(source_ids)).distinct())),
    )


async def _clear_search_index(refs: list[PurgeRef], others: _Others, *, must: bool) -> dict[str, Any]:
    """Take documents out of the search index. Returns per-document results keyed by
    document id. One that stays searchable raises SearchIndexDown with `must`, and is
    only logged without."""
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    purged: dict[str, Any] = {}
    for ref in refs:
        try:
            purged[ref.document_id] = await ElasticsearchStore().delete_document(
                ref.titles - others.titles,
                document_id=ref.document_id,
                group_id=None if ref.group_id in others.groups else ref.group_id,
                stop_at_error=must,
            )
        except Exception as exc:
            logger.warning("ES purge failed for %s (%r): %s", ref.document_id, ref.title, exc)
            purged[ref.document_id] = f"error: {type(exc).__name__}"
        if purge_failed(purged[ref.document_id]):
            if must:
                raise SearchIndexDown(f"{ref.document_id}: {purged[ref.document_id]}",
                                      begun=[i for i, parts in purged.items() if _purge_begun(parts)])
            logger.error("Document %s is deleted but still searchable. When Elasticsearch works again, run "
                         "scripts/ops/purge_orphan_segments.py --apply", ref.document_id)
    return purged


async def _clean_up(refs: list[PurgeRef], others: _Others, *, pictures: bool = True) -> None:
    """What else is left of documents whose rows are gone: their pictures, and cached answers
    that quote them. A new corpus version makes the cache forget those."""
    if not refs:
        return
    folders: set[str] = set()
    for ref in refs if pictures else ():
        folders.update(ref.picture_folders)
        if ref.source_id and ref.source_id not in others.source_ids:
            folders.add(picture_folder(ref.source_id))
        folders.update(legacy_picture_folder(title) for title in ref.titles - others.titles)
    folders.discard(CHAT_UPLOADS)  # a document can be called that, but these are the pictures of the chats
    async with AsyncSessionLocal() as session:
        folders -= await _picture_folders_still_used(session, folders)
    for folder in folders:
        if folder.strip("."):  # "" and ".." would take everything with them
            shutil.rmtree(Path(settings.IMAGE_STORAGE_DIR) / folder, ignore_errors=True)
    try:
        from src.agentrag.common.corpus_version import bump_corpus_version

        # Sync redis call — keep it off the event loop.
        await asyncio.to_thread(bump_corpus_version)
    except Exception as exc:
        logger.warning("corpus version bump failed after delete: %s", exc)


async def purge_document_artifacts(refs: list[PurgeRef], *, pictures: bool = True) -> dict[str, Any]:
    """Best-effort purge of what documents left behind (ES docs and images), when
    their Postgres rows are gone already. Bumps the corpus version once. Returns
    per-document results keyed by document id."""
    async with AsyncSessionLocal() as session:
        others = await _names_of_others(session, refs)
    # Without a connection to the database: this takes 10 s for each document when the index refuses.
    purged = await _clear_search_index(refs, others, must=False)
    await _clean_up(refs, others, pictures=pictures)
    return purged


#: Deletes at a time. Each keeps its transaction, and with it a connection to the database,
#: until the search index has answered, and there are 15 connections for everybody.
DELETES_AT_ONCE = 5


class _Line:
    def __init__(self) -> None:
        self.turns = asyncio.Semaphore(DELETES_AT_ONCE)
        self.refused = 0


#: One for each event loop: a semaphore belongs to the loop in which somebody first waited for it.
_lines: WeakKeyDictionary[asyncio.AbstractEventLoop, _Line] = WeakKeyDictionary()


@asynccontextmanager
async def deleting() -> AsyncIterator[AsyncSession]:
    """The session for a delete that ends with `commit_delete`, when it is its turn. If the
    search index refuses another one meanwhile, this one is given up as well: it would only
    take its 10 s to find out the same."""
    line = _lines.setdefault(asyncio.get_running_loop(), _Line())
    refused = line.refused
    async with line.turns:
        if line.refused != refused:
            raise SearchIndexDown("the search index has just refused another delete")
        try:
            async with AsyncSessionLocal() as session:
                yield session
        except SearchIndexDown:
            line.refused += 1
            raise


async def commit_delete(session: AsyncSession, refs: list[PurgeRef]) -> dict[str, Any]:
    """Commit a transaction that has deleted the rows of documents, once the search index
    has let go of them. Raises SearchIndexDown, with nothing committed, when it does not."""
    others = await _names_of_others(session, refs)
    try:
        purged = await _clear_search_index(refs, others, must=True)
    except SearchIndexDown as refused:
        await session.rollback()
        await _say_what_is_half_deleted(refused.begun)
        raise
    await session.commit()
    if any(others):
        # That other document may have been deleted at the same moment, and have left what goes
        # by the name to this one. Only now can one of the two see that the other is gone.
        async with AsyncSessionLocal() as after:
            before, others = others, await _names_of_others(after, refs)
        if others != before:
            await _clear_search_index(refs, others, must=False)
    await _clean_up(refs, others)
    return purged


async def _say_what_is_half_deleted(document_ids: Collection[str]) -> None:
    """Else the list shows a finished source that no question finds. As a failed one it can be
    read again. An ingest that is running writes its passages, and its own status, at the end."""
    async with AsyncSessionLocal() as session:
        await session.execute(
            update(Document)
            .where(Document.id.in_([uuid.UUID(i) for i in document_ids]),
                   Document.graph_status.not_in(("pending", "parsing")))
            .values(graph_status="failed", graph_last_error=_HALF_DELETED)
        )
        await session.commit()


async def current_title(document_id: Any, otherwise: str) -> str:
    """For work that takes minutes: people rename a document right after uploading it."""
    async with AsyncSessionLocal() as session:
        title = await session.scalar(select(Document.title).where(Document.id == document_id))
    return title or otherwise


async def locked_version(session: AsyncSession, document_id: Any, content_hash: str | None) -> Document | None:
    """The document, for work that writes what it has made from this version of the file. None
    when it was deleted, or when a new version was saved. A delete and a new version wait until
    the session ends, and then remove what was written as well."""
    doc = await session.get(Document, document_id, with_for_update=STAYS)
    return doc if doc is not None and content_hash in (None, doc.content_hash) else None


async def purge_if_deleted(
    document_id: Any, title: str, source_id: str | None = None, *, pictures: bool = False,
) -> bool:
    """For the same kind of work, after it wrote to the search index: what is written
    after somebody deleted the document would stay there, and no delete could reach it.
    Returns whether the document is gone.

    `pictures` is for the ingest of the file, which took them out of it and holds its lock.
    To anybody else they may not belong any more: when the same file is ingested again, its
    pictures are there long before its new row."""
    async with AsyncSessionLocal() as session:
        # The lock waits for a delete that is under way: it has cleared the index already,
        # and the row is there until it commits.
        alive = select(Document.id).where(Document.id == document_id).with_for_update(**STAYS)
        if await session.scalar(alive):
            return False
    logger.info("document %s was deleted while it was being worked on; purged", document_id)
    await purge_document_artifacts([PurgeRef(str(document_id), title, source_id)], pictures=pictures)
    return True


async def rename_document(session: Any, doc: Document, title: str) -> None:
    """Rename in the search index and on the row; the caller commits.

    The index comes first and may raise. Searches match on its title, so a new
    name in Postgres only made the document impossible to find."""
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    titles = await known_titles(session, Document.id == doc.id)
    await ElasticsearchStore().rename_document(
        str(doc.id), titles - await titles_of_others(session, titles, doc.id), title
    )
    doc.title = title


async def delete_document(document_id: uuid.UUID) -> dict[str, Any] | None:
    """Delete one document everywhere. Returns None when it does not exist. Raises
    SearchIndexDown, and keeps it, when it would stay searchable."""
    async with deleting() as session:
        refs = await delete_documents_in_session(session, [document_id])
        if not refs:
            return None
        purged = await commit_delete(session, refs)
    return {"document_id": str(document_id), "title": refs[0].title, "purged": purged.get(str(document_id), {})}


async def delete_documents_in_session(session, document_ids: list[uuid.UUID]) -> list[PurgeRef]:
    """Delete Document rows (and their segments) inside a caller's transaction.

    Returns the refs for `commit_delete`, or, where the rows have to go whatever the
    search index says, for `purge_document_artifacts` after the caller's own commit.
    """
    # The rows first: an ingest that is saving passages for one of them comes before
    # this, so that they are deleted too, or after it, and finds no row any more.
    docs = list(await session.scalars(
        select(Document)
        .where(Document.id.in_(document_ids))
        .order_by(Document.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ))
    refs: list[PurgeRef] = []
    for doc in docs:
        folders = await session.scalars(
            select(_picture_folder_of_segment).where(Segment.document_id == doc.id).distinct()
        )
        refs.append(PurgeRef.of(doc, await known_titles(session, Document.id == doc.id), (f for f in folders if f)))
        await session.execute(delete(Segment).where(Segment.document_id == doc.id))
        await session.delete(doc)
    await session.flush()  # a row that cannot go says so before the search index is touched
    return refs
