from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete
from sqlalchemy.exc import IntegrityError
from src.agentrag.adapter.db import adapter_notebook_sources
from src.agentrag.database.models import Document, Segment, Project
from typing import Awaitable, Callable, List, Dict
import uuid

class PostgresStore:
    @staticmethod
    async def _has_segments(session: AsyncSession, document_id) -> bool:
        """A skeleton has none yet; a run that was cut off after its save has some."""
        found = await session.execute(
            select(Segment.id).where(Segment.document_id == document_id).limit(1)
        )
        return found.scalar_one_or_none() is not None

    async def _finished_empty(self, session: AsyncSession, doc) -> bool:
        """A scan whose pictures nobody could describe: "done", and nothing in it can be found.
        Before that ("searchable", "enriching") the job for the pictures is still to come."""
        return doc.graph_status in ("done", "done_partial") and not await self._has_segments(session, doc.id)

    @staticmethod
    def _prefer_shared(docs: List) -> List:
        """Of the rows with one source_id: those without an owner, if there are any.

        Uploads used to be stored under the bare file name too, so a user's document can
        have the source_id of a file in the folder. It is not the document of that file."""
        return [d for d in docs if getattr(d, "user_id", None) is None] or docs

    @staticmethod
    async def _repopulate(session: AsyncSession, doc, doc_data: Dict, chunks: List[Dict]) -> None:
        """Give an existing row this version's content. The row keeps its id, so
        its owner, notebook links, insights, chats and stored citations stay."""
        await session.execute(delete(Segment).where(Segment.document_id == doc.id))
        doc.source_type = doc_data.get("source_type") or doc.source_type
        doc.content_hash = doc_data["content_hash"]
        doc.source_bytes_sha = doc_data.get("source_bytes_sha") or getattr(doc, "source_bytes_sha", None)
        doc.graph_status = "pending"
        doc.graph_synced = False
        doc.graph_last_error = None
        doc.graph_failed_chunks = 0
        await session.flush()
        for chunk in chunks:
            session.add(Segment(
                document_id=doc.id,
                content=chunk["content"],
                content_hash=chunk["content_hash"],
                segment_type=chunk["segment_type"],
                section_path=chunk["section_path"],
                position=chunk["position"],
                extra_metadata=chunk["metadata"],
                version=1,
            ))

    async def unchanged_document(
        self, session: AsyncSession, doc_data: Dict,
        pictures_waiting: Callable[[uuid.UUID, str], Awaitable[bool]],
        document_id: uuid.UUID | None = None,
    ) -> uuid.UUID | None:
        """The document this file is already stored as, when saving it would answer
        "skipped". Asked before the file is parsed, contextualized and embedded.

        `pictures_waiting(document id, content hash)`: will its pictures still be described?
        A scan without text is "done" long before. `document_id`: as in `save_document_and_segments`."""
        which = Document.id == document_id if document_id else Document.source_id == doc_data["source_id"]
        docs = self._prefer_shared((await session.execute(
            select(Document).where(which).order_by(Document.created_at, Document.id)
        )).scalars().all())
        if any(d.graph_status in ("pending", "parsing") for d in docs):
            return None  # an upload, or a run that was cut off: save_document_and_segments decides
        same = next((d for d in docs if d.content_hash == doc_data["content_hash"]), None)
        if same is None or same.graph_status == "failed":
            return None
        if await self._finished_empty(session, same) and not await pictures_waiting(same.id, same.content_hash):
            return None
        return same.id

    async def save_document_and_segments(
        self,
        session: AsyncSession,
        doc_data: Dict,
        chunks: List[Dict],
        project_id: uuid.UUID = None,
        merged_ids: List[str] | None = None,
        document_id: uuid.UUID | None = None,
    ):
        """Save one parsed file. Returns (document id, "ingested" | "replaced" | "skipped" | "deleted").

        `merged_ids`, when given, receives the ids of duplicate rows folded into
        the returned document: the caller must purge their Elasticsearch docs.

        `document_id` is the row that an upload created for this file. Only that row
        is filled. "deleted": it is gone, and nothing was stored."""
        try:
            # Tìm hoặc tạo Project nếu cần (tạm dùng project mặc định hoặc tạo mới)
            if project_id is None:
                # Tạo project default nếu chưa có (cho MVP)
                project = Project(name="Default Project", description="Auto created")
                session.add(project)
                await session.flush()
                project_id = project.id

            from src.agentrag.ingestion.upload_jobs import lock_notebooks, move_document_links

            if document_id is None:
                # The links of copies are moved below: their notebooks before the documents.
                await lock_notebooks(session, select(adapter_notebook_sources.c.notebook_id).join(
                    Document, Document.id == adapter_notebook_sources.c.document_id
                ).where(Document.source_id == doc_data["source_id"]))

            # 1. Tìm tất cả documents có cùng source_id
            # Locked: a delete, or the picture job of the old version, comes before this
            # save or after it, not in between.
            stmt = select(Document).with_for_update().execution_options(populate_existing=True)
            if document_id is None:
                stmt = stmt.where(Document.source_id == doc_data["source_id"]).order_by(
                    Document.created_at, Document.id)
            else:
                stmt = stmt.where(Document.id == document_id)
            result = await session.execute(stmt)
            # Dùng .all() thay vì .scalar_one_or_none()
            existing_docs = self._prefer_shared(result.scalars().all())
            if document_id is not None and not existing_docs:
                await session.rollback()
                return document_id, "deleted"
            # In-flight rows first: a matching "done" row must not short-circuit
            # to "skipped" while an upload skeleton under this source_id waits.
            existing_docs = sorted(
                existing_docs,
                key=lambda d: getattr(d, "graph_status", None) not in ("pending", "parsing"),
            )

            if existing_docs:
                # 2. Kiểm tra xem có bản ghi nào trùng khớp content_hash không
                for doc in existing_docs:
                    # A pending/parsing row with no segments under this
                    # source_id is the upload skeleton: populate it whatever
                    # its hash says. Its hash is computed in the api process;
                    # if the api's parse settings differ from the worker's, a
                    # mismatch used to delete the skeleton and mint a new id
                    # (dropping its user_id). A row WITH segments is a run that
                    # was cut off: unchanged behaviour (hash decides).
                    if doc.content_hash == doc_data["content_hash"] or (
                        doc.graph_status in ("pending", "parsing")
                        and not await self._has_segments(session, doc.id)
                    ):
                        # Skeleton (pre-created via /sources upload) → populate it
                        # instead of creating a new doc. "parsing" = a skeleton the
                        # pipeline reports progress on (pipeline._mark_ingest_progress).
                        # Only one ingest per file runs at a time (ingest_lock), so
                        # a row that already HAS segments is a run cut off after
                        # this save (ARQ timeout) — repopulate it too. It used
                        # to answer "skipped": no ES index, no failure recorded, the
                        # row stuck in pending/parsing for good.
                        is_skeleton = doc.graph_status in ("pending", "parsing")
                        if doc.graph_status == "failed" or is_skeleton or await self._finished_empty(session, doc):
                            # Reset + (re)populate. Clears stale segments first.
                            await self._repopulate(session, doc, doc_data, chunks)
                            await session.commit()
                            return doc.id, "ingested"
                        # Hash same, extraction already done or in-progress — skip
                        return doc.id, "skipped"
                
                # 3. The file (or a parse setting) changed: update the row in
                # place. Deleting it and creating a new one dropped its owner,
                # notebook links and insights, and left the old version's
                # segments in Elasticsearch under an id nobody could delete.
                keep = existing_docs[0]
                other_file = keep.source_bytes_sha != doc_data.get("source_bytes_sha")
                owner = getattr(keep, "user_id", None)
                for extra in existing_docs[1:]:
                    # Legacy uploads used the bare filename as source_id, so
                    # another user's document can match: leave it alone.
                    if getattr(extra, "user_id", None) != owner:
                        continue
                    await move_document_links(session, extra.id, keep.id)
                    await session.execute(
                        delete(Segment).where(Segment.document_id == extra.id)
                    )
                    await session.delete(extra)
                    if merged_ids is not None:
                        merged_ids.append(str(extra.id))
                await self._repopulate(session, keep, doc_data, chunks)
                await session.commit()
                return keep.id, "replaced" if other_file else "ingested"
            # Tạo Document mới
            doc = Document(
                project_id=project_id,
                source_type=doc_data["source_type"],
                source_id=doc_data["source_id"],
                title=doc_data["title"],
                content_hash=doc_data["content_hash"],
                source_bytes_sha=doc_data.get("source_bytes_sha"),
                graph_synced=False,
                graph_status="pending",
                graph_last_error=None,
            )
            session.add(doc)
            await session.flush()  # lấy doc.id

            # Tạo Segments
            for chunk in chunks:
                segment = Segment(
                    document_id=doc.id,
                    content=chunk["content"],
                    content_hash=chunk["content_hash"],
                    segment_type=chunk["segment_type"],
                    section_path=chunk["section_path"],
                    position=chunk["position"],
                    extra_metadata=chunk["metadata"],
                    version=1,
                )
                session.add(segment)

            await session.commit()
            return doc.id, "ingested"

        except IntegrityError as e:
            await session.rollback()
            raise ValueError(f"Database integrity error: {str(e)}")
        except Exception as e:
            await session.rollback()
            raise RuntimeError(f"Error saving to Postgres: {str(e)}")
