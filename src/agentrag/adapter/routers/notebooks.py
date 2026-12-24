"""Notebook CRUD endpoints mapping to adapter_notebooks table."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from sqlalchemy import delete, func, select

from src.agentrag.adapter.db import AdapterNotebook, AdapterNote, adapter_notebook_sources
from src.agentrag.adapter.models import NotebookCreate, NotebookResponse, NotebookUpdate
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document
from src.agentrag.ingestion.upload_jobs import link_to_notebooks

router = APIRouter(prefix="/notebooks")


def _fmt(nb: AdapterNotebook, source_count: int = 0, note_count: int = 0) -> dict:
    return NotebookResponse(
        id=str(nb.id),
        name=nb.name,
        description=nb.description or "",
        archived=nb.archived or False,
        created=nb.created_at.isoformat() if nb.created_at else "",
        updated=nb.updated_at.isoformat() if nb.updated_at else "",
        source_count=source_count,
        note_count=note_count,
    ).model_dump()


@router.get("")
async def list_notebooks(archived: bool = False, order_by: str = "created"):
    async with AsyncSessionLocal() as session:
        q = select(AdapterNotebook).where(AdapterNotebook.archived == archived)
        rows = (await session.execute(q)).scalars().all()

        result = []
        for nb in rows:
            sc = (
                await session.execute(
                    select(func.count()).select_from(adapter_notebook_sources).where(
                        adapter_notebook_sources.c.notebook_id == nb.id
                    )
                )
            ).scalar() or 0
            nc = (
                await session.execute(
                    select(func.count()).where(AdapterNote.notebook_id == nb.id)
                )
            ).scalar() or 0
            result.append(_fmt(nb, sc, nc))
        return result


@router.post("")
async def create_notebook(body: NotebookCreate):
    async with AsyncSessionLocal() as session:
        nb = AdapterNotebook(name=body.name, description=body.description)
        session.add(nb)
        await session.commit()
        await session.refresh(nb)
        return _fmt(nb)


@router.get("/{notebook_id}")
async def get_notebook(notebook_id: str):
    async with AsyncSessionLocal() as session:
        nb = await session.get(AdapterNotebook, uuid.UUID(notebook_id))
        if not nb:
            raise HTTPException(404, "Notebook not found")
        sc = (
            await session.execute(
                select(func.count()).select_from(adapter_notebook_sources).where(
                    adapter_notebook_sources.c.notebook_id == nb.id
                )
            )
        ).scalar() or 0
        nc = (
            await session.execute(
                select(func.count()).where(AdapterNote.notebook_id == nb.id)
            )
        ).scalar() or 0
        return _fmt(nb, sc, nc)


@router.put("/{notebook_id}")
async def update_notebook(notebook_id: str, body: NotebookUpdate):
    async with AsyncSessionLocal() as session:
        nb = await session.get(AdapterNotebook, uuid.UUID(notebook_id))
        if not nb:
            raise HTTPException(404, "Notebook not found")
        if body.name is not None:
            nb.name = body.name
        if body.description is not None:
            nb.description = body.description
        if body.archived is not None:
            nb.archived = body.archived
        await session.commit()
        await session.refresh(nb)
        return _fmt(nb)


#: How to read a row that something new will point at. While a delete is under way the row
#: is still there: this waits for its end, and a later delete waits for the caller's commit.
STAYS = {"read": True, "key_share": True}


async def notebook_stays(session, notebook_id: uuid.UUID) -> None:
    """404 when it is gone, for example deleted in another tab."""
    if not await session.get(AdapterNotebook, notebook_id, with_for_update=STAYS):
        raise HTTPException(404, "Notebook not found")


async def _linked_documents(session, notebook_id: uuid.UUID) -> tuple[list[uuid.UUID], list[uuid.UUID]]:
    """Document ids linked to the notebook: (only here, also in another one)."""
    links = adapter_notebook_sources
    other = links.alias()
    shared = (
        select(other.c.document_id)
        .where(other.c.document_id == links.c.document_id, other.c.notebook_id != notebook_id)
        .exists()
    )
    rows = (
        await session.execute(
            select(links.c.document_id, shared).where(links.c.notebook_id == notebook_id)
        )
    ).all()
    return [d for d, s in rows if not s], [d for d, s in rows if s]


@router.get("/{notebook_id}/delete-preview")
async def delete_preview(notebook_id: str):
    nb_uuid = uuid.UUID(notebook_id)
    async with AsyncSessionLocal() as session:
        exclusive, shared = await _linked_documents(session, nb_uuid)
        notes = await session.scalar(select(func.count()).where(AdapterNote.notebook_id == nb_uuid))
        return {
            "source_count": len(exclusive) + len(shared),
            "exclusive_source_count": len(exclusive),
            "shared_source_count": len(shared),
            "note_count": notes,
        }


@router.delete("/{notebook_id}")
async def delete_notebook(notebook_id: str, delete_exclusive_sources: bool = False):
    from src.agentrag.services import document_service

    refs: list = []
    async with AsyncSessionLocal() as session:
        nb_uuid = uuid.UUID(notebook_id)
        if delete_exclusive_sources:
            # Locked first, as for an upload into it: no document is linked from here on.
            await session.get(AdapterNotebook, nb_uuid, with_for_update=True)
            # Shared documents are only unlinked (the link rows cascade).
            doc_ids, _shared = await _linked_documents(session, nb_uuid)
            docs = [d for d in [await session.get(Document, i) for i in doc_ids] if d]
            refs = await document_service.delete_documents_in_session(session, docs)
        await session.execute(
            delete(AdapterNotebook).where(AdapterNotebook.id == nb_uuid)
        )
        try:
            await document_service.commit_delete(session, refs)
        except document_service.SearchIndexDown:
            raise HTTPException(503, document_service.SEARCH_INDEX_DOWN) from None
    return {"message": "Notebook deleted"}


@router.post("/{notebook_id}/sources/{source_id}")
async def add_source_to_notebook(notebook_id: str, source_id: str):
    async with AsyncSessionLocal() as session:
        await notebook_stays(session, uuid.UUID(notebook_id))
        doc = await session.get(Document, uuid.UUID(source_id.removeprefix("source:")), with_for_update=STAYS)
        if not doc:
            raise HTTPException(404, "Source not found")
        await link_to_notebooks(session, doc.id, [notebook_id])
        await session.commit()
        return {"message": "Source added to notebook"}


@router.delete("/{notebook_id}/sources/{source_id}")
async def remove_source_from_notebook(notebook_id: str, source_id: str):
    async with AsyncSessionLocal() as session:
        await session.execute(
            delete(adapter_notebook_sources).where(
                adapter_notebook_sources.c.notebook_id == uuid.UUID(notebook_id),
                adapter_notebook_sources.c.document_id == uuid.UUID(source_id.removeprefix("source:")),
            )
        )
        await session.commit()
        return {"message": "Source removed from notebook"}

