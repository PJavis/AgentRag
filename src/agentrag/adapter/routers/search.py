"""The Ask and Search page. Reads every document, like the Sources page."""
from __future__ import annotations

import json
import time
import uuid
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, Request
from sqlalchemy import or_, select

from src.agentrag.adapter.auth import get_identity
from src.agentrag.adapter.db import AdapterNote
from src.agentrag.adapter.models import AskRequest, SearchRequest, SearchResponse, SearchResult
from src.agentrag.adapter.routers.chat import agent_answer
from src.agentrag.agent.factory import get_agent_service
from src.agentrag.chat.turns import read_frame
from src.agentrag.common.streaming import stream_response
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document
from src.agentrag.observability.activity import record_event
from src.agentrag.retrieval.elasticsearch_retriever import ElasticsearchRetriever

router = APIRouter(prefix="/search")

_MATCHES_SHOWN = 5
_MATCH_CHARS = 300


def _row(kind: str, item: Document | AdapterNote, matches: list[str], score: float | None = None) -> SearchResult:
    created = item.created_at.isoformat() if item.created_at else ""
    return SearchResult(
        id=str(item.id),
        title=item.title,
        parent_id=f"{kind}:{item.id}",
        final_score=score,
        matches=matches,
        type=kind,
        created=created,
        updated=item.updated_at.isoformat() if item.updated_at else created,
    )


async def _documents_of(hits: list[dict[str, Any]]) -> list[SearchResult]:
    """One row per document, in the order of its best passage. Passages of a
    document that no longer exists are left out: there is nothing to open."""
    ids = [uuid.UUID(str(h["document_id"])) for h in hits if h.get("document_id")]
    # Segments indexed before they carried a document id.
    titles = [h["document_title"] for h in hits if not h.get("document_id") and h.get("document_title")]
    async with AsyncSessionLocal() as session:
        documents = (
            await session.execute(select(Document).where(or_(Document.id.in_(ids), Document.title.in_(titles))))
        ).scalars().all()
    by_id = {str(d.id): d for d in documents}
    by_title = {d.title: d for d in documents}
    rows: dict[uuid.UUID, SearchResult] = {}
    for hit in hits:
        document = by_id.get(str(hit["document_id"])) if hit.get("document_id") else by_title.get(hit.get("document_title"))
        if document is None:
            continue
        # The score of the search itself has no fixed scale; the reranker's is a probability.
        row = rows.setdefault(document.id, _row("source", document, [], hit.get("rerank_score")))
        if len(row.matches) < _MATCHES_SHOWN and hit.get("content"):
            row.matches.append(hit["content"][:_MATCH_CHARS])
    return list(rows.values())


async def _notes_with(query: str, limit: int) -> list[SearchResult]:
    """Notes that contain every word of the query. Notes are not in the search index."""
    words = query.split()
    if not words:
        return []
    has_all_words = [
        or_(AdapterNote.title.icontains(w, autoescape=True), AdapterNote.content.icontains(w, autoescape=True))
        for w in words
    ]
    async with AsyncSessionLocal() as session:
        notes = (
            await session.execute(
                select(AdapterNote).where(*has_all_words).order_by(AdapterNote.created_at.desc()).limit(limit)
            )
        ).scalars().all()
    return [_row("note", n, [n.content[:_MATCH_CHARS]] if n.content else []) for n in notes]


@router.post("")
async def search(body: SearchRequest, request: Request):
    """`limit` counts passages, so there can be fewer documents."""
    mode = "hybrid" if body.type == "vector" else "sparse"
    started = time.perf_counter()
    hits: list[dict[str, Any]] = []
    if body.search_sources:
        found = await ElasticsearchRetriever().search(query=body.query, mode=mode, top_k=body.limit)
        hits = [h for h in found.get("results", []) if float(h.get("score") or 0.0) >= body.minimum_score]
    results = await _documents_of(hits)
    if body.search_notes:
        results += await _notes_with(body.query, body.limit)

    identity = get_identity(request)
    await record_event(
        user_id=identity.user_id if identity else None,
        event_type="search",
        payload={
            "query": (body.query or "")[:200],
            "mode": mode,
            "top_k": body.limit,
            "hit_count": len(results),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
        },
    )
    return SearchResponse(results=results, total_count=len(results), search_type=body.type).model_dump()


@router.post("/ask")
async def ask_sse(body: AskRequest):
    """The answer as server-sent events: `answer` pieces while it is written, then
    `final_answer` with its citations, or `error`."""
    frames = get_agent_service().chat_stream(
        question=body.question, document_title=None, chat_history=[], conversation_id=None
    )

    def event(kind: str, **data: Any) -> str:
        return f"data: {json.dumps({'type': kind, **data}, ensure_ascii=False)}\n\n"

    async def event_stream():
        async with aclosing(frames):
            async for frame in frames:
                name, data = read_frame(frame)
                if name == "token":
                    yield event("answer", content=data.get("text") or "")
                elif name == "done":
                    yield event(
                        "final_answer", content=data.get("answer") or "", citations=data.get("citations") or []
                    )
                elif name == "error":
                    yield event("error", message=data.get("message") or "")
                    return
        yield event("complete")

    return stream_response(event_stream(), media_type="text/event-stream")


@router.post("/ask/simple")
async def ask_simple(body: AskRequest):
    result = await agent_answer(
        question=body.question, document_title=None, chat_history=[], conversation_id=None
    )
    return {"answer": result.get("answer", ""), "citations": result.get("citations", [])}
