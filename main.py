# main.py
import asyncio
import os
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from openai import RateLimitError
from pydantic import BaseModel, Field
from sqlalchemy import select

from src.agentrag.chat.history import ConversationStore
from src.agentrag.chat.turns import load_history, record_turn_memory, save_question, save_streamed_turn
from src.agentrag.services import document_service
from src.agentrag.common.langfuse_client import init_langfuse, langfuse_flush
from src.agentrag.common.phoenix_client import init_phoenix
from src.agentrag.common.streaming import stream_response
from src.agentrag.config import settings
from src.agentrag.mcp.app import mcp
from src.agentrag.config_validation import validate_settings
from src.agentrag.health.embedding_dims import check_embedding_dims_at_startup
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document
from src.agentrag.health.providers import collect_provider_health
from src.agentrag.ingestion.pipeline import ingest_folder
from src.agentrag.ingestion.upload_jobs import watch_uploads
from src.agentrag.worker.pool import init_pool, close_pool, get_pool
from src.agentrag.retrieval.elasticsearch_retriever import ElasticsearchRetriever
from src.agentrag.retrieval.reranker import load_in_background
from src.agentrag.agent.factory import get_agent_service
from src.agentrag.services.llm_gateway import LLMGateway
from src.agentrag.adapter.db import create_adapter_tables
from src.agentrag.adapter.app import adapter
from src.agentrag.adapter import admin as adapter_admin
from src.agentrag.adapter.auth import RootAuthMiddleware
from src.agentrag.adapter.auth_service import jwt_secret
from src.agentrag.adapter.models import Limit, OptionalId, OptionalTitle, PassageLimit, Question
from src.agentrag.common.build_info import log_build_banner


@asynccontextmanager
async def lifespan(app: FastAPI):
    # First line in the log: which code is actually running. A stale image on a
    # `-f` compose path (deploy, fullstack) produces plausible results with no
    # error, so provenance has to be visible without anyone opening a doc.
    log_build_banner("api")
    validate_settings(settings)
    if settings.AUTH_ENABLED:
        jwt_secret()  # refuse to start without a usable signing secret
    await check_embedding_dims_at_startup(settings)
    init_langfuse()
    init_phoenix()
    await init_pool(settings.REDIS_URL or "redis://127.0.0.1:6379/0")
    await create_adapter_tables()
    load_in_background()
    watching = asyncio.create_task(watch_uploads())
    # A mounted app's lifespan never runs, so FastMCP's session manager has to be
    # started here — without it every /mcp/mcp call failed with
    # "Task group is not initialized".
    async with mcp.session_manager.run():
        yield
    watching.cancel()
    langfuse_flush()
    await close_pool()
    # Close shared aiohttp-backed clients to silence "Unclosed connector".
    try:
        from src.agentrag.ingestion.stores.elasticsearch_store import close_shared_es_client
        await close_shared_es_client()
    except Exception:
        pass


def _require_uuid(value: str, what: str) -> None:
    """Ids are UUID columns: a malformed one is "not found", not a Postgres 500."""
    try:
        uuid.UUID(value)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"{what} not found") from None


app = FastAPI(lifespan=lifespan)
# Root routes (/chat, /ingest/*, /documents, /search, /mcp, ...) need the same
# bearer auth as the adapter; nginx proxies them publicly.
app.add_middleware(RootAuthMiddleware)
app.include_router(adapter_admin.router)
app.mount("/mcp", mcp.streamable_http_app())

# Open-notebook compatible adapter (Next.js UI points NEXT_PUBLIC_API_URL here)
app.mount("/on", adapter)

# Serve stored images (extracted from PDFs + standalone uploads) at /images/...
os.makedirs(settings.IMAGE_STORAGE_DIR, exist_ok=True)
app.mount("/images", StaticFiles(directory=settings.IMAGE_STORAGE_DIR), name="images")


@app.get("/config/validate")
async def config_validate():
    try:
        validate_settings(settings)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "providers": {
            "embedding": settings.EMBEDDING_PROVIDER,
            "extraction": settings.EXTRACTION_PROVIDER,
            "agent": settings.AGENT_PROVIDER or settings.EXTRACTION_PROVIDER,
        },
    }


@app.get("/health/providers")
async def provider_health():
    report = await asyncio.to_thread(collect_provider_health, settings)
    if not report["ok"]:
        raise HTTPException(status_code=400, detail=report)
    return report


class FolderToIngest(BaseModel):
    folder_path: str = Field(min_length=1)
    graph_ingest_mode: Literal["sync", "async"] | None = None


@app.post("/ingest/folder")
async def ingest(body: FolderToIngest):
    return await ingest_folder(body.folder_path, graph_ingest_mode=body.graph_ingest_mode)


@app.post("/ingest/upload")
async def ingest_upload(file: UploadFile = File(...)):
    """Upload a single file (PDF, DOCX, PPTX, HTML, MD, XLSX, CSV, TXT) and ingest it."""
    tmp_dir = tempfile.mkdtemp(prefix="agentrag_upload_")
    try:
        # basename: a client-supplied "../../x" must not write outside tmp_dir.
        dest = os.path.join(tmp_dir, os.path.basename(file.filename or "") or "upload")
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        result = await ingest_folder(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    # A folder reports each file. For a single one, 200 would say that it was ingested.
    if not result["documents"]:
        raise HTTPException(415, f"Files of this type cannot be ingested: {os.path.basename(dest)}")
    if result["documents"][0]["status"] == "failed":
        raise HTTPException(503 if result["stopped_by"] else 422, result["documents"][0]["skip_reason"])
    return result


@app.get("/ingest/queue")
async def ingest_queue_status():
    """Trạng thái hàng đợi ingest: pending ARQ jobs + thống kê theo graph_status."""
    from sqlalchemy import func
    async with AsyncSessionLocal() as session:
        rows = await session.execute(
            select(Document.graph_status, func.count(Document.id))
            .group_by(Document.graph_status)
        )
        counts = {status or "unknown": cnt for status, cnt in rows.all()}

    try:
        queued_jobs = await get_pool().queued_jobs()
        pending = len(queued_jobs)
    except Exception:
        pending = -1

    return {
        "queue": {
            "pending_jobs": pending,
        },
        "documents": {
            "pending":    counts.get("pending", 0),
            "queued":     counts.get("queued", 0),
            "processing": counts.get("processing", 0),
            "done":       counts.get("done", 0),
            "failed":     counts.get("failed", 0),
            "total":      sum(counts.values()),
        },
    }


_STATUS_ORDER = {"processing": 0, "queued": 1, "pending": 2, "failed": 3, "done": 4}


@app.get("/documents")
async def list_documents(limit: Limit = 50):
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Document).limit(limit)
        )
        docs = result.scalars().all()

    def _doc_row(d: Document) -> dict:
        total = d.graph_total_chunks or 0
        processed = d.graph_processed_chunks or 0
        failed_chunks = d.graph_failed_chunks or 0
        pct = round(processed / total * 100, 1) if total else (100.0 if d.graph_status == "done" else 0.0)
        return {
            "document_id": str(d.id),
            "title": d.title,
            "source_type": d.source_type,
            "graph_status": d.graph_status,
            "graph_synced": d.graph_synced,
            "progress_pct": pct,
            "chunks_total": total,
            "chunks_done": processed,
            "chunks_failed": failed_chunks,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }

    rows = sorted(
        [_doc_row(d) for d in docs],
        key=lambda r: (_STATUS_ORDER.get(r["graph_status"] or "", 5), -(r["progress_pct"] or 0)),
    )
    return {"documents": rows}


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    _require_uuid(document_id, "document")
    try:
        result = await document_service.delete_document(uuid.UUID(document_id))
    except document_service.SearchIndexDown:
        raise HTTPException(status_code=503, detail=document_service.SEARCH_INDEX_DOWN) from None
    if result is None:
        raise HTTPException(status_code=404, detail="document not found")
    return {"ok": True, **result}


class SearchQuery(BaseModel):
    query: Question
    mode: str = "hybrid_kg"
    top_k: PassageLimit | None = None
    document_title: OptionalTitle = None
    rerank: bool | None = None


@app.post("/search")
async def search(body: SearchQuery):
    try:
        result = await ElasticsearchRetriever().search(**body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@app.get("/documents/{document_id}/graph-status")
async def graph_status(document_id: str):
    _require_uuid(document_id, "document")
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        document = result.scalar_one_or_none()

    if document is None:
        raise HTTPException(status_code=404, detail="document not found")

    total = document.graph_total_chunks or 0
    processed = document.graph_processed_chunks or 0
    failed = document.graph_failed_chunks or 0
    progress = (processed / total) if total else 0.0

    return {
        "document_id": str(document.id),
        "title": document.title,
        "graph_status": document.graph_status,
        "graph_synced": document.graph_synced,
        "graph_total_chunks": total,
        "graph_processed_chunks": processed,
        "graph_failed_chunks": failed,
        "graph_progress": progress,
        "graph_last_error": document.graph_last_error,
    }


class ChatQuestion(BaseModel):
    question: Question
    document_title: OptionalTitle = None
    conversation_id: OptionalId = None  # none, or an unknown one: a new conversation
    conversation_title: str | None = None


async def _conversation_of(store: ConversationStore, body: ChatQuestion) -> dict[str, Any]:
    return await store.get_or_create_conversation(
        conversation_id=str(body.conversation_id) if body.conversation_id else None,
        title=body.conversation_title,
    )


@app.post("/chat")
async def chat(body: ChatQuestion):
    question, document_title = body.question, body.document_title
    store = ConversationStore()
    conversation = await _conversation_of(store, body)
    history = await load_history(store, conversation["conversation_id"])
    agent = get_agent_service()
    try:
        cid = conversation["conversation_id"]
        await save_question(store, cid, question, history, {"document_title": document_title})
        result = await agent.chat(
            question=question,
            document_title=document_title,
            chat_history=history,
            conversation_id=cid,
        )
        if result.get("reasoning_path") == "timeout":
            raise RuntimeError(result["answer"])
        assistant_content = result.get("answer", "")
        stored = await store.append_message(
            conversation_id=cid,
            role="assistant",
            content=assistant_content,
            citations=result.get("citations", []),
            tool_trace=result.get("tool_trace", []),
            timings_ms=result.get("timings_ms", {}),
            extra_metadata={"document_title": document_title},
        )
        await record_turn_memory(cid, question, assistant_content, stored)
        result["conversation_id"] = cid
        return result
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except RuntimeError as exc:  # no answer from the model, or not in time
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class MindmapRequest(BaseModel):
    document_title: str = Field(min_length=1)
    focus_topic: str | None = None
    max_depth: int = 3


@app.post("/generate/mindmap")
async def generate_mindmap(body: MindmapRequest):
    """Generate a Mermaid mindmap for a document."""
    from src.agentrag.generation.mindmap_service import MindmapService
    return await MindmapService().generate(**body.model_dump())


class SummaryRequest(BaseModel):
    document_title: str = Field(min_length=1)
    style: Literal["study_note", "clinical", "quick_review"] = "study_note"


@app.post("/generate/summary")
async def generate_summary(body: SummaryRequest):
    """Generate a structured medical summary for a document."""
    from src.agentrag.generation.summary_service import SummaryService
    return await SummaryService().generate(**body.model_dump())


@app.get("/metrics")
async def metrics():
    """LLM cost + token usage summary (chỉ có data khi LLM_COST_TRACKING_ENABLED=true)."""
    gateway = LLMGateway()
    return gateway.cost_summary()


class NewConversation(BaseModel):
    title: str | None = None
    metadata: dict[str, Any] | None = None


@app.post("/conversations")
async def create_conversation(body: NewConversation = NewConversation()):
    return await ConversationStore().create_conversation(title=body.title, extra_metadata=body.metadata)


@app.get("/conversations")
async def list_conversations(limit: Limit = 20):
    store = ConversationStore()
    return {"conversations": await store.list_conversations(limit=limit)}


@app.get("/conversations/{conversation_id}/messages")
async def list_conversation_messages(conversation_id: str, limit: Limit = 20):
    _require_uuid(conversation_id, "conversation")
    store = ConversationStore()
    conversation = await store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    messages = await store.list_messages(conversation_id=conversation_id, limit=limit)
    return {
        "conversation_id": conversation_id,
        "messages": messages,
    }


@app.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    _require_uuid(conversation_id, "conversation")
    store = ConversationStore()
    deleted = await store.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="conversation not found")
    return {"ok": True, "conversation_id": conversation_id}


@app.post("/chat/stream")
async def chat_stream(body: ChatQuestion):
    """SSE streaming chat. Returns Server-Sent Events with event types: status, token, done, error."""
    question, document_title = body.question, body.document_title
    store = ConversationStore()
    conversation = await _conversation_of(store, body)
    history = await load_history(store, conversation["conversation_id"])
    stream_cid = conversation["conversation_id"]
    await save_question(store, stream_cid, question, history, {"document_title": document_title})

    agent = get_agent_service()
    frames = agent.chat_stream(
        question=question,
        document_title=document_title,
        chat_history=history,
        conversation_id=stream_cid,
    )

    return stream_response(
        save_streamed_turn(
            frames, store, stream_cid, question, metadata={"document_title": document_title}
        ),
        headers={"X-Conversation-Id": stream_cid},
    )
