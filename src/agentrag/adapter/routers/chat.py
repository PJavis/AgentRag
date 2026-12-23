"""Chat endpoints: map open-notebook chat sessions to AgentRag conversations."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid

from cachetools import TTLCache
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from src.agentrag.adapter.auth import get_identity, is_admin
from src.agentrag.observability.activity import record_event
from src.agentrag.adapter.db import AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.adapter.models import (
    ChatMessage,
    ChatSessionResponse,
    ChatSessionWithMessagesResponse,
    ChatStartersResponse,
    CreateSessionRequest,
    CreateSourceChatSessionRequest,
    ExecuteChatRequest,
    ExecuteChatResponse,
    RegenerateChatRequest,
    SendMessageRequest,
    UpdateSessionRequest,
)
from src.agentrag.agent.factory import get_agent_service
from src.agentrag.chat.history import ConversationStore, chat_upload_dir
from src.agentrag.chat.turns import attach_follow_ups, load_history, record_turn_memory
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Conversation, Document, Segment

router = APIRouter()

# ── Helpers ───────────────────────────────────────────────────────────────────

_SESSION_META_KEY = "open_notebook_session"


def _conv_to_session(conv: dict, message_count: int = 0) -> dict:
    meta = conv.get("extra_metadata") or {}
    return ChatSessionResponse(
        id=conv["conversation_id"],
        notebook_id=meta.get("notebook_id", ""),
        title=conv.get("title"),
        model_override=meta.get("model_override"),
        message_count=message_count,
        created=conv.get("created_at", ""),
        updated=conv.get("updated_at", ""),
    ).model_dump()


def _picked_model(model_id: str | None) -> str | None:
    """The picker sends `prefix::provider::model`. Keep the bare model name
    (e.g. deepseek-v4-pro) so AgentLLM's prefix routing applies."""
    return model_id.split("::")[-1] if model_id else None


async def _save_session_changes(store: ConversationStore, session_id: str, body: UpdateSessionRequest) -> dict:
    """Persist a rename or a model pick. An explicit null resets the model."""
    picked = {"model_override": body.model_override} if "model_override" in body.model_fields_set else None
    conv = await store.update_conversation(session_id, title=body.title, metadata=picked)
    if not conv:
        raise HTTPException(404, "Session not found")
    return conv


_ROLE_TO_TYPE = {"user": "human", "assistant": "ai", "human": "human", "ai": "ai"}


def _msg_to_chat(msg: dict) -> dict:
    # ID có thể từ store (message_id / id) hoặc fallback hash content+role+ts
    mid = msg.get("message_id") or msg.get("id")
    if not mid:
        import hashlib
        seed = f"{msg.get('role','')}|{msg.get('content','')[:120]}|{msg.get('created_at','')}"
        mid = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
    role = msg["role"]
    extra = msg.get("extra_metadata") or {}
    return ChatMessage(
        id=mid,
        type=_ROLE_TO_TYPE.get(role, "ai"),
        role=role,
        content=msg["content"],
        citations=msg.get("citations"),
        tool_trace=msg.get("tool_trace"),
        timings_ms=msg.get("timings_ms"),
        reasoning_path=extra.get("reasoning_path"),
        plan_subqueries=extra.get("plan_subqueries"),
        sql_query=extra.get("sql_query"),
        follow_ups=extra.get("follow_ups"),
        timestamp=msg.get("created_at"),
    ).model_dump()


async def _get_document_title(source_id: str) -> str | None:
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, uuid.UUID(source_id))
        return doc.title if doc else None


# Patterns the user might type to refer to a document by short name:
#   "lec10", "Lec 10", "LEC 10", "lec.10"
#   "bài 12", "Bài12"
#   "chương 3", "chuong 3", "Chuong3"
#   "file <foo>"
_FILENAME_HINT_RE = re.compile(
    # No trailing `\b` so 'Lec10' is captured as ('lec', '10').
    # Word-style kinds (chương/bài/file) still get the leading boundary.
    r"\b(?P<kind>chương|chuong|chapter|bài|bai|file|lec)\.?\s*(?P<num>\d{1,3})?",
    re.IGNORECASE | re.UNICODE,
)


async def _list_notebook_documents(notebook_id: str | None) -> list[tuple[str, str]]:
    """(document id, title) for every source linked to the notebook, oldest
    first. This is the notebook's retrieval scope, so it is the WHOLE
    notebook: an old cap of 50 with no ORDER BY silently dropped documents."""
    if not notebook_id:
        return []
    try:
        nb_uuid = uuid.UUID(notebook_id)
    except (TypeError, ValueError):
        return []
    async with AsyncSessionLocal() as session:
        q = (
            select(Document.id, Document.title)
            .join(
                adapter_notebook_sources,
                adapter_notebook_sources.c.document_id == Document.id,
            )
            .where(adapter_notebook_sources.c.notebook_id == nb_uuid)
            .order_by(Document.created_at, Document.id)
        )
        rows = (await session.execute(q)).all()
    return [(str(r[0]), r[1]) for r in rows if r and r[0]]


async def _document_ids_titled(title: str) -> list[str]:
    async with AsyncSessionLocal() as session:
        rows = await session.execute(select(Document.id).where(Document.title == title))
        return [str(r[0]) for r in rows.all()]


async def _resolve_turn_scope(
    notebook_id: str | None,
    document_title: str | None,
    source_ids: list[str] | None = None,
) -> list[str] | None:
    """The document ids one chat turn may retrieve from. Fails CLOSED.

    - ticked sources → exactly those that still exist (none → [], never "all");
    - a resolved filename hint → the notebook's documents with that title;
    - otherwise the whole notebook ([] for an empty notebook);
    - a lookup error → [] (search nothing) rather than None (search everything).
    Outside a notebook: a document_title → the documents carrying it (admin
    routes), else None (unscoped).

    Ids, not titles: titles are client filenames, so two users' "report.pdf"
    share one, and a title scope let each notebook read the other's chunks.
    """
    import logging

    log = logging.getLogger(__name__)
    if not notebook_id:
        if not document_title:
            return None
        try:
            return await _document_ids_titled(document_title)
        except Exception:
            log.exception("document_title scope lookup failed; searching nothing")
            return []
    if source_ids:
        ids: list[str] = []
        for sid in source_ids:
            try:
                if await _get_document_title(sid) is not None:
                    ids.append(str(uuid.UUID(str(sid))))
            except Exception:
                continue
        return ids
    try:
        docs = await _list_notebook_documents(notebook_id)
    except Exception:
        log.exception("notebook scope lookup failed; searching nothing")
        return []
    if document_title:
        return [d for d, t in docs if t == document_title]
    return [d for d, _ in docs]


async def _single_scope_title(scope: list[str] | None) -> str | None:
    """Title of the turn's only document (whole-doc summary target)."""
    if not scope or len(scope) != 1:
        return None
    try:
        return await _get_document_title(scope[0])
    except Exception:
        return None


async def _resolve_document_hint(question: str, notebook_id: str | None) -> str | None:
    """Scan the user message for filename hints ('lec10', 'chương 3', etc.)
    and return the best-matching Document.title from the notebook.

    Cheap ILIKE pass; no embeddings. Returns None when nothing convincing
    matches so the agent can still answer cross-document.
    """
    hits = list(_FILENAME_HINT_RE.finditer(question))
    if not hits:
        return None
    # Build LIKE patterns. Require a number for kinds that are also common
    # English/Vietnamese words ('lec', 'file'); otherwise too many false
    # positives ('lecture', 'file Canxi').
    patterns: list[str] = []
    _REQUIRES_NUM = {"lec", "file"}
    for m in hits:
        kind = (m.group("kind") or "").lower()
        num = (m.group("num") or "").strip()
        if not num and kind in _REQUIRES_NUM:
            continue
        if num:
            patterns.append(f"%{kind}%{num}%")
            patterns.append(f"%{kind}{num}%")
        else:
            patterns.append(f"%{kind}%")
    if not patterns:
        return None

    async with AsyncSessionLocal() as session:
        if notebook_id:
            try:
                nb_uuid = uuid.UUID(notebook_id)
            except (TypeError, ValueError):
                nb_uuid = None
            if nb_uuid is not None:
                # Restrict to documents linked to the current notebook.
                q = (
                    select(Document.title)
                    .join(
                        adapter_notebook_sources,
                        adapter_notebook_sources.c.document_id == Document.id,
                    )
                    .where(adapter_notebook_sources.c.notebook_id == nb_uuid)
                )
                ors = [func.lower(Document.title).like(p.lower()) for p in patterns]
                from sqlalchemy import or_
                q = q.where(or_(*ors)).limit(5)
                rows = (await session.execute(q)).all()
                return rows[0][0] if rows else None
            # A notebook chat must not pick another notebook's document: the
            # global match narrowed the turn to a document outside its scope,
            # so it searched nothing (and before that, leaked the document).
            return None
        # Outside a notebook (admin routes): search globally.
        from sqlalchemy import or_
        q2 = select(Document.title).where(
            or_(*[func.lower(Document.title).like(p.lower()) for p in patterns])
        ).limit(5)
        rows = (await session.execute(q2)).all()
        return rows[0][0] if rows else None


def _summary_to_markdown(summary: dict) -> str:
    """Render a SummaryService.generate() result into a Markdown chat answer."""
    title = summary.get("title") or "Tóm tắt"
    parts: list[str] = [f"## Tóm tắt: {title}\n"]
    overview = summary.get("overview")
    if isinstance(overview, str) and overview.strip():
        parts.append(overview.strip() + "\n")
    sections = summary.get("sections") or []
    for sec in sections:
        heading = sec.get("heading") or ""
        if heading:
            parts.append(f"\n### {heading}\n")
        body_text = sec.get("summary")
        if isinstance(body_text, str) and body_text.strip():
            parts.append(body_text.strip())
        key_points = sec.get("key_points") or []
        if isinstance(key_points, list) and key_points:
            parts.append("")
            for kp in key_points:
                if isinstance(kp, str) and kp.strip():
                    clean = kp.strip().lstrip("-•* ").strip()
                    parts.append(f"- {clean}")
        # Note: important_terms intentionally NOT rendered as a separate block.
        # Terms are highlighted inline via **bold** within summary/key_points.
    return "\n".join(parts).strip() or "Không trích xuất được tóm tắt từ tài liệu."


_SUMMARY_REQUEST_TOKENS = (
    "tóm tắt", "tom tat", "summary", "summarize", "summarise",
    "tổng quan", "tong quan", "overview", "tổng hợp", "khái quát",
    "recap", "nội dung tài liệu", "nội dung của tài liệu",
)


def _is_summary_request(message: str) -> bool:
    """Whole-document summary intent (route to map-reduce), distinct from a
    generic 'explain X' detailed question."""
    return any(tok in (message or "").lower() for tok in _SUMMARY_REQUEST_TOKENS)


def _summary_section_to_markdown(sec: dict) -> str:
    """Render one map-reduce span (heading + page range + summary + key points)."""
    heading = (sec.get("heading") or "Phần").strip()
    ps, pe = sec.get("page_start"), sec.get("page_end")
    tag = ""
    if ps is not None:
        tag = f" (trang {ps}–{pe})" if pe and pe != ps else f" (trang {ps})"
    out = [f"\n## {heading}{tag}\n"]
    body_text = sec.get("summary")
    if isinstance(body_text, str) and body_text.strip():
        out.append(body_text.strip())
    for kp in (sec.get("key_points") or []):
        if isinstance(kp, str) and kp.strip():
            out.append(f"- {kp.strip().lstrip('-•* ').strip()}")
    return "\n".join(out)


def _summary_full_to_markdown(full: dict) -> str:
    """Render a SummaryService.generate_full() result — per-span sections with
    page ranges — into a long, structured Markdown summary."""
    title = full.get("title") or "Tài liệu"
    sections = full.get("sections") or []
    parts: list[str] = [f"# Tóm tắt chi tiết: {title}\n"]
    if sections:
        parts.append(f"*Tóm tắt toàn văn — {len(sections)} phần, theo trình tự trang.*\n")
    for sec in sections:
        heading = (sec.get("heading") or "").strip()
        ps, pe = sec.get("page_start"), sec.get("page_end")
        page_tag = ""
        if ps is not None:
            page_tag = f" (trang {ps}–{pe})" if pe and pe != ps else f" (trang {ps})"
        parts.append(f"\n## {heading or 'Phần'}{page_tag}\n")
        body_text = sec.get("summary")
        if isinstance(body_text, str) and body_text.strip():
            parts.append(body_text.strip())
        for kp in (sec.get("key_points") or []):
            if isinstance(kp, str) and kp.strip():
                parts.append(f"- {kp.strip().lstrip('-•* ').strip()}")
    return "\n".join(parts).strip() or "Không trích xuất được tóm tắt từ tài liệu."


# ── Notebook chat sessions ─────────────────────────────────────────────────────

notebook_router = APIRouter(prefix="/chat")


@notebook_router.get("/sessions")
async def list_sessions(notebook_id: str):
    store = ConversationStore()
    all_convs = await store.list_conversations(limit=200)
    result = []
    for c in all_convs:
        meta = (c.get("extra_metadata") or {})
        if meta.get("notebook_id") == notebook_id:
            msgs = await store.list_messages(c["conversation_id"], limit=1000)
            result.append(_conv_to_session(c, len(msgs)))
    return result


@notebook_router.post("/sessions")
async def create_session(body: CreateSessionRequest, request: Request):
    store = ConversationStore()
    identity = get_identity(request)
    conv = await store.create_conversation(
        title=body.title,
        user_id=identity.user_id if identity else None,
        extra_metadata={
            "notebook_id": body.notebook_id,
            "model_override": body.model_override,
            _SESSION_META_KEY: True,
        },
    )
    return _conv_to_session(conv, 0)


@notebook_router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")
    msgs = await store.list_messages(session_id, limit=1000)
    session = _conv_to_session(conv, len(msgs))
    return ChatSessionWithMessagesResponse(
        **session, messages=[_msg_to_chat(m) for m in msgs]
    ).model_dump()


@notebook_router.put("/sessions/{session_id}")
async def update_session(session_id: str, body: UpdateSessionRequest):
    store = ConversationStore()
    conv = await _save_session_changes(store, session_id, body)
    msgs = await store.list_messages(session_id, limit=1000)
    return _conv_to_session(conv, len(msgs))


@notebook_router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    store = ConversationStore()
    await store.delete_conversation(session_id)
    return {"message": "Session deleted"}


@notebook_router.post("/execute")
async def execute_chat(body: ExecuteChatRequest, request: Request):
    import logging
    _log = logging.getLogger(__name__)
    store = ConversationStore()
    conv = await store.get_conversation(body.session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    # Find document_title from notebook sources (search all docs in notebook).
    # Try to resolve filename hints in the user message ('lec10', 'chương 3'…)
    # to a concrete title from the linked notebook docs.
    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title: str | None = None
    try:
        document_title = await _resolve_document_hint(body.message, notebook_id)
        if document_title:
            _log.info("execute_chat: resolved document hint → %r", document_title)
    except Exception:
        _log.exception("execute_chat: _resolve_document_hint failed")

    # Summary intent: do NOT auto-pin here — the SummaryService routing block
    # below handles single-doc (when filename hint resolved) vs multi-doc
    # (iterate all notebook sources) on its own. For non-summary chat we want
    # cross-document retrieval, so leave document_title=None unless explicitly
    # hinted.

    history: list[dict] = []
    user_appended_ok = False
    try:
        history = await load_history(store, body.session_id)
    except Exception:
        _log.exception("execute_chat: list_messages(history) failed")

    try:
        await store.append_message(body.session_id, role="user", content=body.message)
        user_appended_ok = True
    except Exception:
        _log.exception("execute_chat: append_message(user) failed")

    # S5: auto domain detection when caller didn't pick a domain manually.
    # Reasoning plane drives routing — call DomainRouter then forward picks
    # to the retriever via domain_filter. UI override still wins.
    effective_domain_filter = body.domain_filter
    if not effective_domain_filter:
        from src.agentrag.config import settings as _settings
        if _settings.DOMAIN_FILTER_ENABLED:
            try:
                from src.agentrag.services.container import get_container
                route = await get_container().domain_router.classify(body.message)
                if route.systems or route.specialties:
                    effective_domain_filter = {
                        **({"system": route.systems[0]} if route.systems else {}),
                        **({"specialties": route.specialties} if route.specialties else {}),
                    }
            except Exception:
                _log.exception("execute_chat: domain_router.classify failed")
                effective_domain_filter = None

    # Detailed / summary intent ("tóm tắt chi tiết", "explain", "tổng quan", …)
    # → force the agent's DETAILED answer path. It returns multi-section markdown
    # with [n] citations + follow-ups. Previously this routed to a medical-template
    # SummaryService that, for non-medical docs, returned only an overview (empty
    # sections) and no citations — i.e. a thin, un-citable summary.
    forced_verbosity = body.verbosity
    try:
        from src.agentrag.agent.service import _is_verbose_followup
        if _is_verbose_followup(body.message):
            forced_verbosity = "detailed"
    except Exception:
        _log.exception("execute_chat: verbosity intent detection failed")

    # Notebook isolation for EVERY retrieval of the turn (tools and the raw-
    # question search). A filename hint narrows to that one document; it used
    # to leave the scope unset, i.e. search the whole corpus.
    from src.agentrag.retrieval.context import set_document_scope

    set_document_scope(await _resolve_turn_scope(notebook_id, document_title, body.source_ids))

    result: dict
    agent_failed = False
    agent = get_agent_service()
    try:
        result = await agent.chat(
            question=body.message,
            document_title=document_title,
            chat_history=history,
            conversation_id=body.session_id,
            domain_filter=effective_domain_filter,
            verbosity=forced_verbosity,
            model_override=_picked_model(body.model_override),
        )
    except Exception as exc:
        _log.exception("execute_chat: agent.chat failed")
        agent_failed = True
        result = {
            "answer": f"⚠️ Agent failed: {type(exc).__name__}: {str(exc)[:300]}",
            "citations": [],
            "tool_trace": [],
            "timings_ms": {},
            "reasoning_path": "error",
            "plan_subqueries": [],
            "sql_query": None,
        }

    appended: dict | None = None
    try:
        appended = await store.append_message(
            body.session_id,
            role="assistant",
            content=result.get("answer", ""),
            citations=result.get("citations", []),
            tool_trace=result.get("tool_trace", []),
            timings_ms=result.get("timings_ms", {}),
            extra_metadata={
                "reasoning_path": result.get("reasoning_path"),
                "plan_subqueries": result.get("plan_subqueries") or [],
                "sql_query": result.get("sql_query"),
                "langfuse_trace_id": result.get("langfuse_trace_id"),
            },
        )
    except Exception:
        _log.exception("execute_chat: append_message(assistant) failed")
    await record_turn_memory(
        body.session_id, body.message, result.get("answer", ""),
        failed=agent_failed or result.get("reasoning_path") == "error",
    )

    # B2 — Follow-up suggestions. Best-effort: log + ignore on failure.
    follow_ups: list[str] = []
    try:
        from src.agentrag.agent.followups import generate_followups
        from src.agentrag.services.container import get_container
        follow_ups = await generate_followups(
            question=body.message,
            answer=result.get("answer", ""),
            citations=result.get("citations") or [],
            llm_gateway=get_container().llm,
        )
    except Exception:
        _log.exception("execute_chat: generate_followups failed")
    await attach_follow_ups(store, body.session_id, appended, follow_ups)

    # S6 — record chat_turn event for the activity feed (best-effort)
    try:
        identity = get_identity(request)
        timings = result.get("timings_ms") or {}
        await record_event(
            user_id=identity.user_id if identity else None,
            event_type="chat_turn",
            target_kind="conversation",
            target_id=body.session_id,
            payload={
                "message": body.message[:200],
                "message_id": appended.get("message_id") if isinstance(appended, dict) else None,
                "tokens_in": timings.get("tokens_in"),
                "tokens_out": timings.get("tokens_out"),
                "latency_ms": timings.get("total"),
                "reasoning_path": result.get("reasoning_path"),
            },
        )
    except Exception:
        _log.exception("execute_chat: record_event failed")

    # Final response — try fresh list_messages, fall back to a hand-rolled
    # message pair if DB read fails so the UI still shows both turns.
    try:
        msgs = await store.list_messages(body.session_id, limit=1000)
        return ExecuteChatResponse(
            session_id=body.session_id,
            messages=[_msg_to_chat(m) for m in msgs],
        ).model_dump()
    except Exception:
        _log.exception("execute_chat: final list_messages failed")
        fallback: list[dict] = []
        if user_appended_ok or True:
            fallback.append(_msg_to_chat({
                "role": "user", "content": body.message,
                "message_id": f"local-user-{body.session_id}",
            }))
        fallback.append(_msg_to_chat({
            "role": "assistant", "content": result.get("answer", ""),
            "citations": result.get("citations", []),
            "tool_trace": result.get("tool_trace", []),
            "timings_ms": result.get("timings_ms", {}),
            "extra_metadata": {
                "reasoning_path": result.get("reasoning_path"),
                "plan_subqueries": result.get("plan_subqueries") or [],
                "sql_query": result.get("sql_query"),
            },
            "message_id": f"local-ai-{body.session_id}",
        }))
        return ExecuteChatResponse(
            session_id=body.session_id,
            messages=fallback,
        ).model_dump()


@notebook_router.post("/regenerate")
async def regenerate_chat(body: RegenerateChatRequest, request: Request):
    """Re-run the agent for the user message that produced the given assistant
    turn. Deletes the stale assistant message, runs `agent.chat()` again with
    the same question + truncated history, appends the fresh assistant turn,
    returns full message list."""
    import logging
    _log = logging.getLogger(__name__)
    store = ConversationStore()
    conv = await store.get_conversation(body.session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    msgs = await store.list_messages(body.session_id, limit=1000)
    target_idx = next(
        (i for i, m in enumerate(msgs) if m.get("message_id") == body.assistant_message_id),
        -1,
    )
    if target_idx < 0:
        raise HTTPException(404, "Assistant message not found in session")
    if msgs[target_idx].get("role") != "assistant":
        raise HTTPException(400, "Target message is not an assistant turn")

    user_idx = target_idx - 1
    while user_idx >= 0 and msgs[user_idx].get("role") != "user":
        user_idx -= 1
    if user_idx < 0:
        raise HTTPException(400, "No preceding user message to regenerate from")

    user_question = msgs[user_idx].get("content", "")
    # Prior turns only (the question itself is passed separately), windowed the
    # same as a fresh turn — previously this sent the whole conversation.
    history = msgs[:user_idx][-settings.CHAT_HISTORY_WINDOW:] if settings.CHAT_HISTORY_WINDOW > 0 else []

    # Drop the stale assistant turn + ALL subsequent turns (user + assistant).
    # Regenerating from an old turn invalidates the downstream conversation
    # branch — keeping orphaned follow-ups produces broken history on the next
    # turn (agent thinks user already asked X when they did not).
    for stale in msgs[target_idx:]:
        try:
            await store.delete_message(body.session_id, stale["message_id"])
        except Exception:
            _log.exception("regenerate: delete_message failed for %s", stale.get("message_id"))

    # Resolve document hint + domain filter (same as execute_chat)
    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title: str | None = None
    try:
        document_title = await _resolve_document_hint(user_question, notebook_id)
    except Exception:
        _log.exception("regenerate: _resolve_document_hint failed")

    # (Summary-intent multi-doc routing is handled in the SummaryService block below.)

    effective_domain_filter = body.domain_filter
    if not effective_domain_filter:
        from src.agentrag.config import settings as _settings
        if _settings.DOMAIN_FILTER_ENABLED:
            try:
                from src.agentrag.services.container import get_container
                route = await get_container().domain_router.classify(user_question)
                if route.systems or route.specialties:
                    effective_domain_filter = {
                        **({"system": route.systems[0]} if route.systems else {}),
                        **({"specialties": route.specialties} if route.specialties else {}),
                    }
            except Exception:
                _log.exception("regenerate: domain_router.classify failed")

    # Detailed / summary intent → force the agent's DETAILED answer path (same as
    # execute_chat). Returns multi-section markdown with [n] citations + follow-ups,
    # instead of the medical-template SummaryService (overview-only, no citations).
    forced_verbosity = body.verbosity
    try:
        from src.agentrag.agent.service import _is_verbose_followup
        if _is_verbose_followup(user_question):
            forced_verbosity = "detailed"
    except Exception:
        _log.exception("regenerate: verbosity intent detection failed")

    # Same isolation as a fresh turn (see execute_chat).
    from src.agentrag.retrieval.context import set_document_scope

    turn_scope = await _resolve_turn_scope(notebook_id, document_title)
    set_document_scope(turn_scope)

    result: dict | None = None

    # Whole-doc summary → map-reduce over the ENTIRE doc (covers 100% of pages,
    # not top-K), same routing as execute_chat_stream. Single-doc only.
    _summary_doc = document_title or await _single_scope_title(turn_scope)
    if _is_summary_request(user_question) and _summary_doc:
        try:
            from src.agentrag.generation.summary_service import SummaryService

            _full = await SummaryService().generate_full(_summary_doc)
            result = {
                "answer": _summary_full_to_markdown(_full),
                "citations": [],
                "tool_trace": [],
                "timings_ms": {},
                "reasoning_path": "summary_mapreduce",
                "plan_subqueries": [],
                "sql_query": None,
            }
        except Exception:
            _log.exception("regenerate: map-reduce summary failed; falling back to agent")

    if result is None:
      agent = get_agent_service()
      try:
        result = await agent.chat(
            question=user_question,
            document_title=document_title,
            chat_history=history,
            conversation_id=body.session_id,
            domain_filter=effective_domain_filter,
            verbosity=forced_verbosity,
            model_override=_picked_model(body.model_override),
        )
      except Exception as exc:
        _log.exception("regenerate: agent.chat failed")
        result = {
            "answer": f"⚠️ Agent failed: {type(exc).__name__}: {str(exc)[:300]}",
            "citations": [],
            "tool_trace": [],
            "timings_ms": {},
            "reasoning_path": "error",
            "plan_subqueries": [],
            "sql_query": None,
        }

    appended: dict | None = None
    try:
        appended = await store.append_message(
            body.session_id,
            role="assistant",
            content=result.get("answer", ""),
            citations=result.get("citations", []),
            tool_trace=result.get("tool_trace", []),
            timings_ms=result.get("timings_ms", {}),
            extra_metadata={
                "reasoning_path": result.get("reasoning_path"),
                "plan_subqueries": result.get("plan_subqueries") or [],
                "sql_query": result.get("sql_query"),
                "regenerated": True,
                "langfuse_trace_id": result.get("langfuse_trace_id"),
            },
        )
    except Exception:
        _log.exception("regenerate: append_message failed")

    # Follow-ups (best-effort, mirrors execute_chat)
    follow_ups: list[str] = []
    try:
        from src.agentrag.agent.followups import generate_followups
        from src.agentrag.services.container import get_container
        follow_ups = await generate_followups(
            question=user_question,
            answer=result.get("answer", ""),
            citations=result.get("citations") or [],
            llm_gateway=get_container().llm,
        )
    except Exception:
        _log.exception("regenerate: generate_followups failed")
    await attach_follow_ups(store, body.session_id, appended, follow_ups)

    try:
        msgs = await store.list_messages(body.session_id, limit=1000)
        return ExecuteChatResponse(
            session_id=body.session_id,
            messages=[_msg_to_chat(m) for m in msgs],
        ).model_dump()
    except Exception:
        _log.exception("regenerate: final list_messages failed")
        raise HTTPException(500, "Regenerate succeeded but final read failed")


@notebook_router.post("/context")
async def build_context(body: dict):
    return {"context": "", "source_count": 0, "token_count": 0, "char_count": 0}


@notebook_router.post("/execute-stream")
async def execute_chat_stream(body: ExecuteChatRequest, request: Request):
    """SSE variant of /chat/execute. Emits `event: token` chunks for the
    semantic answer path; falls back to a single `event: done` for the summary
    path (which is already fast and produces one structured block)."""
    import logging
    import json as _json
    _log = logging.getLogger(__name__)

    store = ConversationStore()
    conv = await store.get_conversation(body.session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title: str | None = None
    if not body.source_ids:
        # No explicit selection → the single-doc filename hint may narrow the
        # turn to one notebook document.
        try:
            document_title = await _resolve_document_hint(body.message, notebook_id)
        except Exception:
            _log.exception("execute_chat_stream: _resolve_document_hint failed")
    # Ticked sources / filename hint / whole notebook, by document id. Fails
    # closed: ticked-but-deleted sources or a lookup error search nothing.
    turn_scope = await _resolve_turn_scope(notebook_id, document_title, body.source_ids)
    _summary_title = document_title or await _single_scope_title(turn_scope)

    history: list[dict] = []
    try:
        history = await load_history(store, body.session_id)
    except Exception:
        _log.exception("execute_chat_stream: list_messages(history) failed")
    try:
        await store.append_message(body.session_id, role="user", content=body.message)
    except Exception:
        pass

    effective_domain_filter = body.domain_filter
    if not effective_domain_filter:
        from src.agentrag.config import settings as _settings
        if _settings.DOMAIN_FILTER_ENABLED:
            try:
                from src.agentrag.services.container import get_container
                route = await get_container().domain_router.classify(body.message)
                if route.systems or route.specialties:
                    effective_domain_filter = {
                        **({"system": route.systems[0]} if route.systems else {}),
                        **({"specialties": route.specialties} if route.specialties else {}),
                    }
            except Exception:
                _log.exception("execute_chat_stream: domain_router.classify failed")

    # Detailed / summary intent → force the agent's detailed streaming answer
    # (multi-section markdown + [n] citations + follow-ups). Previously this
    # streamed the medical-template SummaryService, which for non-medical docs
    # produced only an overview (all template sections empty) and no citations.
    from src.agentrag.agent.service import _is_verbose_followup
    forced_verbosity = body.verbosity
    try:
        if _is_verbose_followup(body.message):
            forced_verbosity = "detailed"
    except Exception:
        _log.exception("execute_chat_stream: verbosity intent detection failed")

    def _sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {_json.dumps(data, ensure_ascii=False)}\n\n"

    async def event_generator():
        try:
            # Whole-document summary → map-reduce over the ENTIRE doc (covers
            # 100% of pages, not top-K retrieval). Single-doc only; multi-doc
            # compare stays on the agent path below.
            # Scope first: the summary reads the document by title, and the
            # store applies the turn's id scope to that read.
            from src.agentrag.retrieval.context import set_document_scope as _set_scope
            _set_scope(turn_scope)
            _summary_doc = _summary_title
            if _is_summary_request(body.message) and _summary_doc:
                try:
                    from src.agentrag.generation.summary_service import SummaryService

                    svc = SummaryService()
                    header = f"# Tóm tắt chi tiết: {_summary_doc}\n"
                    collected: list[str] = [header]
                    yield _sse("status", {"step": "summary", "message": "Đang tóm tắt toàn văn tài liệu…"})
                    yield _sse("token", {"text": header})
                    total = 0
                    done = 0
                    async for kind, payload in svc.iter_sections(_summary_doc):
                        if kind == "meta":
                            total = payload.get("total", 0)
                            yield _sse("status", {"step": "summary", "total": total, "done": 0,
                                                  "message": f"Tóm tắt {total} phần…"})
                            continue
                        done += 1
                        md = _summary_section_to_markdown(payload)
                        collected.append(md)
                        for i in range(0, len(md), 400):
                            yield _sse("token", {"text": md[i:i + 400]})
                        yield _sse("status", {"step": "summary", "total": total, "done": done,
                                              "message": f"Đã tóm tắt {done}/{total} phần"})
                    full_md = "\n".join(collected).strip()
                    try:
                        await store.append_message(
                            body.session_id, role="assistant", content=full_md,
                            extra_metadata={"reasoning_path": "summary_mapreduce", "batches": total},
                        )
                    except Exception:
                        _log.exception("execute_chat_stream: append map-reduce summary failed")
                    yield _sse("done", {
                        "reasoning_path": "summary_mapreduce",
                        "citations": [],
                        "answer_length": len(full_md),
                    })
                    return
                except Exception:
                    _log.exception("execute_chat_stream: map-reduce summary failed; falling back to agent")

            # Semantic path — stream via agent.chat_stream.
            from src.agentrag.retrieval.context import set_domain_filter, set_document_scope
            set_domain_filter(effective_domain_filter)
            # Ticked sources / notebook docs / hinted doc, by id. [] (empty
            # notebook) means nothing, not everything.
            set_document_scope(turn_scope)
            agent = get_agent_service()
            collected: list[str] = []
            stream_done = False
            stream_error = False
            stream_citations: list[dict] = []
            stream_tool_trace: list[dict] = []
            stream_timings: dict = {}
            async for chunk in agent.chat_stream(
                question=body.message,
                document_title=document_title,
                chat_history=history,
                conversation_id=body.session_id,
                model_override=_picked_model(body.model_override),
                verbosity=forced_verbosity,
            ):
                if "event: token" in chunk:
                    try:
                        data_line = chunk.split("data: ", 1)[-1].strip()
                        token = _json.loads(data_line).get("text", "")
                        if token:
                            collected.append(token)
                    except Exception:
                        pass
                elif "event: error" in chunk:
                    # agent.chat_stream reports failures as an error frame
                    # instead of raising: what was collected is a partial answer.
                    stream_error = True
                elif "event: done" in chunk:
                    stream_done = True
                    # Capture citations from the terminal done frame so we can
                    # persist them on the message (the UI reads citations +
                    # follow-ups from the refetched session, not the SSE stream).
                    try:
                        data_line = chunk.split("data: ", 1)[-1].strip()
                        _done = _json.loads(data_line)
                        if isinstance(_done.get("citations"), list):
                            stream_citations = _done["citations"]
                        if isinstance(_done.get("tool_trace"), list):
                            stream_tool_trace = _done["tool_trace"]
                        if isinstance(_done.get("timings_ms"), dict):
                            stream_timings = _done["timings_ms"]
                    except Exception:
                        pass
                yield chunk
            full_answer = "".join(collected)
            if full_answer:
                # Follow-up suggestions (best-effort) so the chips survive the
                # post-stream refetch, matching the non-streaming execute path.
                follow_ups: list[str] = []
                try:
                    from src.agentrag.agent.followups import generate_followups
                    from src.agentrag.services.container import get_container
                    follow_ups = await generate_followups(
                        question=body.message,
                        answer=full_answer,
                        citations=stream_citations,
                        llm_gateway=get_container().llm,
                    )
                except Exception:
                    _log.exception("execute_chat_stream: generate_followups failed")
                try:
                    await store.append_message(
                        body.session_id, role="assistant", content=full_answer,
                        citations=stream_citations,
                        tool_trace=stream_tool_trace,
                        timings_ms=stream_timings,
                        extra_metadata={
                            "reasoning_path": "semantic",
                            "follow_ups": follow_ups,
                        },
                    )
                except Exception:
                    _log.exception("execute_chat_stream: append assistant failed")
                await record_turn_memory(
                    body.session_id, body.message, full_answer,
                    failed=stream_error or not stream_done,
                )
        except Exception as exc:
            _log.exception("execute_chat_stream: error")
            yield _sse("error", {"detail": f"{type(exc).__name__}: {str(exc)[:200]}"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Source-based chat (streaming) ─────────────────────────────────────────────

source_router = APIRouter()


@source_router.post("/sources/{source_id}/chat/sessions")
async def create_source_session(source_id: str, body: CreateSourceChatSessionRequest, request: Request):
    store = ConversationStore()
    doc_title = await _get_document_title(source_id)
    identity = get_identity(request)
    conv = await store.create_conversation(
        title=body.title or doc_title,
        user_id=identity.user_id if identity else None,
        extra_metadata={
            "source_id": source_id,
            "document_title": doc_title,
            "model_override": body.model_override,
            _SESSION_META_KEY: True,
        },
    )
    return ChatSessionResponse(
        id=conv["conversation_id"],
        notebook_id="",
        title=conv.get("title"),
        model_override=body.model_override,
        message_count=0,
        created=conv.get("created_at", ""),
        updated=conv.get("updated_at", ""),
    ).model_dump()


@source_router.get("/sources/{source_id}/chat/sessions")
async def list_source_sessions(source_id: str):
    store = ConversationStore()
    all_convs = await store.list_conversations(limit=200)
    result = []
    for c in all_convs:
        if (c.get("extra_metadata") or {}).get("source_id") == source_id:
            msgs = await store.list_messages(c["conversation_id"], limit=1000)
            result.append(
                ChatSessionResponse(
                    id=c["conversation_id"],
                    notebook_id="",
                    title=c.get("title"),
                    model_override=(c.get("extra_metadata") or {}).get("model_override"),
                    message_count=len(msgs),
                    created=c.get("created_at", ""),
                    updated=c.get("updated_at", ""),
                ).model_dump()
            )
    return result


@source_router.get("/sources/{source_id}/chat/sessions/{session_id}")
async def get_source_session(source_id: str, session_id: str):
    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")
    msgs = await store.list_messages(session_id, limit=1000)
    return ChatSessionWithMessagesResponse(
        id=session_id,
        notebook_id="",
        title=conv.get("title"),
        model_override=(conv.get("extra_metadata") or {}).get("model_override"),
        message_count=len(msgs),
        created=conv.get("created_at", ""),
        updated=conv.get("updated_at", ""),
        messages=[_msg_to_chat(m) for m in msgs],
    ).model_dump()


@source_router.put("/sources/{source_id}/chat/sessions/{session_id}")
async def update_source_session(source_id: str, session_id: str, body: UpdateSessionRequest):
    store = ConversationStore()
    conv = await _save_session_changes(store, session_id, body)
    msgs = await store.list_messages(session_id, limit=1000)
    return ChatSessionResponse(
        id=session_id, notebook_id="", title=conv.get("title"),
        model_override=(conv.get("extra_metadata") or {}).get("model_override"),
        message_count=len(msgs), created=conv.get("created_at", ""),
        updated=conv.get("updated_at", ""),
    ).model_dump()


@source_router.delete("/sources/{source_id}/chat/sessions/{session_id}")
async def delete_source_session(source_id: str, session_id: str):
    store = ConversationStore()
    await store.delete_conversation(session_id)
    return {"message": "Session deleted"}


@source_router.post("/sources/{source_id}/chat/sessions/{session_id}/messages")
async def send_message(
    source_id: str,
    session_id: str,
    body: SendMessageRequest,
    request: Request,
):
    """SSE streaming chat using direct RAG — strictly filtered to the source document."""
    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    meta = conv.get("extra_metadata") or {}
    document_title = meta.get("document_title")

    history = await load_history(store, session_id)
    await store.append_message(session_id, role="user", content=body.message)

    admin = is_admin(request)

    # The document this session chats with, by id: `document_title` alone also
    # matched other users' documents with the same filename.
    scope_doc = meta.get("source_id") or source_id

    async def event_stream():
        from src.agentrag.retrieval.context import set_document_scope

        try:
            set_document_scope([str(uuid.UUID(str(scope_doc)))])
        except (TypeError, ValueError):
            set_document_scope([])
        yield json.dumps({"type": "user", "content": body.message}) + "\n"
        try:
            answer, citations, highlights, tool_trace = await _direct_rag(
                question=body.message,
                document_title=document_title,
                history=history,
                model=_picked_model(body.model_override),
            )
        except Exception as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
            return

        # Stream answer word-by-word so the UI sees streaming
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else word + " "
            yield json.dumps({"type": "ai", "content": chunk}) + "\n"
            await asyncio.sleep(0)  # yield control

        # _direct_rag bypasses the graph's ground node, which is where
        # citations get their source_id; without it [n] could not open anything.
        from src.agentrag.agent.service import _attach_source_ids

        await _attach_source_ids(citations)
        appended = await store.append_message(
            session_id,
            role="assistant",
            content=answer,
            citations=citations,
            tool_trace=tool_trace,
        )
        # S6 — activity event for source chat turn
        identity_src = get_identity(request)
        await record_event(
            user_id=identity_src.user_id if identity_src else None,
            event_type="chat_turn",
            target_kind="conversation",
            target_id=session_id,
            payload={
                "message": body.message[:200],
                "message_id": appended.get("message_id") if isinstance(appended, dict) else None,
                "source_id": source_id,
            },
        )

        # Follow-up suggestions (best-effort), mirroring notebook chat so source
        # chat also offers next-question chips. Failure never breaks the stream.
        follow_ups: list[str] = []
        try:
            from src.agentrag.agent.followups import generate_followups
            from src.agentrag.services.container import get_container
            follow_ups = await generate_followups(
                question=body.message,
                answer=answer,
                citations=citations,
                llm_gateway=get_container().llm,
            )
        except Exception:
            pass
        # Persist follow_ups on the assistant turn so they survive a reload.
        await attach_follow_ups(store, session_id, appended, follow_ups)
        await record_turn_memory(session_id, body.message, answer)

        on_sources = [
            {
                "id": c.get("content_hash", ""),
                "title": c.get("document_title", ""),
                "excerpt": c.get("excerpt", ""),
                "page": c.get("page"),
                "segment_type": c.get("segment_type", "text"),
            }
            for c in citations
        ]
        yield json.dumps({
            "type": "context",
            "sources": on_sources,
            "insights": [],
            "notes": [],
            "highlights": highlights,
            "citations": citations,
            "follow_ups": follow_ups,
        }) + "\n"

        if admin and tool_trace:
            yield json.dumps({"type": "reasoning", "tool_trace": tool_trace}) + "\n"

        yield json.dumps({"type": "complete"}) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Cache identical (question, document) answers for 5 minutes — page reloads
# from the UI fire the same chat call repeatedly while the user is reading.
_DIRECT_RAG_CACHE: TTLCache[str, tuple] = TTLCache(maxsize=512, ttl=300)


def _direct_rag_cache_key(
    question: str, document_title: str | None, history: list[dict], model: str | None = None
) -> str:
    h = hashlib.sha256()
    h.update((question or "").strip().lower().encode("utf-8"))
    h.update(b"|")
    h.update((document_title or "").encode("utf-8"))
    h.update(b"|")
    # The turn's document ids: titles collide across users, and a title-only
    # key served one user's cached answer to another's same-named document.
    from src.agentrag.retrieval.context import get_document_scope

    h.update(json.dumps(get_document_scope()).encode("utf-8"))
    h.update(b"|")
    h.update((model or "").encode("utf-8"))
    h.update(b"|")
    # Include last 2 turns so multi-turn refinements still work
    for m in (history or [])[-2:]:
        h.update((m.get("role", "") + ":" + (m.get("content") or "")).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


async def _direct_rag(
    question: str,
    document_title: str | None,
    history: list[dict],
    model: str | None = None,
) -> tuple[str, list[dict], list[str], list[dict]]:
    """Answer about one document: (answer, citations, highlights, tool_trace).

    Cached for identical questions and bounded by AGENT_TOTAL_TIMEOUT_S, like
    notebook chat. Raises with a message for the user when there is no answer;
    a failure is never cached."""
    from src.agentrag.agent.service import BUSY_MESSAGE

    cache_key = _direct_rag_cache_key(question, document_title, history, model)
    cached = _DIRECT_RAG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        async with asyncio.timeout(settings.AGENT_TOTAL_TIMEOUT_S):
            payload = await _answer_from_document(question, document_title, history, model)
    except TimeoutError:
        raise TimeoutError(BUSY_MESSAGE) from None
    if not payload[0].strip():
        raise RuntimeError("Chưa tạo được câu trả lời, vui lòng thử lại.")
    _DIRECT_RAG_CACHE[cache_key] = payload
    return payload


async def _answer_from_document(
    question: str,
    document_title: str | None,
    history: list[dict],
    model: str | None,
) -> tuple[str, list[dict], list[str], list[dict]]:
    """Retrieve filtered chunks then answer with a single LLM call.

    Uses `hybrid_kg` retrieval (so StructMem entries enrich the context) but
    strictly client-filters to `document_title` — preserves the per-source
    isolation the UI promises while still benefiting from richer signals.
    """
    from src.agentrag.agent.service import (
        ANTI_INJECTION_RULE,
        LOW_RELEVANCE_RULE,
        _empty_context_refusal,
        _find_answer_field,
        _low_relevance,
        _should_drop_abstention_citations,
        _strip_citation_markers,
    )
    from src.agentrag.retrieval.elasticsearch_retriever import ElasticsearchRetriever
    from src.agentrag.services.llm_gateway import LLMGateway

    # Summary / "detailed" intent → pull a wider slice of the document and ask
    # for a thorough multi-section answer instead of a terse reply.
    q_low = (question or "").lower()
    detailed = any(
        k in q_low
        for k in (
            "tóm tắt", "summary", "summarize", "chi tiết", "tổng quan",
            "overview", "explain", "giải thích", "trình bày", "phân tích",
        )
    )

    retriever = ElasticsearchRetriever()
    # Use hybrid_kg if StructMem is enabled, otherwise plain hybrid.
    retrieval_mode = "hybrid_kg" if settings.STRUCTMEM_ENABLED else "hybrid"
    result = await retriever.search(
        query=question,
        mode=retrieval_mode,
        top_k=30 if detailed else 12,  # detailed asks need broad coverage
        document_title=document_title,
        rerank=settings.RETRIEVAL_RERANK_ENABLED,
    )
    hits = result.get("results", [])

    if document_title:
        filtered = [h for h in hits if h.get("document_title") == document_title]
        hits = filtered if filtered else hits  # fall back if filter empties list

    # Trim to keep the LLM context tight. Detailed/summary asks get a larger cap
    # so the answer can cover the whole document, not just the top few chunks.
    cap = max(settings.AGENT_MAX_CONTEXT_CHUNKS, 20) if detailed else settings.AGENT_MAX_CONTEXT_CHUNKS
    hits = hits[:cap]

    # Number the context blocks so the model can cite them with [n] markers that
    # line up 1:1 with citations[n-1] in the frontend hover-cards. Prefer hits
    # with a content_hash (real, clickable sources); fall back to all hits.
    source_hits = [h for h in hits if h.get("content_hash")] or hits
    tool_trace = [
        {
            "tool_name": retrieval_mode + "_search",
            "tool_input": {"query": question, "document_title": document_title},
            "result_count": len(hits),
            "rerank_reason": result.get("rerank_reason"),
        }
    ]
    # Same rule as notebook chat: with nothing to ground on, the model would
    # answer from memory, so it is not called.
    refusal = _empty_context_refusal(question, source_hits)
    if refusal is not None:
        return refusal["answer"], [], [], tool_trace
    floor = settings.RETRIEVAL_RELEVANCE_MIN_PROB

    context_parts = []
    for i, h in enumerate(source_hits, start=1):
        section = h.get("section_path", "")
        content = h.get("content", "")
        page = h.get("page_start")
        loc = f"{section}" + (f" • p.{page}" if page else "") if (section or page) else ""
        header = f"[{i}]" + (f" ({loc})" if loc else "")
        context_parts.append(f"{header}\n{content}")
    context_text = "\n\n---\n\n".join(context_parts)

    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in (history or [])[-6:]
    )

    length_directive = (
        "This is a DETAILED request: write a thorough, multi-section answer. Use `##` "
        "section headings on their own line, NUMBERED lists (`1.` `2.`) for sequences, "
        "steps and ranked items, and `- ` bullets for parallel facts. MIX prose passages "
        "with lists — open each section with 1-2 sentences of prose before any list. Cover "
        "every major aspect present in the context; do not stop at a single intro paragraph. "
        if detailed else
        "Keep the answer focused on the question; still use **bold** and bullets when useful. "
    )
    system_prompt = (
        "You are a helpful study assistant. Answer ONLY from the provided context. "
        + ANTI_INJECTION_RULE
        + (LOW_RELEVANCE_RULE if _low_relevance(source_hits, floor) else "") +
        "Use the same language as the question (Vietnamese if question is Vietnamese). "
        "Use **bold** for key terms. The context blocks are numbered like [1], [2]. "
        "Cite the supporting block inline with its bracketed number right after the "
        "claim it supports, e.g. [1]; combine like [1][2] when several apply. "
        "Cite every factual claim. "
        + length_directive +
        "Return a JSON object with exactly two keys:\n"
        "  \"answer\": <full answer text in markdown>,\n"
        "  \"highlights\": [<3-5 key bullet points as strings>]\n"
        "If the context does not contain the answer, say so plainly in the answer field. "
        "ONLY return the JSON object, nothing else."
    )
    user_prompt = json.dumps({
        "question": question,
        "history": history_text,
        "context": context_text,
    }, ensure_ascii=False)

    llm = LLMGateway()
    data, _ = await llm.json_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        task="answer",
        model=model,
    )

    answer = str(data.get("answer") or _find_answer_field(data) or "")
    highlights = data.get("highlights") or []

    citations = [
        {
            "source": i,
            "content_hash": h.get("content_hash", ""),
            "document_title": h.get("document_title", ""),
            "section_path": h.get("section_path", ""),
            "excerpt": (h.get("content") or "")[:300],
            "page": h.get("page_start"),
            "segment_type": h.get("segment_type", "text"),
            "source_id": h.get("document_id") or h.get("source_id"),
        }
        for i, h in enumerate(source_hits, start=1)
    ]
    if _should_drop_abstention_citations(answer, source_hits, floor):
        # "No information" with a list of sources under it reads as sourced.
        answer, citations = _strip_citation_markers(answer), []
    return answer, citations, highlights, tool_trace


# ── Chat with attached image (ad-hoc vision Q&A) ─────────────────────────────


@notebook_router.post("/with-image")
async def chat_with_image(
    request: Request,
    session_id: str = Form(...),
    message: str = Form(...),
    image: UploadFile = File(...),
):
    """Ad-hoc multimodal chat — user drops an image into the chat and asks
    a question about it. Image is saved under data/images/chat-uploads/,
    then VisionService describes it AND the answer LLM receives the actual
    bytes (via multimodal). Result persists to the conversation."""
    import logging, os as _os, time as _time, uuid as _uuid
    from pathlib import Path as _Path
    _log = logging.getLogger(__name__)

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(400, "image content_type must be image/*")

    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    raw = await image.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "image too large (max 20MB)")
    ext = (image.filename or "uploaded.jpg").rsplit(".", 1)[-1].lower()
    if ext not in ("jpg", "jpeg", "png", "webp", "gif"):
        ext = "jpg"
    fname = f"{_uuid.uuid4().hex}.{ext}"
    upload_dir = chat_upload_dir(session_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    save_path = upload_dir / fname
    save_path.write_bytes(raw)
    rel_url = f"/images/chat-uploads/{session_id}/{fname}"
    public_url = (
        settings.PUBLIC_BASE_URL.rstrip("/") + rel_url
        if getattr(settings, "PUBLIC_BASE_URL", None)
        else rel_url
    )

    # Persist user turn with image marker so UI can render thumbnail.
    user_content = message.strip() or "[Hỏi về hình đã đính kèm]"
    try:
        await store.append_message(
            session_id, role="user", content=user_content,
            extra_metadata={"attached_image_url": rel_url, "attached_image_mime": image.content_type},
        )
    except Exception:
        _log.exception("with-image: append user msg failed")

    # Call vision-capable LLM directly (no retrieval — ad-hoc Q&A on image).
    answer_text: str
    try:
        from src.agentrag.services.container import get_container
        gateway = get_container().llm
        system_prompt = (
            "Bạn là trợ lý y khoa. Trả lời câu hỏi của người dùng dựa vào hình "
            "ảnh được đính kèm. Sử dụng **bold** cho thuật ngữ y khoa, "
            "$...$ cho công thức nếu cần."
        )
        desc, _lat = await gateway.vision_response(
            system_prompt=system_prompt,
            text_prompt=user_content,
            image_bytes=raw,
            mime_type=image.content_type,
            task="answer",
        )
        answer_text = (desc or "").strip()
        if not answer_text:
            answer_text = "Không tạo được mô tả từ hình ảnh."
    except Exception as exc:
        _log.exception("with-image: vision call failed")
        answer_text = f"⚠️ Lỗi xử lý ảnh: {type(exc).__name__}"

    try:
        await store.append_message(
            session_id, role="assistant", content=answer_text,
            extra_metadata={
                "reasoning_path": "vision_chat",
                "attached_image_url": rel_url,
            },
        )
    except Exception:
        _log.exception("with-image: append assistant msg failed")

    try:
        from src.agentrag.observability.activity import record_event
        identity = get_identity(request)
        await record_event(
            user_id=identity.user_id if identity else None,
            event_type="chat_turn",
            target_kind="conversation",
            target_id=session_id,
            payload={"message": user_content[:200], "has_image": True},
        )
    except Exception:
        pass

    msgs = await store.list_messages(session_id, limit=1000)
    return ExecuteChatResponse(
        session_id=session_id,
        messages=[_msg_to_chat(m) for m in msgs],
    ).model_dump()


# ── Feedback (thumbs up/down) ─────────────────────────────────────────────────


@notebook_router.post("/feedback")
async def submit_chat_feedback(body: dict, request: Request):
    """Upsert thumbs-up/down on an assistant turn. Used later for prompt
    tuning / preference-pair datasets.

    Body: { turn_id, rating: +1|-1, session_id?, comment?, question?, answer?, reasoning_path? }
    """
    from src.agentrag.adapter.auth import get_identity
    from src.agentrag.adapter.db import AdapterChatFeedback

    turn_id = (body or {}).get("turn_id")
    rating = (body or {}).get("rating")
    if not turn_id or rating not in (1, -1, "1", "-1"):
        raise HTTPException(400, "turn_id + rating (+1 or -1) required")
    rating_int = int(rating)

    identity = get_identity(request)
    user_id = identity.user_id if identity else "anonymous"

    async with AsyncSessionLocal() as session:
        # Upsert: find existing row for (user, turn) → update; else insert.
        existing = (
            await session.execute(
                select(AdapterChatFeedback).where(
                    AdapterChatFeedback.user_id == user_id,
                    AdapterChatFeedback.turn_id == str(turn_id),
                )
            )
        ).scalar_one_or_none()
        if existing:
            existing.rating = rating_int
            if "comment" in body:
                existing.comment = body.get("comment") or None
        else:
            session.add(AdapterChatFeedback(
                user_id=user_id,
                conversation_id=body.get("session_id"),
                turn_id=str(turn_id),
                rating=rating_int,
                comment=body.get("comment") or None,
                question=body.get("question"),
                answer=body.get("answer"),
                reasoning_path=body.get("reasoning_path"),
            ))
        await session.commit()
    # Mirror the rating to Langfuse as a score on the turn's trace (best-effort).
    try:
        from src.agentrag.config import settings as _settings

        if _settings.LANGFUSE_ENABLED:
            import uuid as _uuid

            from src.agentrag.common.langfuse_client import score_trace

            async with AsyncSessionLocal() as s2:
                msg = (
                    await s2.execute(
                        select(ChatMessage).where(ChatMessage.id == _uuid.UUID(str(turn_id)))
                    )
                ).scalar_one_or_none()
            trace_id = (msg.extra_metadata or {}).get("langfuse_trace_id") if msg else None
            score_trace(trace_id, name="user_feedback", value=float(rating_int), comment=body.get("comment"))
    except Exception:
        pass
    # Emit activity event so feedback shows up in user's activity feed.
    try:
        from src.agentrag.observability.activity import record_event
        await record_event(
            user_id=user_id if user_id != "anonymous" else None,
            event_type="chat_feedback",
            target_kind="chat_turn",
            target_id=str(turn_id),
            payload={
                "rating": rating_int,
                "session_id": body.get("session_id"),
                "reasoning_path": body.get("reasoning_path"),
            },
        )
    except Exception:
        pass
    return {"ok": True, "rating": rating_int}


@notebook_router.delete("/account")
async def delete_account(request: Request):
    """P4 right-to-delete: erase ALL data for the authenticated user across Postgres,
    Elasticsearch and image storage. Refuses anonymous/legacy identities (they map to
    shared data, not one account)."""
    from src.agentrag.adapter.account_deletion import delete_user_data

    identity = get_identity(request)
    if (
        identity is None
        or getattr(identity, "is_legacy", False)
        or getattr(identity, "user_id", "anonymous") in ("anonymous", "", None)
    ):
        raise HTTPException(403, "account deletion requires an authenticated user")
    counts = await delete_user_data(identity.user_id)
    return {"deleted": counts}


# ── Chat starters ─────────────────────────────────────────────────────────────


def _parse_source_uuid(source_id: str) -> uuid.UUID:
    return uuid.UUID(source_id.removeprefix("source:"))


async def _load_source_starter_inputs(source_id: str) -> tuple[str, str]:
    """Return (title, summary_text) for a source. summary_text prefers existing
    insights; falls back to the first text segments. Best-effort — ('', '') on miss."""
    try:
        sid = _parse_source_uuid(source_id)
    except (ValueError, TypeError):
        return "", ""
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, sid)
        if not doc:
            return "", ""
        title = doc.title or ""
        insights = (
            await session.execute(
                select(AdapterSourceInsight.content)
                .where(AdapterSourceInsight.source_id == sid)
                .order_by(AdapterSourceInsight.created_at.desc())
                .limit(20)
            )
        ).scalars().all()
        summary = "\n".join(c for c in insights if c)[:1500]
        if not summary:
            seg_rows = (
                await session.execute(
                    select(Segment.content)
                    .where(Segment.document_id == sid)
                    .order_by(Segment.position)
                    .limit(8)
                )
            ).scalars().all()
            summary = "\n".join(s for s in seg_rows if s)[:1500]
        return title, summary


async def _load_notebook_starter_inputs(notebook_id: str) -> tuple[list[str], str]:
    """Return (titles, summary_text) for all sources linked to a notebook."""
    try:
        nb = uuid.UUID(notebook_id)
    except (ValueError, TypeError):
        return [], ""
    async with AsyncSessionLocal() as session:
        doc_ids = (
            await session.execute(
                select(adapter_notebook_sources.c.document_id)
                .where(adapter_notebook_sources.c.notebook_id == nb)
            )
        ).scalars().all()
        if not doc_ids:
            return [], ""
        titles: list[str] = []
        for did in doc_ids:
            doc = await session.get(Document, did)
            if doc and doc.title:
                titles.append(doc.title)
        summaries = (
            await session.execute(
                select(AdapterSourceInsight.content)
                .where(AdapterSourceInsight.source_id.in_(doc_ids))
                .order_by(AdapterSourceInsight.created_at.desc())
                .limit(20)
            )
        ).scalars().all()
        summary = "\n".join(c for c in summaries if c)[:1500]
        return titles, summary


@source_router.get("/sources/{source_id}/chat/starters")
async def get_source_starters(source_id: str):
    import logging
    from src.agentrag.agent.starters import generate_starters
    from src.agentrag.services.container import get_container
    _log = logging.getLogger(__name__)
    try:
        title, summary = await _load_source_starter_inputs(source_id)
        out = await generate_starters(
            kind="source",
            titles=[title],
            summary_text=summary,
            llm_gateway=get_container().llm,
        )
    except Exception:
        _log.exception("get_source_starters failed")
        out = []
    return ChatStartersResponse(starters=out).model_dump()


@notebook_router.get("/starters")
async def get_notebook_starters(notebook_id: str):
    import logging
    from src.agentrag.agent.starters import generate_starters
    from src.agentrag.services.container import get_container
    _log = logging.getLogger(__name__)
    try:
        titles, summary = await _load_notebook_starter_inputs(notebook_id)
        out = await generate_starters(
            kind="notebook",
            titles=titles,
            summary_text=summary,
            llm_gateway=get_container().llm,
        )
    except Exception:
        _log.exception("get_notebook_starters failed")
        out = []
    return ChatStartersResponse(starters=out).model_dump()


router.include_router(notebook_router)
