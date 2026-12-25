"""Chat endpoints: map open-notebook chat sessions to AgentRag conversations."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import unicodedata
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path

from cachetools import TTLCache
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from sqlalchemy import select

from src.agentrag.adapter.auth import get_identity, is_admin
from src.agentrag.observability.activity import record_event
from src.agentrag.adapter.db import AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.adapter.models import (
    ChatFeedback,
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
from src.agentrag.adapter.routers.models import offered_pick
from src.agentrag.agent.factory import get_agent_service
from src.agentrag.agent.service import NO_ANSWER_MESSAGE, _any_of, question_in_full
from src.agentrag.chat.history import CHAT_UPLOADS, ConversationStore, chat_upload_dir
from src.agentrag.chat.turns import (
    attach_follow_ups,
    forget_turns_since,
    load_history,
    record_turn_memory,
    save_question,
    save_streamed_turn,
)
from src.agentrag.common.corpus_version import get_corpus_version
from src.agentrag.common.streaming import stream_response
from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import Document, Segment

logger = logging.getLogger(__name__)

router = APIRouter()

# ── Helpers ───────────────────────────────────────────────────────────────────

_SESSION_META_KEY = "open_notebook_session"


def _conv_to_session(conv: dict, message_count: int = 0) -> dict:
    meta = conv.get("extra_metadata") or {}
    return ChatSessionResponse(
        id=conv["conversation_id"],
        notebook_id=meta.get("notebook_id", ""),
        title=conv.get("title"),
        model_override=offered_pick(meta.get("model_override")),
        message_count=message_count,
        created=conv.get("created_at", ""),
        updated=conv.get("updated_at", ""),
    ).model_dump()


def _picked_model(model_id: str | None) -> str | None:
    """The picker sends `prefix::provider::model`. Keep the bare model name
    (e.g. deepseek-v4-pro) so AgentLLM's prefix routing applies. None, which is the
    default model, for one that is not offered: a question to it could only fail."""
    pick = offered_pick(model_id)
    return pick.split("::")[-1] if pick else None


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
        source_ids=extra.get("source_ids"),
        timestamp=msg.get("created_at"),
    ).model_dump()


async def _get_document_title(source_id: str) -> str | None:
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, uuid.UUID(source_id))
        return doc.title if doc else None


# How a question or a title names a document: "lec10", "Lec. 10", "Bài12",
# "chuong_03", "bài số 3". The number is required: "bài", "chương" and "file" alone
# are ordinary words ("theo bài này"). `more` is a second number ("bài 1 và 2",
# "bài 1 tới 3") or a part of the first ("bài 2.3").
_DOCUMENT_NAME_RE = re.compile(
    r"(?<![^\W_])(?P<kind>chương|chuong|chapter|bài|bai|file|lecture|lec)[\s._-]*(?:số\s*)?(?P<num>\d{1,3})(?!\d)"
    r"(?P<more>\s*(?:[,;&+/.–-]|và|với|đến|tới|hoặc|hay|cùng|and|or|to)?\s*(?:số\s*)?\d)?",
    re.IGNORECASE,
)
_SAME_KIND = {"chuong": "chương", "chapter": "chương", "bai": "bài", "lecture": "lec"}


def _names_in(text: str) -> set[tuple[str, int]]:
    """{("chương", 3), ...}: file names from a Mac spell "ư" as two characters."""
    return {
        (_SAME_KIND.get(kind := m["kind"].lower(), kind), int(m["num"]))
        for m in _DOCUMENT_NAME_RE.finditer(unicodedata.normalize("NFC", text))
    }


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
    excluded_source_ids: list[str] | None = None,
) -> list[str] | None:
    """The document ids one chat turn may retrieve from. Fails CLOSED.

    - ticked sources → exactly those that still exist (none → [], never "all");
    - un-ticked sources → the rest of the notebook. The web app sends these: it
      loads the list in pages and does not know the sources further down;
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
    if excluded_source_ids is not None:
        return [d for d, _ in docs if d not in excluded_source_ids]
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
    """Title of the one document the question names ("lec10", "chương 3"), from
    the notebook, or from all documents outside a notebook (admin routes).

    None when it names several, or when none or several match: the turn then
    reads everything it may, which costs less than reading the wrong document.
    A notebook chat never picks another notebook's document.
    """
    question = unicodedata.normalize("NFC", question)
    named = _names_in(question)
    if not named or any(m["more"] for m in _DOCUMENT_NAME_RE.finditer(question)):
        return None
    if notebook_id:
        titles = [title for _, title in await _list_notebook_documents(notebook_id)]
    else:
        async with AsyncSessionLocal() as session:
            titles = [row[0] for row in (await session.execute(select(Document.title))).all()]
    matches = [title for title in titles if named <= _names_in(title)]
    return matches[0] if len(matches) == 1 else None


async def _turn_documents(
    notebook_id: str | None,
    question: str,
    source_ids: list[str] | None,
    excluded_source_ids: list[str] | None,
) -> tuple[str | None, list[str] | None]:
    """What one notebook turn reads: (title of the document the question names,
    ids of the documents it may search). With an explicit choice of sources a name
    in the question narrows nothing: the document could be one that was left out."""
    title: str | None = None
    if not source_ids and excluded_source_ids is None:
        try:
            title = await _resolve_document_hint(question, notebook_id)
        except Exception:
            logger.exception("looking up the document named in the question failed")
    return title, await _resolve_turn_scope(notebook_id, title, source_ids, excluded_source_ids)


_SUMMARY_REQUEST_TOKENS = (
    "tóm tắt", "tom tat", "summary", "summarize", "summarise",
    "tổng quan", "tong quan", "overview", "tổng hợp", "khái quát",
    "recap", "nội dung tài liệu", "nội dung của tài liệu",
)


def _without_accents(text: str) -> str:
    letters = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in letters if not unicodedata.combining(c))


# What stands next to a summary word when the whole document is meant. The words that belong
# together are kept together: "chi" is a limb, and "bài tiết" is excretion.
_ABOUT_THE_DOCUMENT = (
    *_SUMMARY_REQUEST_TOKENS,
    "tài liệu", "bài giảng", "bài học", "bài viết", "văn bản", "giáo trình", "nội dung", "kiến thức",
    "chi tiết", "đầy đủ", "toàn bộ", "toàn văn", "tất cả", "ngắn gọn", "súc tích", "dễ hiểu",
    "quan trọng", "trọng tâm", "dưới dạng", "gạch đầu dòng", "tiếng việt", "vui lòng", "làm ơn", "có thể",
    *"""
    file tệp bài chương sách cuốn slide slides ý điểm mục phần chính các những cả hết trong của về từ từng theo
    này đây đó là gì có được không một cách lại và bằng giúp hộ giùm dùm cho xin hãy với đi nhé nha ạ mình tôi em
    anh chị bạn
    a an the this that of in it to for me my i you can could please give write make detail detailed full whole
    entire all short brief briefly quick main key points content contents document paper book text chapter
    lecture english vietnamese
    """.split(),
)
_ABOUT_THE_DOCUMENT_RE = _any_of(_ABOUT_THE_DOCUMENT)
_ABOUT_THE_DOCUMENT_PLAIN_RE = _any_of(map(_without_accents, _ABOUT_THE_DOCUMENT))


def _is_summary_request(message: str, title: str) -> bool:
    """A summary of the whole document with this title is asked for (route to map-reduce).
    A message that names anything besides the document is a question about what is in it."""
    message = unicodedata.normalize("NFC", message or "").lower()
    if not any(tok in message for tok in _SUMMARY_REQUEST_TOKENS):
        return False
    # "Chapter 3" is a name of Y4_Chuong03_Tim.pdf, as in _resolve_document_hint.
    names = _names_in(title)
    rest = _DOCUMENT_NAME_RE.sub(lambda m: m[0] if m["more"] or not _names_in(m[0]) <= names else " ", message)
    typed_without_accents = _without_accents(rest) == rest
    rest = (_ABOUT_THE_DOCUMENT_PLAIN_RE if typed_without_accents else _ABOUT_THE_DOCUMENT_RE).sub(" ", rest)
    return _words_of(rest) <= _words_of(title)


def _words_of(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", _without_accents(text)))


def _summary_section_to_markdown(sec: dict) -> str:
    """Render one map-reduce span (heading + page range + summary + key points), or
    say which pages are missing."""
    ps, pe = sec.get("page_start"), sec.get("page_end")
    tag = ""
    if ps is not None:
        tag = f" (trang {ps}–{pe})" if pe and pe != ps else f" (trang {ps})"
    if sec.get("failed"):
        return (f"\n\n**{'Phần' if tag else 'Phần này của tài liệu'}{tag}:** chưa tóm tắt được, "
                'hãy bấm "Sinh lại câu trả lời" để thử lại.\n')
    heading = (sec.get("heading") or "Phần").strip()
    out = [f"\n## {heading}{tag}\n"]
    body_text = sec.get("summary")
    if isinstance(body_text, str) and body_text.strip():
        out.append(body_text.strip())
    for kp in (sec.get("key_points") or []):
        if isinstance(kp, str) and kp.strip():
            out.append(f"- {kp.strip().lstrip('-•* ').strip()}")
    return "\n".join(out)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _summary_stream(document_title: str) -> AsyncGenerator[str, None]:
    """A summary of the whole document, section by section, in the frames of an
    agent's chat_stream. The title waits for the first section: when there is none
    this raises, and nothing has been said that the agent's answer would follow."""
    from src.agentrag.generation.summary_service import SummaryService

    total = done = 0
    missing = ""  # what failed before the first section
    yield _sse("status", {"step": "summary", "message": "Đang tóm tắt toàn văn tài liệu…"})
    try:
        async with aclosing(SummaryService().iter_sections(document_title)) as sections:
            async for kind, payload in sections:
                if kind == "meta":
                    total = payload.get("total", 0)
                    yield _sse("status", {"step": "summary", "total": total, "done": 0,
                                          "message": f"Tóm tắt {total} phần…"})
                    continue
                md = _summary_section_to_markdown(payload)
                if kind == "failed" and not done:
                    missing += md
                    continue
                if not done:
                    md = f"# Tóm tắt chi tiết: {document_title}\n{missing}{md}"
                done += kind == "section"
                for i in range(0, len(md), 400):
                    yield _sse("token", {"text": md[i:i + 400]})
                yield _sse("status", {"step": "summary", "total": total, "done": done,
                                      "message": f"Đã tóm tắt {done}/{total} phần"})
        if not done:
            raise RuntimeError("no part of the document could be summarized")
    except Exception as exc:
        if not done:
            raise
        logger.exception("the summary broke off after %d of %d parts", done, total)
        yield _sse("error", {"message": f"{type(exc).__name__}: {str(exc)[:200]}"})
        return
    yield _sse("done", {
        "reasoning_path": "summary_mapreduce", "citations": [], "metadata": {"batches": total},
    })


def _summary_full_to_markdown(full: dict) -> str:
    """Render a SummaryService.generate_full() result — per-span sections with
    page ranges — into a long, structured Markdown summary."""
    sections = full["sections"]
    done = sum(not sec.get("failed") for sec in sections)
    count = f"{done}/{len(sections)}" if done < len(sections) else done
    return "\n".join([
        f"# Tóm tắt chi tiết: {full['title']}\n",
        f"*Tóm tắt toàn văn — {count} phần, theo trình tự trang.*\n",
        *map(_summary_section_to_markdown, sections),
    ]).strip()


# ── Notebook chat sessions ─────────────────────────────────────────────────────

notebook_router = APIRouter(prefix="/chat")


@notebook_router.get("/sessions")
async def list_sessions(notebook_id: str):
    chats = await ConversationStore().list_conversations_of("notebook_id", notebook_id)
    return [_conv_to_session(chat, messages) for chat, messages in chats]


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


async def _turn_domain_filter(picked: dict | None, question: str) -> dict | None:
    """The medical field a turn searches in: the one picked in the UI, else, with
    DOMAIN_FILTER_ENABLED, the router's guess.

    The guess is a hard filter. When the router is unsure it names several
    systems and all of them are searched; taking only the first hid the answer
    whenever that one was wrong. The pipeline flow does not guess: every search
    it makes is scored against the question anyway."""
    from src.agentrag.config import settings as _settings

    if picked:
        return picked
    if not _settings.DOMAIN_FILTER_ENABLED or _settings.AGENT_BACKEND == "pipeline":
        return None
    from src.agentrag.services.container import get_container

    try:
        route = await get_container().domain_router.classify(question)
    except Exception:
        logger.exception("domain_router.classify failed")
        return None
    guess = {"systems": route.systems, "specialties": route.specialties}
    return {field: values for field, values in guess.items() if values} or None


async def _save_question(store: ConversationStore, body: ExecuteChatRequest, history: list[dict]) -> None:
    """With the sources picked for it, if any: Regenerate reads the same ones."""
    await save_question(store, body.session_id, body.message, history,
                        {"source_ids": body.source_ids} if body.source_ids else None)


async def _record_chat_turn(request: Request, body: ExecuteChatRequest, result: dict, stored: dict | None) -> None:
    """S6 — record chat_turn event for the activity feed (best-effort)"""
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
                "message_id": stored.get("message_id") if isinstance(stored, dict) else None,
                "tokens_in": timings.get("tokens_in"),
                "tokens_out": timings.get("tokens_out"),
                "latency_ms": timings.get("total"),
                "reasoning_path": result.get("reasoning_path"),
            },
        )
    except Exception:
        logger.exception("recording the chat turn failed")


async def agent_answer(**turn) -> dict:
    """agent.chat(), where a turn without an answer is a 503: nothing is stored that the
    reader would take for one, and the question can be asked again."""
    try:
        result = await get_agent_service().chat(**turn)
    except Exception as exc:
        logger.exception("agent.chat failed")
        raise HTTPException(503, str(exc)[:300] or type(exc).__name__) from None
    if result.get("reasoning_path") in ("error", "timeout") or not (result.get("answer") or "").strip():
        raise HTTPException(503, result.get("answer") or NO_ANSWER_MESSAGE)
    return result


@notebook_router.post("/execute")
async def execute_chat(body: ExecuteChatRequest, request: Request):
    import logging
    _log = logging.getLogger(__name__)
    store = ConversationStore()
    conv = await store.get_conversation(body.session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title, turn_scope = await _turn_documents(
        notebook_id, body.message, body.source_ids, body.excluded_source_ids)

    history: list[dict] = []
    try:
        history = await load_history(store, body.session_id)
    except Exception:
        _log.exception("execute_chat: list_messages(history) failed")

    try:
        await _save_question(store, body, history)
    except Exception:
        _log.exception("execute_chat: append_message(user) failed")

    effective_domain_filter = await _turn_domain_filter(body.domain_filter, body.message)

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

    set_document_scope(turn_scope)

    result = await agent_answer(
        question=body.message,
        document_title=document_title,
        chat_history=history,
        conversation_id=body.session_id,
        domain_filter=effective_domain_filter,
        verbosity=forced_verbosity,
        model_override=_picked_model(body.model_override),
    )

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
    await record_turn_memory(body.session_id, body.message, result.get("answer", ""), appended)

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
    await attach_follow_ups(body.session_id, appended, follow_ups)

    await _record_chat_turn(request, body, result, appended)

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
        fallback = [_msg_to_chat({
            "role": "user", "content": body.message,
            "message_id": f"local-user-{body.session_id}",
        })]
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
    """Answer the user message behind an assistant turn again. The new answer
    replaces that turn and all later ones, which were built on it. Until there is
    a new answer nothing is deleted; without one the reply is a 503."""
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

    # The sources picked for the question itself are still what it is about.
    asked_about = (msgs[user_idx].get("extra_metadata") or {}).get("source_ids")
    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title, turn_scope = await _turn_documents(
        notebook_id, user_question, body.source_ids or asked_about, body.excluded_source_ids)

    # (Summary-intent multi-doc routing is handled in the SummaryService block below.)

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

    set_document_scope(turn_scope)

    result: dict | None = None
    picture = (msgs[user_idx].get("extra_metadata") or {}).get("attached_image_url")
    if picture:
        result = await _look_again(body.session_id, msgs[user_idx])

    # Whole-doc summary → map-reduce over the ENTIRE doc (covers 100% of pages,
    # not top-K), same routing as execute_chat_stream. Single-doc only.
    _summary_doc = document_title or await _single_scope_title(turn_scope)
    if result is None and _summary_doc and _is_summary_request(user_question, _summary_doc):
        try:
            from src.agentrag.generation.summary_service import SummaryService

            _full = await SummaryService().generate_full(_summary_doc)
            if not _full["sections"]:
                raise RuntimeError("no part of the document could be summarized")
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
        effective_domain_filter = await _turn_domain_filter(body.domain_filter, user_question)
        result = await agent_answer(
            question=user_question,
            document_title=document_title,
            chat_history=history,
            conversation_id=body.session_id,
            domain_filter=effective_domain_filter,
            verbosity=forced_verbosity,
            model_override=_picked_model(body.model_override),
        )

    appended = await store.append_message(
        body.session_id,
        role="assistant",
        content=result["answer"],
        citations=result.get("citations", []),
        tool_trace=result.get("tool_trace", []),
        timings_ms=result.get("timings_ms", {}),
        extra_metadata={
            "reasoning_path": result.get("reasoning_path"),
            "plan_subqueries": result.get("plan_subqueries") or [],
            "sql_query": result.get("sql_query"),
            **({"attached_image_url": picture} if picture else {}),
            "regenerated": True,
            "langfuse_trace_id": result.get("langfuse_trace_id"),
        },
    )
    for stale in msgs[target_idx:]:
        await store.delete_message(body.session_id, stale["message_id"])
    await forget_turns_since(body.session_id, msgs[user_idx])
    if result.get("reasoning_path") not in ("summary_mapreduce", "vision_chat"):  # as when they were asked
        await record_turn_memory(body.session_id, user_question, result["answer"], appended)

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
    await attach_follow_ups(body.session_id, appended, follow_ups)

    try:
        msgs = await store.list_messages(body.session_id, limit=1000)
        return ExecuteChatResponse(
            session_id=body.session_id,
            messages=[_msg_to_chat(m) for m in msgs],
        ).model_dump()
    except Exception:
        _log.exception("regenerate: final list_messages failed")
        raise HTTPException(500, "Regenerate succeeded but final read failed")


@notebook_router.post("/execute-stream")
async def execute_chat_stream(body: ExecuteChatRequest, request: Request):
    """SSE variant of /chat/execute: `status` and `token` events, then `done` or
    `error`. A summary of a single document is written from all of it, section by
    section; everything else is answered by the agent."""
    import logging
    _log = logging.getLogger(__name__)

    store = ConversationStore()
    conv = await store.get_conversation(body.session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    notebook_id = (conv.get("extra_metadata") or {}).get("notebook_id")
    document_title, turn_scope = await _turn_documents(
        notebook_id, body.message, body.source_ids, body.excluded_source_ids)
    _summary_title = document_title or await _single_scope_title(turn_scope)

    history: list[dict] = []
    try:
        history = await load_history(store, body.session_id)
    except Exception:
        _log.exception("execute_chat_stream: list_messages(history) failed")
    try:
        await _save_question(store, body, history)
    except Exception:
        pass

    effective_domain_filter = await _turn_domain_filter(body.domain_filter, body.message)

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

    async def count(answer: dict, stored: dict) -> None:
        await _record_chat_turn(request, body, answer, stored)

    async def event_generator():
        try:
            # Whole-document summary → map-reduce over the ENTIRE doc (covers
            # 100% of pages, not top-K retrieval). Single-doc only; multi-doc
            # compare stays on the agent path below.
            # Scope first: the summary reads the document by title, and the
            # store applies the turn's id scope to that read.
            from src.agentrag.retrieval.context import set_document_scope as _set_scope
            _set_scope(turn_scope)
            if _summary_title and _is_summary_request(body.message, _summary_title):
                try:
                    async with aclosing(save_streamed_turn(
                        _summary_stream(_summary_title), store, body.session_id, body.message, remember=False,
                        on_saved=count,
                    )) as turn:
                        async for frame in turn:
                            yield frame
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
            frames = agent.chat_stream(
                question=body.message,
                document_title=document_title,
                chat_history=history,
                conversation_id=body.session_id,
                model_override=_picked_model(body.model_override),
                verbosity=forced_verbosity,
            )
            async with aclosing(save_streamed_turn(
                frames, store, body.session_id, body.message, suggest=True, on_saved=count
            )) as turn:
                async for frame in turn:
                    yield frame
        except Exception as exc:
            _log.exception("execute_chat_stream: error")
            yield _sse("error", {"detail": f"{type(exc).__name__}: {str(exc)[:200]}"})

    return stream_response(event_generator())


# ── Source-based chat (streaming) ─────────────────────────────────────────────

source_router = APIRouter()


async def _source_document(source_id: str) -> Document:
    """The document a chat is about. Its id may come as `source:<uuid>`;
    conversations are stored and found under the plain one."""
    async with AsyncSessionLocal() as session:
        doc = await session.get(Document, _parse_source_uuid(source_id))
    if doc is None:
        raise HTTPException(404, "Source not found")
    return doc


@source_router.post("/sources/{source_id}/chat/sessions")
async def create_source_session(source_id: str, body: CreateSourceChatSessionRequest, request: Request):
    store = ConversationStore()
    doc = await _source_document(source_id)
    identity = get_identity(request)
    conv = await store.create_conversation(
        title=body.title or doc.title,
        user_id=identity.user_id if identity else None,
        extra_metadata={
            "source_id": str(doc.id),
            "document_title": doc.title,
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
    doc = await _source_document(source_id)
    chats = await ConversationStore().list_conversations_of("source_id", str(doc.id))
    return [_conv_to_session(chat, messages) for chat, messages in chats]


@source_router.get("/sources/{source_id}/chat/sessions/{session_id}")
async def get_source_session(source_id: str, session_id: str):
    await _source_document(source_id)
    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")
    msgs = await store.list_messages(session_id, limit=1000)
    return ChatSessionWithMessagesResponse(
        id=session_id,
        notebook_id="",
        title=conv.get("title"),
        model_override=offered_pick((conv.get("extra_metadata") or {}).get("model_override")),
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
        model_override=offered_pick((conv.get("extra_metadata") or {}).get("model_override")),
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
    doc = await _source_document(source_id)
    store = ConversationStore()
    conv = await store.get_conversation(session_id)
    if not conv:
        raise HTTPException(404, "Session not found")

    meta = conv.get("extra_metadata") or {}

    history = await load_history(store, session_id)
    await save_question(store, session_id, body.message, history)

    admin = is_admin(request)

    # The document this session chats with, by id: titles are not unique and change.
    scope_doc = meta.get("source_id") or doc.id

    async def event_stream():
        from src.agentrag.retrieval.context import set_document_scope

        try:
            set_document_scope([str(uuid.UUID(str(scope_doc)))])
        except (TypeError, ValueError):
            set_document_scope([])
        yield json.dumps({"type": "user", "content": body.message}) + "\n"
        try:
            answer, citations, highlights, tool_trace = await _direct_rag(
                question=question_in_full(body.message, history),
                history=history,
                model=_picked_model(body.model_override),
                verbosity=body.verbosity,
            )
        except Exception as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
            return

        # _direct_rag bypasses the graph's ground node, which is where
        # citations get their source_id; without it [n] could not open anything.
        from src.agentrag.agent.service import _attach_source_ids

        await _attach_source_ids(citations)
        # Saved before it is shown: a reader who leaves meanwhile finds it later.
        appended = None
        try:
            appended = await store.append_message(
                session_id,
                role="assistant",
                content=answer,
                citations=citations,
                tool_trace=tool_trace,
            )
        except Exception:  # for example: the chat was deleted in another tab
            logger.exception("source chat: saving the answer failed for %s", session_id)

        # Stream answer word-by-word so the UI sees streaming
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else word + " "
            yield json.dumps({"type": "ai", "content": chunk}) + "\n"
            await asyncio.sleep(0)  # yield control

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
                "source_id": str(doc.id),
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
        await attach_follow_ups(session_id, appended, follow_ups)
        await record_turn_memory(session_id, body.message, answer, appended)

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

    return stream_response(event_stream(), media_type="text/plain")


# Cache identical (question, document) answers for 5 minutes — page reloads
# from the UI fire the same chat call repeatedly while the user is reading.
_DIRECT_RAG_CACHE: TTLCache[str, tuple] = TTLCache(maxsize=512, ttl=300)


def _direct_rag_cache_key(
    question: str, history: list[dict], model: str | None = None, verbosity: str | None = None
) -> str | None:
    """None: not to be kept, because nobody could tell when it is out of date."""
    version = get_corpus_version()
    if version is None:
        return None
    h = hashlib.sha256(f"{version}|".encode("utf-8"))
    h.update((question or "").strip().lower().encode("utf-8"))
    h.update(b"|")
    from src.agentrag.retrieval.context import get_document_scope

    h.update(json.dumps(get_document_scope()).encode("utf-8"))
    h.update(b"|")
    h.update(f"{model or ''}|{verbosity or ''}".encode("utf-8"))
    h.update(b"|")
    # Include last 2 turns so multi-turn refinements still work
    for m in (history or [])[-2:]:
        h.update((m.get("role", "") + ":" + (m.get("content") or "")).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


async def _direct_rag(
    question: str,
    history: list[dict],
    model: str | None = None,
    verbosity: str | None = None,
) -> tuple[str, list[dict], list[str], list[dict]]:
    """Answer from the turn's document scope: (answer, citations, highlights, tool_trace).

    Cached for identical questions until a document changes, and bounded by
    AGENT_TOTAL_TIMEOUT_S, like notebook chat. Raises with a message for the user when there is no answer;
    a failure is never cached."""
    from src.agentrag.agent.service import BUSY_MESSAGE

    cache_key = _direct_rag_cache_key(question, history, model, verbosity)
    cached = _DIRECT_RAG_CACHE.get(cache_key) if cache_key else None
    if cached is not None:
        return cached
    try:
        async with asyncio.timeout(settings.AGENT_TOTAL_TIMEOUT_S):
            payload = await _answer_from_document(question, history, model, verbosity)
    except TimeoutError:
        raise TimeoutError(BUSY_MESSAGE) from None
    if not payload[0].strip():
        raise RuntimeError(NO_ANSWER_MESSAGE)
    if cache_key:
        _DIRECT_RAG_CACHE[cache_key] = payload
    return payload


async def _answer_from_document(
    question: str,
    history: list[dict],
    model: str | None,
    verbosity: str | None = None,
) -> tuple[str, list[dict], list[str], list[dict]]:
    """Retrieve, then answer with a single LLM call. `hybrid_kg` retrieval lets
    StructMem entries enrich the context."""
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
    # for a thorough multi-section answer instead of a terse reply. A length
    # picked in the UI wins over the words of the question.
    q_low = (question or "").lower()
    detailed = verbosity == "detailed" if verbosity else any(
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
        rerank=settings.RETRIEVAL_RERANK_ENABLED,
    )
    hits = result.get("results", [])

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
            "tool_input": {"query": question},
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


async def _answer_about_image(question: str, image: bytes, mime_type: str) -> str:
    from src.agentrag.services.container import get_container

    system_prompt = (
        "Bạn là trợ lý y khoa. Trả lời câu hỏi của người dùng dựa vào hình "
        "ảnh được đính kèm. Sử dụng **bold** cho thuật ngữ y khoa, "
        "$...$ cho công thức nếu cần."
    )
    text, _lat = await get_container().llm.vision_response(
        system_prompt=system_prompt,
        text_prompt=question,
        image_bytes=image,
        mime_type=mime_type,
        task="answer",
    )
    return (text or "").strip()


async def _look_again(session_id: str, question: dict) -> dict:
    """A new answer to a stored question that had a picture attached, or a 503."""
    meta = question["extra_metadata"]
    try:
        image = (chat_upload_dir(session_id) / Path(meta["attached_image_url"]).name).read_bytes()
    except OSError:
        raise HTTPException(503, "Không còn ảnh của câu hỏi này, hãy đính kèm lại ảnh để hỏi.") from None
    try:
        answer = await _answer_about_image(question["content"], image, meta.get("attached_image_mime") or "image/jpeg")
    except Exception as exc:
        logger.exception("regenerate: vision call failed")
        raise HTTPException(503, str(exc)[:300] or type(exc).__name__) from None
    if not answer:
        raise HTTPException(503, NO_ANSWER_MESSAGE)
    return {"answer": answer, "reasoning_path": "vision_chat"}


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
    import logging, uuid as _uuid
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
    rel_url = f"/images/{CHAT_UPLOADS}/{session_id}/{fname}"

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
        answer_text = await _answer_about_image(user_content, raw, image.content_type)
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
async def submit_chat_feedback(body: ChatFeedback, request: Request):
    """Upsert thumbs-up/down on an assistant turn. Used later for prompt
    tuning / preference-pair datasets."""
    from src.agentrag.adapter.auth import get_identity
    from src.agentrag.adapter.db import AdapterChatFeedback

    identity = get_identity(request)
    user_id = identity.user_id if identity else "anonymous"

    async with AsyncSessionLocal() as session:
        # Upsert: find existing row for (user, turn) → update; else insert.
        existing = (
            await session.execute(
                select(AdapterChatFeedback).where(
                    AdapterChatFeedback.user_id == user_id,
                    AdapterChatFeedback.turn_id == body.turn_id,
                )
            )
        ).scalar_one_or_none()
        if existing:
            existing.rating = body.rating
            if "comment" in body.model_fields_set:
                existing.comment = body.comment or None
        else:
            session.add(AdapterChatFeedback(
                user_id=user_id,
                conversation_id=body.session_id,
                turn_id=body.turn_id,
                rating=body.rating,
                comment=body.comment or None,
                question=body.question,
                answer=body.answer,
                reasoning_path=body.reasoning_path,
            ))
        await session.commit()
    # Mirror the rating to Langfuse as a score on the turn's trace (best-effort).
    try:
        from src.agentrag.config import settings as _settings

        if _settings.LANGFUSE_ENABLED:
            import uuid as _uuid

            from src.agentrag.common.langfuse_client import score_trace
            from src.agentrag.database.models import ChatMessage as _MessageRow

            async with AsyncSessionLocal() as s2:
                msg = await s2.get(_MessageRow, _uuid.UUID(body.turn_id))
            trace_id = (msg.extra_metadata or {}).get("langfuse_trace_id") if msg else None
            score_trace(trace_id, name="user_feedback", value=float(body.rating), comment=body.comment)
    except Exception:
        logger.warning("could not send the rating of turn %s to Langfuse", body.turn_id, exc_info=True)
    # Emit activity event so feedback shows up in user's activity feed.
    try:
        from src.agentrag.observability.activity import record_event
        await record_event(
            user_id=user_id if user_id != "anonymous" else None,
            event_type="chat_feedback",
            target_kind="chat_turn",
            target_id=body.turn_id,
            payload={
                "rating": body.rating,
                "session_id": body.session_id,
                "reasoning_path": body.reasoning_path,
            },
        )
    except Exception:
        pass
    return {"ok": True, "rating": body.rating}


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
