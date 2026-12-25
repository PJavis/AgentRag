"""Shared chat-turn plumbing for every chat entry point.

There are four places that run a chat turn: the root `/chat` and `/chat/stream`
routes in main.py, and the adapter's notebook (`/chat/execute`,
`/chat/execute/stream`, `/regenerate`) and source-chat routes. They had drifted:

- only the root routes enqueued the `chat_memory` job, so with
  CHAT_STRUCTMEM_ENABLED the UI (which talks only to the adapter) never wrote
  chat memory at all;
- the history window was CHAT_HISTORY_WINDOW on the root routes, a hard-coded
  20 on notebook chat and 10 on source chat;
- the follow-up persistence block was copy-pasted twice.

Regenerate forgets what was remembered from the question on, and then records
the new answer like any other: otherwise the next question would be answered
with facts of an answer that is gone.

The chat in the terminal (cli/chat.py) takes its history from here as well.

Each helper here is the one place that behaviour lives. They are best-effort
where a failure must not cost the user an answer they already received.
"""
from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from typing import Any

import anyio

from src.agentrag.common.thinking import clean_thinking_content
from src.agentrag.config import settings

logger = logging.getLogger(__name__)


async def load_history(store: Any, conversation_id: str) -> list[dict]:
    """The prior turns the agent sees: the last CHAT_HISTORY_WINDOW messages."""
    return await store.list_messages(
        conversation_id, limit=settings.CHAT_HISTORY_WINDOW
    )


async def save_question(
    store: Any,
    conversation_id: str,
    question: str,
    history: list[dict],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Store what was asked, before it is answered. A question that is asked again
    because its answer failed still stands at the end of `history`: once is enough."""
    last = history[-1] if history else {}
    if (last.get("role"), last.get("content"), last.get("extra_metadata") or {}) != ("user", question, metadata or {}):
        await store.append_message(conversation_id, role="user", content=question, extra_metadata=metadata)


async def record_turn_memory(
    conversation_id: str,
    question: str,
    answer: str,
    stored: dict | None,
) -> bool:
    """Enqueue the `chat_memory` job for a finished turn. `stored` is what
    append_message() returned for the answer.

    Returns True only when a job was actually enqueued. An empty answer is not
    memory, nor is one that could not be stored. Enqueue errors are logged, never
    raised: the answer has already been produced and persisted by the time this runs.
    """
    if not settings.CHAT_STRUCTMEM_ENABLED or not stored:
        return False
    if not (answer or "").strip() or not (question or "").strip():
        return False
    try:
        from src.agentrag.worker.pool import get_pool

        await get_pool().enqueue_job(
            "chat_memory",
            conversation_id=conversation_id,
            user_message=question,
            assistant_message=answer,
            turn_id=stored["message_id"],
            turn_timestamp=stored["created_at"],
        )
        return True
    except Exception:
        logger.exception("record_turn_memory: enqueue chat_memory failed for %s", conversation_id)
        return False


async def forget_turns_since(conversation_id: str, question: dict) -> None:
    """The answer to this stored question and all that came later were replaced:
    remove them from the chat memory. Best effort, the new answer is stored already."""
    if not settings.CHAT_STRUCTMEM_ENABLED:
        return
    try:
        from src.agentrag.chat.structmem import chat_memory_service

        await chat_memory_service().forget_since(conversation_id, question["created_at"])
    except Exception:
        logger.exception("forget_turns_since: a replaced answer of %s is still remembered", conversation_id)


def read_frame(frame: str) -> tuple[str, dict[str, Any]]:
    """Event name and data of one SSE frame from an agent's chat_stream."""
    head, _, body = frame.partition("\ndata: ")
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    return head.removeprefix("event: "), data if isinstance(data, dict) else {}


async def save_streamed_turn(
    frames: AsyncGenerator[str, None],
    store: Any,
    conversation_id: str,
    question: str,
    *,
    metadata: dict[str, Any] | None = None,
    suggest: bool = False,
    remember: bool = True,
    on_saved: Callable[[dict[str, Any], dict[str, Any]], Awaitable[None]] | None = None,
) -> AsyncGenerator[str, None]:
    """Pass an agent's chat_stream on to the reader and save the turn it carries.

    The answer is written before `done` goes out and before suggestions are asked
    for: a reader who leaves at that moment finds it on the next visit. When the
    stream breaks off, or the reader leaves in the middle (Stop, a closed tab), the
    text it got to is kept with the reasoning_path "interrupted", by which the web
    app knows it is not complete. It gets no memory and no suggestions.

    `remember=False` is for the summary of a whole document: the chat memory would
    only repeat what the search index holds already. `on_saved` gets the `done` data and
    the stored message of a complete answer.
    """

    async def save(answer: str, done: dict[str, Any]) -> dict | None:
        try:
            # Leaving cancels the request, and every `await` in it again and again.
            with anyio.CancelScope(shield=True):
                return await store.append_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=answer,
                    citations=done.get("citations") or [],
                    tool_trace=done.get("tool_trace") or [],
                    timings_ms=done.get("timings_ms") or {},
                    extra_metadata={
                        **(metadata or {}),
                        **(done.get("metadata") or {}),
                        "reasoning_path": done.get("reasoning_path") or "semantic",
                        "langfuse_trace_id": done.get("langfuse_trace_id"),
                    },
                )
        except Exception:
            logger.exception("save_streamed_turn: saving the answer failed for %s", conversation_id)
            return None

    async def save_unfinished() -> None:
        text = clean_thinking_content("".join(said))
        said.clear()
        if text:
            await save(text, {"reasoning_path": "interrupted"})

    said: list[str] = []  # sent and not saved yet
    answer = ""
    saved: dict | None = None
    done: dict[str, Any] = {}
    async with aclosing(frames):
        try:
            async for frame in frames:
                event, data = read_frame(frame)
                if event == "token":
                    said.append(str(data.get("text") or ""))
                elif event == "done":
                    # `answer` is the final text; the tokens were a draft of it.
                    done, answer = data, data.get("answer") or "".join(said)
                    said.clear()
                    if answer:
                        saved = await save(answer, done)
                        if saved and on_saved:
                            with anyio.CancelScope(shield=True):
                                await on_saved(done, saved)
                elif event == "error":
                    await save_unfinished()
                yield frame
        finally:
            await save_unfinished()
    if not answer:
        return
    if suggest:
        await attach_follow_ups(
            conversation_id, saved, await _suggest(question, answer, done.get("citations") or [])
        )
    if remember:
        await record_turn_memory(conversation_id, question, answer, saved)


async def _suggest(question: str, answer: str, citations: list[dict[str, Any]]) -> list[str]:
    from src.agentrag.agent.followups import generate_followups
    from src.agentrag.services.container import get_container

    try:
        return await generate_followups(
            question=question, answer=answer, citations=citations, llm_gateway=get_container().llm
        )
    except Exception:
        logger.exception("save_streamed_turn: generate_followups failed")
        return []


async def attach_follow_ups(
    conversation_id: str,
    appended: dict | None,
    follow_ups: list[str],
) -> bool:
    """Persist follow-up chips onto an already-appended assistant message.
    True when the row was updated."""
    if not follow_ups or not isinstance(appended, dict):
        return False
    message_id = appended.get("message_id")
    if not message_id:
        return False
    try:
        from src.agentrag.database import AsyncSessionLocal
        from src.agentrag.database.models import ChatMessage

        async with AsyncSessionLocal() as session:
            row = await session.get(ChatMessage, uuid.UUID(str(message_id)))
            if row is None:
                return False
            meta = dict(row.extra_metadata or {})
            meta["follow_ups"] = follow_ups
            row.extra_metadata = meta
            await session.commit()
    except Exception:
        logger.exception("attach_follow_ups: persist failed for %s", conversation_id)
        return False
    return True

