"""Full user-data wipe (P4 right-to-delete). Postgres is authoritative; the ES and
file purges are best-effort so a search-layer hiccup can't half-delete PG. What
Elasticsearch still holds then is logged, with the script that removes it.

Notebooks and notes have no owner column: they are shared between users and stay."""
from __future__ import annotations

import logging
import uuid

from sqlalchemy import delete, func, select

from src.agentrag.adapter.auth_service import ACCOUNT_DELETED
from src.agentrag.adapter.db import AdapterChatFeedback
from src.agentrag.chat.history import ConversationStore
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import (
    ChatMessage,
    Conversation,
    Document,
    EventLog,
    Segment,
    User,
)

logger = logging.getLogger(__name__)


async def delete_user_data(user_id: str) -> dict[str, int]:
    """Erase ALL data owned by user_id across Postgres (authoritative), then best-effort
    ES + file purge (originals, extracted and attached images). Only ever touches
    rows matching this user_id."""
    counts = {"documents": 0, "segments": 0, "conversations": 0,
              "messages": 0, "feedback": 0, "events": 0}
    from src.agentrag.services.document_service import (
        delete_documents_in_session,
        delete_original,
        purge_document_artifacts,
    )

    async with AsyncSessionLocal() as s:
        docs = (await s.execute(select(Document).where(Document.user_id == user_id))).scalars().all()
        counts["documents"] = len(docs)
        counts["segments"] = await s.scalar(
            select(func.count()).select_from(Segment).where(Segment.document_id.in_([d.id for d in docs])))
        refs = await delete_documents_in_session(s, docs)

        conv_ids = (
            await s.execute(select(Conversation.id).where(Conversation.user_id == user_id))
        ).scalars().all()
        if conv_ids:
            m = await s.execute(delete(ChatMessage).where(ChatMessage.conversation_id.in_(conv_ids)))
            counts["messages"] += m.rowcount or 0
        c = await s.execute(delete(Conversation).where(Conversation.user_id == user_id))
        counts["conversations"] += c.rowcount or 0

        f = await s.execute(delete(AdapterChatFeedback).where(AdapterChatFeedback.user_id == str(user_id)))
        counts["feedback"] += f.rowcount or 0
        e = await s.execute(delete(EventLog).where(EventLog.user_id == user_id))
        counts["events"] += e.rowcount or 0

        await s.execute(delete(User).where(User.id == user_id))
        # Tokens outlive the row. This marker (an id, no personal data) makes
        # auth refuse them instead of recreating the account.
        s.add(EventLog(event_type=ACCOUNT_DELETED, target_kind="user",
                       target_id=uuid.UUID(str(user_id)), payload={}))
        await s.commit()

    # Best-effort search/file purge — Postgres is already committed above.
    await purge_document_artifacts(refs)
    for ref in refs:
        delete_original(ref.document_id)
    await ConversationStore().purge_artifacts([str(c) for c in conv_ids])

    logger.info("account wipe user=%s counts=%s", user_id, counts)
    return counts
