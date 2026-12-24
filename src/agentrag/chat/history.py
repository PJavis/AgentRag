from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import delete, func, select

from src.agentrag.config import settings
from src.agentrag.database import AsyncSessionLocal
from src.agentrag.database.models import ChatMessage, Conversation, EventLog

logger = logging.getLogger(__name__)


#: Below IMAGE_STORAGE_DIR, next to the picture folders of the documents.
CHAT_UPLOADS = "chat-uploads"


def chat_upload_dir(conversation_id: str) -> Path:
    """Where the images attached to one chat are kept."""
    return Path(settings.IMAGE_STORAGE_DIR) / CHAT_UPLOADS / conversation_id


class ConversationStore:
    def __init__(self):
        self._redis: Redis | None = None
        if settings.REDIS_URL:
            self._redis = Redis.from_url(settings.REDIS_URL, decode_responses=True)

    @staticmethod
    def _messages_cache_key(conversation_id: str) -> str:
        return f"agentrag:conversation:{conversation_id}:messages:v1"

    async def _read_messages_cache(self, conversation_id: str) -> list[dict[str, Any]] | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(self._messages_cache_key(conversation_id))
        except RedisError:
            self._redis = None
            return None
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except Exception:
            return None
        if not isinstance(payload, list):
            return None
        return payload

    async def _write_messages_cache(self, conversation_id: str, messages: list[dict[str, Any]]) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.set(
                self._messages_cache_key(conversation_id),
                json.dumps(messages, ensure_ascii=False),
                ex=settings.CHAT_REDIS_TTL_SECONDS,
            )
        except RedisError:
            self._redis = None

    async def _delete_messages_cache(self, conversation_id: str) -> None:
        if self._redis is None:
            return
        try:
            await self._redis.delete(self._messages_cache_key(conversation_id))
        except RedisError:
            self._redis = None

    async def create_conversation(
        self,
        title: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
        user_id: str | uuid.UUID | None = None,
    ) -> dict[str, Any]:
        uid: uuid.UUID | None = None
        if user_id and user_id != "anonymous":
            try:
                uid = uuid.UUID(str(user_id))
            except (ValueError, TypeError):
                uid = None
        async with AsyncSessionLocal() as session:
            conversation = Conversation(
                title=title,
                user_id=uid,
                extra_metadata=extra_metadata,
            )
            session.add(conversation)
            await session.commit()
            await session.refresh(conversation)
            return {
                "conversation_id": str(conversation.id),
                "title": conversation.title,
                "user_id": str(conversation.user_id) if conversation.user_id else None,
                "extra_metadata": conversation.extra_metadata or {},
                "created_at": conversation.created_at.isoformat() if conversation.created_at else None,
                "updated_at": conversation.updated_at.isoformat() if conversation.updated_at else "",
            }

    async def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        try:
            conversation_uuid = uuid.UUID(conversation_id)
        except ValueError:
            return None
        async with AsyncSessionLocal() as session:
            conversation = await session.get(Conversation, conversation_uuid)
            return self._conversation(conversation) if conversation else None

    @staticmethod
    def _conversation(row: Conversation) -> dict[str, Any]:
        return {
            "conversation_id": str(row.id),
            "title": row.title,
            "extra_metadata": row.extra_metadata or {},
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else "",
        }

    async def update_conversation(
        self,
        conversation_id: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Rename a conversation and/or merge keys into its metadata. None when
        it does not exist."""
        try:
            conversation_uuid = uuid.UUID(conversation_id)
        except ValueError:
            return None
        async with AsyncSessionLocal() as session:
            conversation = await session.get(Conversation, conversation_uuid)
            if conversation is None:
                return None
            if title is not None:
                conversation.title = title
            if metadata:
                conversation.extra_metadata = {**(conversation.extra_metadata or {}), **metadata}
            await session.commit()
        return await self.get_conversation(conversation_id)

    async def get_or_create_conversation(
        self,
        conversation_id: str | None,
        title: str | None = None,
    ) -> dict[str, Any]:
        if not conversation_id:
            return await self.create_conversation(title=title)
        conversation = await self.get_conversation(conversation_id)
        if conversation is None:
            return await self.create_conversation(title=title)
        return conversation

    async def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        timings_ms: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with AsyncSessionLocal() as session:
            message = ChatMessage(
                conversation_id=uuid.UUID(conversation_id),
                role=role,
                content=content,
                citations=citations,
                tool_trace=tool_trace,
                timings_ms=timings_ms,
                extra_metadata=extra_metadata,
            )
            session.add(message)
            await session.commit()
            await session.refresh(message)

        await self._delete_messages_cache(conversation_id)
        return {
            "message_id": str(message.id),
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": citations or [],
            "created_at": message.created_at.isoformat() if message.created_at else None,
        }

    async def list_messages(
        self,
        conversation_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        try:
            conversation_uuid = uuid.UUID(conversation_id)
        except ValueError:
            return []

        cached = await self._read_messages_cache(conversation_id)
        if cached is not None:
            return cached[-limit:]

        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(ChatMessage)
                .where(ChatMessage.conversation_id == conversation_uuid)
                .order_by(ChatMessage.created_at.asc())
            )
            messages = result.scalars().all()

        payload = [
            {
                "message_id": str(item.id),
                "conversation_id": conversation_id,
                "role": item.role,
                "content": item.content,
                "citations": item.citations or [],
                "tool_trace": item.tool_trace or [],
                "timings_ms": item.timings_ms or {},
                "extra_metadata": item.extra_metadata or {},
                "created_at": item.created_at.isoformat() if item.created_at else None,
            }
            for item in messages
        ]
        await self._write_messages_cache(conversation_id, payload)
        return payload[-limit:]

    async def delete_message(self, conversation_id: str, message_id: str) -> bool:
        """Delete a single chat message by id. Used by regenerate flow to
        drop the stale assistant turn before re-running the agent."""
        try:
            conversation_uuid = uuid.UUID(conversation_id)
            message_uuid = uuid.UUID(message_id)
        except ValueError:
            return False
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                delete(ChatMessage).where(
                    ChatMessage.id == message_uuid,
                    ChatMessage.conversation_id == conversation_uuid,
                )
            )
            await session.commit()
            ok = (result.rowcount or 0) > 0
        await self._delete_messages_cache(conversation_id)
        return ok

    async def delete_conversation(self, conversation_id: str) -> bool:
        try:
            conversation_uuid = uuid.UUID(conversation_id)
        except ValueError:
            return False
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Conversation).where(Conversation.id == conversation_uuid)
            )
            conversation = result.scalar_one_or_none()
            if conversation is None:
                return False
            await session.execute(
                delete(ChatMessage).where(ChatMessage.conversation_id == conversation_uuid)
            )
            # The activity feed keeps the turn, not what was asked.
            events = await session.execute(
                select(EventLog).where(
                    EventLog.target_kind == "conversation",
                    EventLog.target_id == conversation_uuid,
                )
            )
            for event in events.scalars():
                event.payload = {k: v for k, v in (event.payload or {}).items() if k != "message"}
            await session.delete(conversation)
            await session.commit()
        await self.purge_artifacts([str(conversation_uuid)])
        return True

    async def purge_artifacts(self, conversation_ids: list[str]) -> None:
        """Delete what chats leave outside Postgres: cached messages, the facts
        extracted from them (Elasticsearch) and attached images. Best effort;
        call it after the rows are gone."""
        if not conversation_ids:
            return
        for conversation_id in conversation_ids:
            await self._delete_messages_cache(conversation_id)
            shutil.rmtree(chat_upload_dir(conversation_id), ignore_errors=True)
        try:
            from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

            client = ElasticsearchStore().client
            # Entries written in the last second are not searchable yet, and
            # delete_by_query only sees what is.
            await client.indices.refresh(index=settings.CHAT_MEMORY_INDEX, ignore_unavailable=True)
            await client.delete_by_query(
                index=settings.CHAT_MEMORY_INDEX,
                body={"query": {"terms": {"conversation_id": conversation_ids}}},
                conflicts="proceed", refresh=True, ignore_unavailable=True,
            )
        except Exception as exc:  # noqa: BLE001 — the chat itself is already deleted
            logger.warning("chat memory purge failed for %s: %s", conversation_ids, exc)

    async def list_conversations(self, limit: int = 20) -> list[dict[str, Any]]:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Conversation)
                .order_by(Conversation.created_at.desc())
                .limit(limit)
            )
            return [self._conversation(row) for row in result.scalars()]

    async def list_conversations_of(self, key: str, value: str) -> list[tuple[dict[str, Any], int]]:
        """Every conversation whose metadata has this notebook_id or source_id,
        newest first, with its number of messages."""
        messages = (
            select(func.count()).where(ChatMessage.conversation_id == Conversation.id).scalar_subquery()
        )
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Conversation, messages)
                .where(Conversation.extra_metadata[key].as_string() == value)
                .order_by(Conversation.created_at.desc())
            )
            return [(self._conversation(row), count) for row, count in result]
