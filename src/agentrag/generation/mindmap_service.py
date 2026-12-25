"""MindmapService: generate a Mermaid mindmap from document chunks via LLM."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.agentrag.common.corpus_version import get_corpus_version
from src.agentrag.common.redis_options import REDIS_OPTIONS
from src.agentrag.config import settings
from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
from src.agentrag.services.llm_gateway import LLMGateway

logger = logging.getLogger(__name__)

_MINDMAP_SYSTEM = """\
You are an educational content organizer. Given document chunks, extract a hierarchical concept map.

Rules:
- Central node: document title (wrap in (( )) in Mermaid)
- Max depth as specified
- Use the document's original language (Vietnamese if Vietnamese source)
- Nodes should be short concept names, not full sentences
- Mermaid mindmap format:
  mindmap
    root((Title))
      Branch
        Leaf

Return valid JSON with exactly these keys:
{
  "mermaid": "<the complete mermaid mindmap string>",
  "concepts": [{"name": "<concept>", "parent": "<parent name or null>", "level": <1|2|3>}]
}
Return ONLY the JSON object, no markdown fences.
"""

_CACHE_PREFIX = "agentrag:mindmap:v2:"
_CACHE_TTL_SECONDS = 86400  # 24h


class MindmapService:
    """Valkey-backed cache survives restarts and is shared across workers."""

    _valkey: Redis | None = None

    def __init__(self) -> None:
        self._es = ElasticsearchStore()
        self._llm = LLMGateway()

    @classmethod
    def _client(cls) -> Redis | None:
        if cls._valkey is None and settings.REDIS_URL:
            cls._valkey = Redis.from_url(settings.REDIS_URL, **REDIS_OPTIONS)
        return cls._valkey

    @staticmethod
    def _cache_key(document_title: str, focus_topic: str | None, max_depth: int) -> str | None:
        """None: not to be kept, because nobody could tell when it is out of date."""
        version = get_corpus_version()
        if version is None:
            return None
        raw = f"{version}|{document_title}|{focus_topic or ''}|{max_depth}".encode("utf-8")
        return _CACHE_PREFIX + hashlib.sha256(raw).hexdigest()

    async def _cache_get(self, key: str | None) -> dict[str, Any] | None:
        client = self._client()
        if client is None or key is None:
            return None
        try:
            raw = await client.get(key)
        except RedisError as exc:
            logger.warning("mindmap: could not read the cache (%s)", exc)
            return None
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    async def _cache_set(self, key: str | None, value: dict[str, Any]) -> None:
        client = self._client()
        if client is None or key is None:
            return
        try:
            await client.set(key, json.dumps(value, ensure_ascii=False), ex=_CACHE_TTL_SECONDS)
        except RedisError as exc:
            logger.warning("mindmap: could not write the cache (%s)", exc)

    async def generate(
        self,
        document_title: str,
        focus_topic: str | None = None,
        max_depth: int = 3,
    ) -> dict[str, Any]:
        # Before the passages are read: a change after that must not find this one.
        cache_key = await asyncio.to_thread(self._cache_key, document_title, focus_topic, max_depth)
        cached = await self._cache_get(cache_key)
        if cached is not None:
            return {**cached, "cached": True}

        chunks = await self._fetch_chunks(document_title, focus_topic)
        if not chunks:
            return {
                "mermaid": f"mindmap\n  root(({document_title}))\n    Không tìm thấy nội dung",
                "concepts": [],
                "cached": False,
            }

        context = self._build_context(chunks, max_chunks=30)
        user_prompt = json.dumps(
            {
                "document_title": document_title,
                "focus_topic": focus_topic,
                "max_depth": max_depth,
                "chunks": context,
            },
            ensure_ascii=False,
        )

        result, _ = await self._llm.json_response(
            system_prompt=_MINDMAP_SYSTEM,
            user_prompt=user_prompt,
            task="mindmap",
        )

        output: dict[str, Any] = {
            "mermaid": result.get("mermaid", f"mindmap\n  root(({document_title}))"),
            "concepts": result.get("concepts", []),
            "cached": False,
        }
        await self._cache_set(cache_key, output)
        return output

    async def _fetch_chunks(
        self, document_title: str, focus_topic: str | None
    ) -> list[dict[str, Any]]:
        query = focus_topic or document_title
        hits = await self._es.sparse_search(
            query=query,
            top_k=30,
            document_title=document_title,
        )
        return hits

    @staticmethod
    def _build_context(chunks: list[dict[str, Any]], max_chunks: int = 30) -> list[dict]:
        return [
            {
                "section": c.get("section_path", ""),
                "content": (c.get("content") or "")[:600],
            }
            for c in chunks[:max_chunks]
        ]
