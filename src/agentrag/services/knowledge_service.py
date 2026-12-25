from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.agentrag.agent.tools import AgentTools
from src.agentrag.config import settings

if TYPE_CHECKING:
    from src.agentrag.services.llm_gateway import LLMGateway


class KnowledgeService:
    """
    Retrieval + tool-execution facade.

    - hybrid_kg retrieval (BM25 + dense + RRF + StructMem KG)
    - HyDE query augmentation (QUERY_REWRITE_ENABLED)
    """

    def __init__(self, llm_gateway: LLMGateway | None = None):
        self._tools = AgentTools()
        self._rewriter = None
        if settings.QUERY_REWRITE_ENABLED and llm_gateway is not None:
            from src.agentrag.retrieval.query_rewriter import QueryRewriter
            self._rewriter = QueryRewriter(llm_gateway)

    def describe_tools(self) -> list[dict[str, Any]]:
        return self._tools.describe()

    def has_tool(self, tool_name: str | None) -> bool:
        return self._tools.has_tool(tool_name)

    @staticmethod
    def fingerprint_call(tool_name: str, tool_input: dict[str, Any]) -> str:
        return json.dumps(
            {"tool_name": tool_name, "tool_input": tool_input},
            ensure_ascii=True,
            sort_keys=True,
        )

    async def bootstrap_search(
        self,
        query: str,
        document_title: str | None,
        top_k: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        mode = "hybrid_kg"
        expanded_query = query
        effective_top_k = top_k or settings.AGENT_TOOL_TOP_K

        # HyDE: hypothetical-answer text used ONLY for dense kNN embedding.
        # BM25 + reranker still see the clean expanded query → keyword search
        # doesn't get poisoned when HyDE hallucinates the wrong domain.
        dense_query: str | None = None
        if self._rewriter is not None and settings.QUERY_REWRITE_HYDE:
            hyde_text = await self._rewriter.make_hyde_text(query)
            if hyde_text:
                dense_query = self._rewriter.augment_with_hyde(expanded_query, hyde_text)

        tool_input: dict[str, Any] = {
            "query": expanded_query,
            "mode": mode,
            "top_k": effective_top_k,
            "document_title": document_title,
        }
        if dense_query:
            tool_input["dense_query"] = dense_query
        # map mode → tool name
        tool_name = self._mode_to_tool(mode)
        output = await self._tools.call(tool_name, tool_input)
        return tool_input, output

    async def execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        question: str,
        document_title: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        chosen_name, chosen_input = self.normalize_tool_call(
            tool_name=tool_name,
            tool_input=tool_input,
            question=question,
            document_title=document_title,
        )
        output = await self._tools.call(chosen_name, chosen_input)
        return chosen_name, chosen_input, output

    def normalize_tool_call(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        question: str,
        document_title: str | None,
    ) -> tuple[str, dict[str, Any]]:
        chosen_name = tool_name
        chosen_input = dict(tool_input or {})

        if document_title and "document_title" not in chosen_input:
            chosen_input["document_title"] = document_title

        if not self._tools.has_tool(chosen_name):
            chosen_name = "search_hybrid_kg"
            chosen_input = {
                "query": question,
                "top_k": settings.AGENT_TOOL_TOP_K,
                "document_title": document_title,
            }
        return chosen_name, chosen_input

    @staticmethod
    def _mode_to_tool(mode: str) -> str:
        """Map retrieval mode string → AgentTools tool name."""
        return {
            "hybrid_kg": "search_hybrid_kg",
            "hybrid": "search_hybrid",
            "dense": "search_dense",
            "sparse": "search_sparse",
        }.get(mode, "search_hybrid_kg")
