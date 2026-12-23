"""The straight pipeline: understand the question, search once, stream the answer.

Used when AGENT_BACKEND=pipeline. What differs from the LangGraph flow
(graph_service.py):

- One model call before the answer (understand.py) instead of a planner plus one
  call per search. It reads the conversation, so a follow-up is searched with its
  subject.
- All searches run together and their results are scored once, not once per search
  and again after the merge.
- The answer is Markdown, shown while the model writes it. The graph asks for JSON
  and can only replay the finished text.

What an answer may say is shared, not copied: the prompt rules, the relevance
floor, the refusals and the citations come from service.py and context.py.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from src.agentrag.agent.context import ContextAssembler
from src.agentrag.agent.service import (
    _CHITCHAT_SYSTEM_PROMPT,
    _VI_RE,
    BUSY_MESSAGE,
    AgentService,
    _attach_source_ids,
    _context_images,
    _empty_context_refusal,
    _is_chitchat,
    _lang_instruction,
    _should_drop_abstention_citations,
    _strip_citation_markers,
    _wants_detail,
    answer_prompt,
)
from src.agentrag.agent.understand import SearchPlan, understand
from src.agentrag.common.langfuse_client import (
    current_trace_id,
    observe_chat_turn,
    update_turn_trace,
)
from src.agentrag.common.thinking import clean_thinking_content
from src.agentrag.config import settings
from src.agentrag.retrieval.context import current_retrieval_filters, set_domain_filter
from src.agentrag.retrieval.elasticsearch_retriever import ElasticsearchRetriever

logger = logging.getLogger(__name__)

#: The answer is sent in pieces of at least this many characters, so that a long
#: one does not make the browser render once per token. The first goes out at once.
_PIECE_CHARS = 24

_CUT_OFF_VI = "\n\n*(Câu trả lời bị ngắt giữa chừng, vui lòng hỏi lại.)*"
_CUT_OFF_EN = "\n\n*(The answer was cut off, please ask again.)*"


class NoAnswer(Exception):
    """The answer model ended without a word: a provider hiccup, worth a retry."""


_BUSY = (asyncio.TimeoutError, NoAnswer)


class _Clock:
    """Milliseconds per stage, under the names the UI's trace view knows."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self._start = self._last = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self.ms[stage] = round((now - self._last) * 1000, 2)
        self._last = now

    def since_start(self, name: str) -> None:
        self.ms.setdefault(name, round((time.perf_counter() - self._start) * 1000, 2))


class PipelineAgentService:
    """Same entry points, results and stream events as GraphAgentService."""

    def __init__(self) -> None:
        self._inner = AgentService()
        self._retriever = ElasticsearchRetriever()
        self._assembler = ContextAssembler()

    async def chat(
        self,
        question: str,
        document_title: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
        domain_filter: dict[str, Any] | None = None,
        verbosity: str | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        set_domain_filter(domain_filter)
        try:
            return await asyncio.wait_for(
                self._turn(
                    question, document_title, chat_history, conversation_id,
                    verbosity, model_override, lambda *_: None,
                ),
                timeout=settings.AGENT_TOTAL_TIMEOUT_S,
            )
        except _BUSY as exc:
            logger.warning("pipeline.chat gave no answer: %s", type(exc).__name__)
            return {
                **_result(question, document_title, BUSY_MESSAGE, "timeout"),
                "timed_out": True,
            }

    async def chat_stream(
        self,
        question: str,
        document_title: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
        model_override: str | None = None,
        verbosity: str | None = None,
    ) -> AsyncIterator[str]:
        """SSE frames: status, token, then done or error. `done` carries `answer`,
        the text to save: it can differ from the tokens when a refusal lost its
        citation markers. Domain filter and document scope come from the caller's
        ContextVars, as in the graph flow."""
        frames: asyncio.Queue[str | None] = asyncio.Queue()
        speaking = False

        def emit(event: str, data: dict[str, Any]) -> None:
            nonlocal speaking
            speaking = speaking or event == "token"
            frames.put_nowait(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

        async def run() -> None:
            try:
                result = await asyncio.wait_for(
                    self._turn(
                        question, document_title, chat_history, conversation_id,
                        verbosity, model_override, emit,
                    ),
                    timeout=settings.AGENT_TOTAL_TIMEOUT_S,
                )
                emit("done", _done_frame(result))
            except Exception as exc:
                logger.warning("pipeline.chat_stream failed", exc_info=True)
                if speaking:
                    emit("token", {"text": _CUT_OFF_VI if _VI_RE.search(question) else _CUT_OFF_EN})
                emit("error", {"message": BUSY_MESSAGE if isinstance(exc, _BUSY) else str(exc)})
            finally:
                frames.put_nowait(None)

        # A task of its own, so the turn has one trace and one time limit while
        # this generator waits for a slow reader.
        turn = asyncio.create_task(run())
        try:
            while (frame := await frames.get()) is not None:
                yield frame
        finally:
            # The reader left: stop the model, it may be writing for minutes.
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)

    @observe_chat_turn
    async def _turn(
        self,
        question: str,
        document_title: str | None,
        chat_history: list[dict[str, Any]] | None,
        conversation_id: str | None,
        verbosity: str | None,
        model: str | None,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        update_turn_trace(name=(question or "")[:80], session_id=conversation_id)
        self._inner.security.validate_chat_request(question=question, document_title=document_title)
        clock = _Clock()

        def say(text: str) -> None:
            clock.since_start("first_token")
            emit("token", {"text": text})

        if _is_chitchat(question):
            emit("status", {"step": "chitchat"})
            text = await self._small_talk(question)
            say(text)
            clock.since_start("total")
            return _result(question, document_title, text, "chitchat", timings_ms=clock.ms)

        emit("status", {"step": "retrieve"})
        plan, trace, memory_context = await self._find(
            question, document_title, chat_history, conversation_id, clock
        )
        packed = await self._assembler.select(
            plan.question, [step["tool_output"].get("results") or [] for step in trace]
        )
        clock.lap("assemble")

        refusal = _empty_context_refusal(question, packed)
        if refusal:
            text = refusal["answer"]
            say(text)
        else:
            emit("status", {"step": "answer"})
            text = await self._write(
                question, plan, packed, chat_history, memory_context, verbosity, model, say
            )
        citations = self._inner._build_packed_citations(packed)
        if _should_drop_abstention_citations(text, packed, settings.RETRIEVAL_RELEVANCE_MIN_PROB):
            citations, text = [], _strip_citation_markers(text)
        await _attach_source_ids(citations)
        clock.lap("answer")
        clock.since_start("total")
        return _result(
            question, document_title, text, "semantic",
            citations=citations, tool_trace=trace, timings_ms=clock.ms, context=packed,
            retrieval_mode=trace[0]["tool_output"].get("mode"),
        )

    async def _small_talk(self, question: str) -> str:
        text = await self._inner.llm_gateway.text_response(
            system_prompt=f"{_lang_instruction(question)} {_CHITCHAT_SYSTEM_PROMPT}",
            user_prompt=question,
            task="classify",
        )
        if not (text or "").strip():
            raise NoAnswer
        return text.strip()

    async def _find(
        self,
        question: str,
        document_title: str | None,
        chat_history: list[dict[str, Any]] | None,
        conversation_id: str | None,
        clock: _Clock,
    ) -> tuple[SearchPlan, list[dict[str, Any]], list[dict[str, Any]]]:
        """Search plan, finished searches and conversation memory. The question as
        typed is always searched, and at once: that needs no model."""
        typed = asyncio.create_task(
            self._search(question, document_title, settings.RETRIEVAL_RAW_QUERY_TOP_K)
        )
        memory = asyncio.create_task(self._inner._retrieve_memory(conversation_id or "", question))
        try:
            plan = await understand(question, chat_history, self._inner.llm_gateway)
            clock.lap("plan")
            top_k = settings.AGENT_TOOL_TOP_K
            more = [self._search(query, document_title, top_k) for query in plan.queries]
            if plan.passage or plan.question != question:
                more.insert(0, self._search(plan.question, document_title, top_k, plan.passage))
            outcomes = await asyncio.gather(typed, *more, return_exceptions=True)
            memory_context = await memory
        finally:
            typed.cancel()
            memory.cancel()
        trace = [o for o in outcomes if not isinstance(o, BaseException)]
        failed = [o for o in outcomes if isinstance(o, BaseException)]
        if not trace:
            # "Nothing found" would be read as "the documents do not say".
            raise failed[0]
        for error in failed:
            logger.warning("pipeline: one of %d searches failed: %s", len(outcomes), type(error).__name__)
        clock.lap("tool")
        return plan, trace, memory_context

    async def _search(
        self, query: str, document_title: str | None, top_k: int, passage: str | None = None
    ) -> dict[str, Any]:
        """One hybrid search as a tool_trace entry. Not reranked here: `select`
        scores the results of all searches together."""
        tool_input: dict[str, Any] = {
            "query": query, "top_k": top_k, "document_title": document_title,
        }
        if passage:
            # For the embedding only. Keyword search must not match invented words.
            tool_input["dense_query"] = f"{query}\n{passage}"
        output = await self._retriever.search(
            **tool_input, mode="hybrid_kg", rerank=False, filters=current_retrieval_filters()
        )
        return {
            "tool_name": "search_hybrid_kg",
            "tool_input": tool_input,
            "tool_output": self._inner.security.filter_tool_results(
                tool_output=output, document_title=document_title
            ),
        }

    async def _write(
        self,
        question: str,
        plan: SearchPlan,
        packed: list[dict[str, Any]],
        chat_history: list[dict[str, Any]] | None,
        memory_context: list[dict[str, Any]],
        verbosity: str | None,
        model: str | None,
        say: Callable[[str], None],
    ) -> str:
        verbose = _wants_detail(question, verbosity)
        system_prompt = answer_prompt(question, packed, verbose=verbose, as_json=False)
        user_prompt = self._inner._answer_payload(
            question, packed, chat_history, memory_context, verbose,
            in_full=plan.question if plan.question != question else None,
        )
        images = _context_images(packed) if settings.VISION_ANSWER_MODEL else []
        for image_urls in [images, []] if images else [[]]:
            said = held = ""
            try:
                async for text in self._inner.llm_gateway.stream_text(
                    system_prompt,
                    user_prompt,
                    task="answer_vision" if image_urls else "answer",
                    model=model,
                    image_urls=image_urls,
                ):
                    held += text
                    if held.strip() and (not said or len(held) >= _PIECE_CHARS):
                        say(held)
                        said, held = said + held, ""
                if held.strip():
                    say(held)
                answer = clean_thinking_content(said + held).strip()
                if not answer:
                    raise NoAnswer
                return answer
            except Exception:
                if said or not image_urls:
                    raise
                logger.exception("pipeline: the vision model failed, answering from the text")
        raise NoAnswer


def _result(
    question: str, document_title: str | None, answer: str, reasoning_path: str, **more: Any
) -> dict[str, Any]:
    """The dict GraphAgentService.chat returns."""
    return {
        "question": question,
        "document_title": document_title,
        "answer": answer,
        "citations": [],
        "tool_trace": [],
        "reasoning_path": reasoning_path,
        "highlights": [],
        "timings_ms": {},
        "langfuse_trace_id": current_trace_id(),
        "context": [],
        "retrieval_mode": None,
        "domain_route": None,
        **more,
    }


def _done_frame(result: dict[str, Any]) -> dict[str, Any]:
    sent = (
        "answer", "citations", "highlights", "reasoning_path", "timings_ms",
        "langfuse_trace_id", "retrieval_mode", "domain_route",
    )
    return {
        **{key: result[key] for key in sent},
        "tool_trace": [
            {"tool_name": step["tool_name"], "tool_input": step["tool_input"]}
            for step in result["tool_trace"]
        ],
    }
