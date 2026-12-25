"""One model call that turns a chat message into what the search needs.

It replaces three steps of the LangGraph flow: the planner that splits a long
question, the hypothetical passage (HyDE) written for each search, and
`question_in_full`, which puts the previous question in front of a follow-up. That
only knows a list of phrases, so it searches "Liều của nó cho người già?" without
the drug's name.

The call can only add to a search. It has a time limit, and on any failure the
turn goes on with the question as typed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.agentrag.config import settings

if TYPE_CHECKING:
    from src.agentrag.services.llm_gateway import LLMGateway

logger = logging.getLogger(__name__)

_SYSTEM = """\
You prepare the searches of a system that answers questions from documents. You get the \
latest chat MESSAGE and the messages before it (HISTORY, oldest first). Do NOT answer the message.

Return strict JSON: {"question": str, "queries": [str], "passage": str}

question: the message, rewritten so that it is clear without the history. Put the real subject \
in place of words such as "nó", "thuốc đó", "it", "that one", and add a subject that was left \
out ("còn ở trẻ em thì sao?"). Keep the user's language, wording and every condition. If the \
message is already clear, or starts a new topic, copy it unchanged.

queries: short extra searches, only when the answer needs several separate facts: a comparison, \
several subjects, several steps. Each one must be clear on its own. Otherwise [].

passage: 2-4 sentences, at most 80 words, written like an excerpt of the document that answers \
the question. Use the terms, units and names such a document would use. Do not write \
"The answer is".
"""

_HISTORY_MESSAGES = 6
_HISTORY_CHARS = 400
_QUESTION_CHARS = 500
_PASSAGE_CHARS = 1000

# Words that carry no subject. A follow-up made only of these can become anything.
_FILLER = frozenset(
    """
    nó họ chúng đó này kia ấy đấy thế vậy còn thì sao là gì và với của ở cho có không bao nhiêu
    như nào cái các những được à ạ nhé nhỉ
    it its they them their that this these those one and or what about how is are was were the a an
    of for in on to do does did can could why when much many with
    """.split()
)


@dataclass(frozen=True)
class SearchPlan:
    """`question` makes sense on its own; `queries` and `passage` only widen the search."""

    question: str
    queries: tuple[str, ...] = ()
    passage: str | None = None


async def understand(
    question: str,
    chat_history: list[dict[str, Any]] | None,
    llm_gateway: LLMGateway,
) -> SearchPlan:
    """Never raises. A first question keeps its wording: the relevance floor is
    calibrated on scores of the question as typed, and there is nothing to resolve."""
    wants_queries = settings.AGENT_PLAN_THEN_EXECUTE_ENABLED
    wants_passage = settings.QUERY_REWRITE_ENABLED and settings.QUERY_REWRITE_HYDE
    if not (chat_history or wants_queries or wants_passage):
        return SearchPlan(question)
    history = [
        {"role": m.get("role"), "content": (m.get("content") or "")[:_HISTORY_CHARS]}
        for m in (chat_history or [])[-_HISTORY_MESSAGES:]
    ]
    try:
        reply, _ = await asyncio.wait_for(
            llm_gateway.json_response(
                system_prompt=_SYSTEM,
                user_prompt=json.dumps({"history": history, "message": question}, ensure_ascii=False),
                # Without a model of its own this runs where the "decide" step
                # runs, so the chat history reaches no new provider.
                task="understand" if llm_gateway.has_route("understand") else "decide",
                temperature=0.0,
            ),
            timeout=settings.UNDERSTAND_TIMEOUT_S,
        )
    except Exception as exc:  # TimeoutError included
        logger.warning("understand: %s, searching the question as typed", type(exc).__name__)
        return SearchPlan(question)
    if not isinstance(reply, dict):
        return SearchPlan(question)

    rewritten = _text(reply.get("question"))
    standalone = rewritten if chat_history and _same_request(question, rewritten) else question
    passage = _text(reply.get("passage"))[:_PASSAGE_CHARS] if wants_passage else ""
    return SearchPlan(
        question=standalone,
        queries=_extra_queries(reply.get("queries"), question, standalone) if wants_queries else (),
        passage=passage or None,
    )


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def _same_request(typed: str, rewritten: str) -> bool:
    """A rewrite must keep at least half of the user's own content words. Small
    models pull a new question back onto the old topic; that must not decide
    which passages are read."""
    if not rewritten or len(rewritten) > _QUESTION_CHARS:
        return False
    content = _words(typed) - _FILLER
    return len(content & _words(rewritten)) * 2 >= len(content)


def _extra_queries(raw: Any, *already_searched: str) -> tuple[str, ...]:
    seen = {q.casefold() for q in already_searched}
    out: list[str] = []
    for item in raw if isinstance(raw, list) else []:
        query = _text(item)[:_QUESTION_CHARS]
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            out.append(query)
    return tuple(out[: settings.AGENT_PLAN_MAX_SUBQUERIES])
