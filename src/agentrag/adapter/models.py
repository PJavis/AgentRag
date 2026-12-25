"""Pydantic schemas matching open-notebook's API contract."""
from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

from fastapi import Query
from pydantic import AliasChoices, BaseModel, BeforeValidator, Field, StringConstraints

# An optional id in a request body. A malformed one is refused with the name of
# the field; "" means none, as an empty form field sends it.
OptionalId = Annotated[uuid.UUID | None, BeforeValidator(lambda value: value or None)]
# The same for a title. One that says something is left as it is: documents are
# found by their exact title.
OptionalTitle = Annotated[
    str | None, BeforeValidator(lambda value: None if isinstance(value, str) and not value.strip() else value)
]
# What somebody asks or searches for. Nothing but spaces is not a question.
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# How many passages a search returns. Elasticsearch refuses more than 10,000.
PassageLimit = Annotated[int, Field(ge=1, le=500)]

# How many rows of a list, and from which one on. Postgres fails on a negative
# or a huge number.
Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0, le=2**31 - 1)]


# ── Notebooks ─────────────────────────────────────────────────────────────────

class NotebookCreate(BaseModel):
    name: str
    description: str = ""


class NotebookUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    archived: bool | None = None


class NotebookResponse(BaseModel):
    id: str
    name: str
    description: str
    archived: bool
    created: str
    updated: str
    source_count: int = 0
    note_count: int = 0


# ── Notes ─────────────────────────────────────────────────────────────────────

class NoteCreate(BaseModel):
    content: str | None = None
    note_type: str | None = "human"
    notebook_id: OptionalId = None
    title: str | None = None


class NoteUpdate(BaseModel):
    title: str | None = None
    content: str | None = None
    note_type: str | None = None


class NoteResponse(BaseModel):
    id: str
    title: str | None
    content: str | None
    note_type: str | None
    created: str
    updated: str
    command_id: str | None = None


# ── Sources ───────────────────────────────────────────────────────────────────

class SourceAsset(BaseModel):
    file_path: str | None = None
    url: str | None = None


class SourceResponse(BaseModel):
    id: str
    title: str | None
    topics: list[str] | None = None
    asset: SourceAsset | None = None
    full_text: str | None = None
    embedded: bool = False
    embedded_chunks: int = 0
    insights_count: int = 0
    created: str
    updated: str
    status: str | None = None
    message: str = ""  # why it failed
    notebooks: list[str] | None = None
    # Granular ingest progress for the live status chip (Phase 2/3).
    # ingest_stage: queued|parsing|searchable|enriching|done|done_partial|failed
    ingest_stage: str | None = None
    parse_total_pages: int | None = None
    parse_done_pages: int | None = None
    graph_total_chunks: int | None = None
    graph_processed_chunks: int | None = None


class SourceStatusResponse(BaseModel):
    id: str
    status: str
    embedded: bool
    embedded_chunks: int
    message: str = ""  # why it failed


# ── Chat ──────────────────────────────────────────────────────────────────────

class CreateSessionRequest(BaseModel):
    notebook_id: str
    title: str | None = None
    model_override: str | None = None


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    model_override: str | None = None


class ChatSessionResponse(BaseModel):
    id: str
    notebook_id: str
    title: str | None
    model_override: str | None = None
    message_count: int = 0
    created: str
    updated: str


class ChatMessage(BaseModel):
    id: str | None = None              # cần cho React key prop ở frontend
    type: str                          # 'human' | 'ai' (open-notebook contract)
    role: str                          # 'user' | 'assistant' (giữ để tương thích cũ)
    content: str
    citations: list[Any] | None = None
    tool_trace: list[Any] | None = None
    # S2: reasoning trace surface for /trace dialog
    reasoning_path: str | None = None
    timings_ms: dict[str, Any] | None = None
    plan_subqueries: list[Any] | None = None
    sql_query: str | None = None
    # B3 — NotebookLM-style follow-up suggestions
    follow_ups: list[str] | None = None
    source_ids: list[str] | None = None  # of a question that names its sources; Retry asks them again
    timestamp: str | None = None


class ChatSessionWithMessagesResponse(ChatSessionResponse):
    messages: list[ChatMessage] = []


class ExecuteChatRequest(BaseModel):
    session_id: str
    message: Question
    # What this turn may search: only these documents, or all but these.
    source_ids: list[str] | None = None
    excluded_source_ids: list[str] | None = None
    model_override: str | None = None
    # S5 — UI dropdown override. {"system": "tim_mach", "specialties": [...]}
    domain_filter: dict[str, Any] | None = None
    # Answer length mode. None → auto-detect (keyword sniff in question).
    # "concise" → terse direct. "detailed" → thorough multi-paragraph.
    verbosity: Literal["concise", "detailed"] | None = None


class ExecuteChatResponse(BaseModel):
    session_id: str
    messages: list[ChatMessage]


class RegenerateChatRequest(BaseModel):
    session_id: str
    assistant_message_id: str
    source_ids: list[str] | None = None  # as in ExecuteChatRequest
    excluded_source_ids: list[str] | None = None
    domain_filter: dict[str, Any] | None = None
    verbosity: Literal["concise", "detailed"] | None = None
    model_override: str | None = None


class CreateSourceChatSessionRequest(BaseModel):
    source_id: str | None = None
    title: str | None = None
    model_override: str | None = None


class ChatFeedback(BaseModel):
    turn_id: str = Field(min_length=1)
    rating: Literal[1, -1]
    session_id: str | None = None
    comment: str | None = None
    question: str | None = None
    answer: str | None = None
    reasoning_path: str | None = None


class SendMessageRequest(BaseModel):
    message: Question
    model_override: str | None = None
    verbosity: Literal["concise", "detailed"] | None = None


# ── Sources ───────────────────────────────────────────────────────────────────

class SourceUpdate(BaseModel):
    title: str | None = None


class InsightCreate(BaseModel):
    """The transformation to run: by id (the web app) or by name."""
    transformation_id: OptionalId = None
    transformation: str = Field("summary", validation_alias=AliasChoices("transformation", "insight_type", "type"))


class InsightToNote(BaseModel):
    notebook_id: OptionalId = None


# ── Search ────────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: Question
    type: str = "text"
    limit: PassageLimit = 10
    search_sources: bool = True
    search_notes: bool = True
    minimum_score: float = 0.0


class SearchResult(BaseModel):
    id: str
    title: str | None
    parent_id: str  # "source:<id>" or "note:<id>": what the page opens
    final_score: float | None = None  # reranker probability; None when nothing scored it
    matches: list[str] = []
    type: str
    created: str
    updated: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
    total_count: int
    search_type: str


class AskRequest(BaseModel):
    question: Question


# ── S6: Activity panel ────────────────────────────────────────────────────────
class ActivityEvent(BaseModel):
    id: str
    user_id: str | None = None
    event_type: str
    target_kind: str | None = None
    target_id: str | None = None
    payload: dict[str, Any]
    created_at: str


class ActivityCounts(BaseModel):
    chat_turn: int = 0
    source_uploaded: int = 0
    ingest_done: int = 0
    ingest_failed: int = 0
    search: int = 0
    chat_feedback: int = 0


class ActivityHeatmapCell(BaseModel):
    date: str
    count: int


class ActivitySummary(BaseModel):
    counts: ActivityCounts
    tokens_total: int = 0
    usd_estimate: float = 0.0
    heatmap: list[ActivityHeatmapCell] = []


class AdminUserEntry(BaseModel):
    user_id: str | None
    email: str | None = None
    name: str | None = None
    event_count: int = 0
    last_seen: str | None = None


# ── Chat starters ─────────────────────────────────────────────────────────────

class ChatStartersResponse(BaseModel):
    starters: list[str] = []
