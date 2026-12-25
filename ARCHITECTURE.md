# AgentRag — Architecture

AgentRag answers questions about Vietnamese medical documents and shows the passages each
answer rests on. Every module has its own README; this page explains how they fit together.

```
browser ── Next.js (frontend/) ── FastAPI (main.py, src/agentrag/adapter/)
                                     ├── Postgres        documents, chats, users
                                     ├── Elasticsearch   search indices
                                     ├── Valkey          chat cache, job queue, cost log
                                     ├── data/           original files, extracted images
                                     └── model servers   LLM, embeddings, reranker
                                  ARQ worker (src/agentrag/worker/)  slow jobs from the queue
```

## A chat turn

`adapter/routers/chat.py` saves the question, loads the last messages and sets the limits of
the search (ticked sources, medical field). `agent/factory.py` then picks the flow that
answers. Both flows have the same methods, results and stream events.

| | `AGENT_BACKEND=graph` (default) | `AGENT_BACKEND=pipeline` |
|---|---|---|
| Code | `agent/graph_service.py` (LangGraph) | `agent/pipeline.py`, `agent/understand.py` |
| Follow-up questions | searched as typed, except requests such as "viết dài hơn" | the subject is filled in from the last messages |
| Model calls before the answer | planner for long questions, one HyDE passage per search | one, in parallel with the first search |
| Searches | one, or one per sub-question | the question as typed, the full question, up to 4 more |
| Reranking | per search, then again over everything | once over everything |
| Answer | JSON, shown when it is complete | Markdown, shown while the model writes it |
| Self-check (CRAG), extra search rounds | available, off by default | none |

All results in `docs/eval` were measured with `graph`. Before switching, compare both flows on
your own documents: `scripts/eval/compare_backends.py`.

Steps they share:

1. **Search:** `retrieval/elasticsearch_retriever.py` combines keyword and vector search (RRF).
2. **Pack:** `agent/context.py` removes duplicates, scores the passages with the cross-encoder
   and keeps what fits into `AGENT_MAX_CONTEXT_TOKENS`.
3. **Answer:** `answer_prompt()` in `agent/service.py` holds the rules of the answer.
4. **Save:** `chat/turns.py` stores the answer before the stream reports `done`. Suggested
   questions and the memory job come after that.

## Rules that keep answers safe

- **Every search of a turn uses `current_retrieval_filters()`** (`retrieval/context.py`). A
  search without it can show documents of another notebook.
- **`[n]` in an answer is `citations[n-1]`.** Citations are the packed passages in ranking order.
  Only the copy inside the prompt is reordered.
- **No passage, no answer.** With nothing found, the flow refuses without asking the model. Below
  `RETRIEVAL_RELEVANCE_MIN_PROB` the prompt tells the model to check first and to say so when the
  passages do not fit. That limit is a probability of the cross-encoder and is calibrated on the
  question as typed, so the first question of a chat is always scored as typed.
- **Passages are data, not instructions.** Text from documents can contain commands; the prompt
  says so.
- **Settings that would fail silently fail at startup** (`config_validation.py`): a chat model used
  as reranker, a text model used for images, a threshold on an old scale.

## Where model calls go

`services/llm_gateway.py` is the only way to a language model. Each call names a task (`answer`,
`decide`, `followup`, …) and `LLM_TASK_MODEL_MAP` can give a task its own model. The gateway logs
tokens, cost and time per task (`/cost`). `ServiceContainer` (`services/container.py`) keeps one
gateway, one vision service and one domain router per process.

## Worker contract

An ARQ job is a function `f(ctx, *kwargs) → dict`:

- **Stateless**: no module-level mutable state.
- **Idempotent**: running it again with the same arguments is safe.
- **Primitive arguments only**: strings, ints, lists and dicts of JSON values. No SQLAlchemy
  sessions, event loops or callables.
- **Returns JSON**.

`worker/functions.py` has six: `upload_ingest`, `enrich_segments`, `graph_ingest`,
`vision_extract`, `consolidate`, `chat_memory`.

## Storage split: Postgres `segments` and Elasticsearch `agentrag_segments`

Both stores receive every chunk on ingest, for different readers.

| Store | Role | Readers |
|---|---|---|
| Postgres `segments` | Durable, ordered, joinable. Source of truth for the full text and for work on one document. | full text of a source (`adapter/routers/insights.py`), segment counts (`adapter/routers/sources.py`), `get_document_segments` (`agent/tools.py`), image descriptions (`graph/vision_jobs.py`) |
| Elasticsearch `agentrag_segments` | Search only: BM25, vectors and their fusion. | `retrieval/elasticsearch_retriever.py`, `generation/summary_service.py`, `generation/mindmap_service.py` |

**Rule:** anything that needs order, deletion cascades or `content_hash` goes through Postgres.
Anything that needs ranking goes through Elasticsearch. Do not add a search against Postgres or a
row-level join against Elasticsearch.

Elasticsearch can be rebuilt from Postgres by embedding the segments again; no script does this
yet. Postgres cannot be rebuilt from Elasticsearch.
