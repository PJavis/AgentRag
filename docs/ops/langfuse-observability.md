# Langfuse observability — runbook (P2-ops slice 1, 2026-07-18)

Self-hosted Langfuse v2 tracing for prod chat turns + user-feedback scores.

## STATUS: NOT enabled in prod — redaction fixed in code, live check still to do

`config.py` ships `LANGFUSE_ENABLED=False`. Keep it that way in any environment
holding medical data until the generation check below has passed there.

**What was wrong (found live, 2026-07-18):** with `OBSERVABILITY_CAPTURE_CONTENT=false`
only the trace-level span was clean. The per-LLM-call **GENERATION** observations of the
`langfuse.openai` drop-in still recorded the question, tool-call JSON and retrieved
passages, in 9 of 9 generations. Two fixes (setting `openai.langfuse_mask`, then
`reset()` on the singleton) still leaked: the mask only counts when it is passed to
the call that creates the shared client.

**Fix (2026-12-23):** `common/langfuse_client.py` creates that client itself, with a
mask, before anything is traced: at API startup and in `make_async_openai()`, which also
covers the worker. When it cannot, LLM calls are not traced. Phoenix follows the same
switch, also for the text and the vectors of embeddings, which Langfuse never gets.
`tests/observability/test_trace_privacy.py` checks the bytes sent to a local
stand-in for both servers (langfuse 2.60.10); no real Langfuse server has been checked yet.

**Not redacted:** error messages (`status_message` in Langfuse, the exception and the status
of the span in Phoenix). A provider that quotes the prompt in its error text would put that
quote in the trace.

## What IS verified working (2026-07-18)
- Tracing: a chat turn produces a Langfuse trace (metadata: latency, tokens, tool
  trace, rerank scores) — the trace-level span honours `OBSERVABILITY_CAPTURE_CONTENT`.
- Feedback: `POST /on/api/feedback {turn_id, rating:+1}` (and `score_trace(...)`)
  attach a `user_feedback` NUMERIC score to the turn's trace.
- Graceful degradation: with the `langfuse` container stopped, a chat turn still
  succeeds — every `langfuse_client` call is best-effort. Locked by
  `tests/observability/test_langfuse_helpers.py` (enabled-but-unreachable swallow
  tests).

## Bring-up
1. Install the extra (NOTE: include every extra you use — `uv sync --extra X`
   reconciles the venv to *exactly* the named extras and will uninstall others):
   `uv sync --extra observability --extra deepeval`
2. `docker compose --profile observability up -d langfuse-db langfuse`
   (Langfuse v2 + its Postgres; project keys bootstrapped headlessly via
   `LANGFUSE_INIT_*`). **Host port is 3002** (`http://localhost:3002`) — 3000 is the
   Next.js frontend.
3. In `.env` (per-deployment opt-in; NOT config.py): `LANGFUSE_ENABLED=true`,
   `OBSERVABILITY_CAPTURE_CONTENT=false`, `LANGFUSE_HOST=http://localhost:3002`.
4. Restart the API (`make api`) — `main.py` lifespan calls `init_langfuse()`.

## Verify (must pass before prod-enable; use text that is not PHI)
1. Boot: API logs `Langfuse tracing enabled → <host>`, no error.
2. Trace: `GET /api/public/traces` shows a recent trace; trace `input`/`output` empty.
3. **Generations:** `GET /api/public/observations?limit=20` → filter
   `type=GENERATION` → their `input`/`output` MUST be `[redacted]`. Check a chat turn and
   an ingest job, which runs in the worker.
4. Score: `GET /api/public/scores` shows a `user_feedback` NUMERIC score.
5. Degradation: stop the `langfuse` container, drive a turn → still succeeds.

## Guarantees today
- Default off: `config.py LANGFUSE_ENABLED=False` — nothing traces unless a
  deployment opts in via `.env`. Safe by default.
- Safety: Langfuse downtime never breaks chat (best-effort client; regression-tested).

## Not in this slice
Automated online-eval judges on sampled turns, and flywheel scheduling
(`mine_citation_pairs_prod` + FT) — separate later slices.
