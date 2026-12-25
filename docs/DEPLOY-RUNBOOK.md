# VITAL — Deploy & Ops Runbook

Production/self-host runbook. Closes roadmap **P2.12** (ops hardening: auth/rate-limit
verified, deploy steps, worker autoscaling).

## 1. Services & compose profiles

Infra: `postgres`, `elasticsearch`, `valkey`.
Embeddings: Ollama, or TEI with `make serve-embed` or the `bundled-tei` profile.
Profiled services (`docker compose --profile <p> up -d`):

| Profile | Services | Use |
|---|---|---|
| `app` | `api`, `worker`, `frontend` | the application |
| `edge` | `nginx` | same-origin reverse proxy (browser → API) |
| `local-llm` | `ollama` | self-hosted LLM/embeddings, needs an NVIDIA GPU |
| `tei-rerank` | `tei-rerank` | the reranker on an NVIDIA GPU, for `RETRIEVAL_RERANK_BACKEND=tei`. The `make docker-…` targets add it when `.env` has that line |
| `observability` | `langfuse`, `langfuse-db`, `phoenix` | tracing / quality monitor |

A full self-host: `--profile app --profile edge --profile local-llm` (+ `observability`).

## 2. Prerequisites

- Docker + Compose; `uv`; Node (build the frontend image).
- Models: `.env.example` asks Ollama for everything (`qwen2.5:14b-instruct`, embeddings
  `nomic-embed-text`). `make docker-up-llm` starts Ollama in Docker and pulls what `.env` names.
- With `LLM_ROUTING_ENABLED=true`, `LLM_TASK_MODEL_MAP` decides per task. The map in `.env.example`
  needs `ollama pull llama3.2:3b` and a `DEEPSEEK_API_KEY`.
- **Reranker gotcha:** `RETRIEVAL_RERANK_BACKEND=local_cross_encoder` +
  `RETRIEVAL_RERANK_MODEL=dengcao/bge-reranker-v2-m3` (or the `tei` backend, which serves the same
  model) — other backends do not emit the `rerank_score` powering abstain/floor safety; startup guards an API model-name here.

## 3. First deploy

```bash
cp .env.example .env && $EDITOR .env     # set keys + review the section-2 gotchas
make docker-up                            # infra (pg/es/valkey)
make migrate                              # alembic upgrade head
make seed-ontology                        # REQUIRED — ontology resolver + section tagger
docker compose --profile app --profile edge up -d --build   # api + worker + frontend + nginx
```

With prebuilt images: `make docker-deploy` instead of the last `docker compose` line.

At its first start the API downloads the reranker, about 2 GB, into the `structmem_cache` volume. Until
`docker compose logs api` says `Reranker … is ready`, questions can end with "the system is busy".

Then ask it whether it reaches Postgres, Elasticsearch, Valkey and the model servers. Only somebody who
is signed in may ask, so it needs the token of an account:

```bash
curl -s -X POST http://localhost:8000/on/api/auth/login -H 'Content-Type: application/json' \
  -d '{"email": "you@example.com", "password": "…"}'      # prints access_token
AGENTRAG_API_TOKEN=<access_token> make health
```

Without `uv` on the server:
`docker compose exec -e AGENTRAG_API_TOKEN=<access_token> api python scripts/ops/stack_monitor.py --api-only`.

Without `uv` on the server, leave out `make migrate` and `make seed-ontology`. The `api` container
brings the database up to date itself; the medical terms, once it runs:

```bash
docker compose exec api python scripts/seed_ontology.py --yaml data/ontology/custom_terms.yaml
docker compose exec api python scripts/backfill_tags.py    # only for documents that are there already
```

If the embedding server is TEI on this machine, set
`EMBEDDING_BASE_URL_DOCKER=http://host.docker.internal:8080/v1/` in `.env`: inside a container
`127.0.0.1` is the container itself.

Upgrades: `git pull`, then read `docs/CHANGELOG.md`: a version can need steps before the rebuild.
Then `docker compose --profile app up -d --build`. The `api` container runs `alembic upgrade head`
before it starts, and `worker` and `frontend` wait for it. With nginx, then
`docker compose restart nginx`: it reads its configuration and looks up the other containers only
when it starts.

**A database without a version.** Before 2026-12-23 the API created missing tables itself, so a
database that never saw `make migrate` has no version, and the `api` container stops with a message
that says so. Take a backup, then tell alembic once which version it has:

```bash
docker compose exec -T postgres sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > ../agentrag-backup.sql
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\d documents"' | grep source_bytes_sha
uv run alembic stamp 2026112801    # if the line above printed the column
uv run alembic stamp 2026062501    # if it printed nothing
make migrate
```

Without `uv`: `docker compose --profile app run --rm api alembic stamp …` with the same number, and
no `make migrate`. Either way, then run `docker compose --profile app up -d` once more: `worker` and
`frontend` were waiting for the `api` and were never started.

Not `stamp head`: the migration after these two adds what the API never created (the table of the
medical terms, the `pg_trgm` extension, some indexes). Then seed the terms, as for a first deploy.

## 4. Security — verified config

| Control | Setting (`.env`) | Code | Verify |
|---|---|---|---|
| **Auth** (token + signup) | `AUTH_ENABLED=true`, `AUTH_ALLOW_SIGNUP` | `adapter/auth.py`, `adapter/auth_service.py` | a request without a valid Bearer token → `401` |
| **Rate limit** (per-user/min) | `RATE_LIMIT_ENABLED=true`, `RATE_LIMIT_PER_MIN_DEFAULT=120`, `RATE_LIMIT_UPLOAD_PER_MIN=120` | `adapter/rate_limit.py` | exceed 120 chat calls/min → `429` |
| **PHI trace gate** | `OBSERVABILITY_CAPTURE_CONTENT=false` (default) | `common/langfuse_client.py` | Redacts prompts and answers in Langfuse and Phoenix. Run the live check in `docs/ops/langfuse-observability.md` before enabling either on PHI data |
| **Prompt-injection defense** | (always on) | `ANTI_INJECTION_RULE` in `agent/service.py` | retrieved doc content is treated as data, not instructions |
| **Right-to-delete** | (always on, auth-gated) | `DELETE /on/api/chat/account` → `adapter/account_deletion.py` | authed user wipes their documents (with original files), chats, chat memory, feedback and activity; their old token → `401`; anonymous/legacy → `403`. Notebooks and notes have no owner and stay |

**Hardening checklist before exposing publicly:**
- Keep `AUTH_ENABLED=true`: without it everything is open to whoever reaches the port, and
  `OPEN_NOTEBOOK_PASSWORD` protects nothing. Set `AUTH_ALLOW_SIGNUP=false` after creating accounts if
  closed; it also keeps strangers out who sign in with Google.
- Keep `OBSERVABILITY_CAPTURE_CONTENT=false` for PHI — only enable on non-PHI/dev data.
- ✅ **Tenancy decision (2026-06-25): single-tenant / on-prem — IDOR accepted by design.**
  `AUTH_ENABLED` is an access gate, not tenant isolation. notebooks/sources/notes/insights/
  transformations endpoints have no per-user ownership check; that is fine for one
  on-prem/per-clinic instance (one tenant). **Do NOT** enable real multi-account / signup for
  untrusted users, serve >1 clinic from one instance, or expose these endpoints to a second
  VM **without first** adding the shared ownership dependency + list-scoping — at that point
  the IDOR finding becomes a launch blocker. See `docs/security/authz-audit-2026-06-25.md`
  (Decision + Recommendation #2).
- Change Langfuse defaults (`LANGFUSE_NEXTAUTH_SECRET`, `SALT`, `LANGFUSE_INIT_USER_PASSWORD`,
  and the dev keys `pk-/sk-lf-agentrag-dev`) — the compose defaults are dev-only.
- Put TLS at `nginx` (`edge` profile). Compose publishes Postgres, Elasticsearch and Valkey on
  `127.0.0.1` only; keep it that way and use an SSH tunnel to reach them from elsewhere.
- Change `POSTGRES_PASSWORD` from the `postgres/postgres` default before the first start. Later the
  database keeps the password it was created with, so change it there first: open
  `docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER"'` and type `\password`. Then write it
  into `.env` and run `docker compose --profile app up -d`.
- Set `JWT_SECRET` (`openssl rand -hex 32`). Left blank, a random one is kept in the `/app/.cache` volume.
- Create the first admin with `docker compose exec api python cli.py users make-admin <email>`.
  `ADMIN_EMAILS` only promotes addresses verified by Google sign-in.

## 5. Worker autoscaling (`scaler.py`)

ARQ background jobs (StructMem extraction, vision, consolidation, chat memory) run on
`worker`. `scaler.py` polls Redis queue depth and spawns/kills worker processes:

```bash
make scaler            # one scaler manages N arq worker processes
```

It reads these from the environment or from `.env`:

| Env | Default | Meaning |
|---|---|---|
| `SCALER_MIN_WORKERS` | 1 | floor |
| `SCALER_MAX_WORKERS` | 4 | ceiling |
| `SCALER_SCALE_UP_AT` | 5 | queue depth per extra worker |
| `SCALER_POLL_SECONDS` | 5 | poll interval |
| `SCALER_COOLDOWN_SECONDS` | 30 | min seconds between rescales |

It stops the extra workers only when no job waits or runs. SIGTERM/Ctrl-C drains workers gracefully. Tune `MAX_WORKERS` to LLM/embedding throughput
(cloud providers scale wider than a single local GPU). StructMem ingest is the heaviest
job (~2h/100 docs of graph extraction) — size the ceiling for ingest bursts.

## 6. Observability (optional)

> ⚠️ **PHI WARNING:** keep `LANGFUSE_ENABLED=false` on a corpus containing PHI until the live
> check in **`docs/ops/langfuse-observability.md`** has passed there. The leak found on 2026-07-18
> (question and passages in per-LLM **generation** records) is fixed, and was checked with real
> Langfuse and Phoenix servers on 2026-12-24.

`docker compose --profile observability up -d` → Langfuse at `:3002`, Phoenix at its port.
Set in `.env`: `LANGFUSE_ENABLED=true`, `LANGFUSE_HOST=http://localhost:3002`, the project
keys. Each `/chat` turn becomes one trace (grouped by conversation); thumbs feedback lands
as a `user_feedback` score on the turn's trace. See `docs/ops/langfuse-observability.md`
(status/PHI) and `docs/eval/langfuse-online-2026-06-25.md` (original trace-level verification).

## 7. Verify a deploy works

1. `make health` with a token (section 3) → `OK`.
2. `make test` → green backend gate.
3. **Chat works**: ask an in-corpus question → answer with `[n]` citations.
4. **Safety fires**: ask an out-of-corpus question (a made-up drug) → the system refuses
   ("Tài liệu hiện có không có thông tin…") and cites nothing. If it answers confidently,
   the rerank backend is misconfigured (section 2).
5. Benchmarks now run a preflight (`scripts/eval/run_benchmark.py`) that fails fast if
   ES/embedding/judge are not ready.

## 8. Backups & recovery

Back up these five together, while `api` and `worker` are stopped. No script makes one of them from the
others.

| What | Holds | Without it |
|---|---|---|
| volume `postgres_data` | accounts, notebooks, notes, chats, the text of the documents | everything is gone |
| volume `es_data` | the vectors, the extracted facts and the chat memory | sources say "completed", but every question is answered with "not in the documents". Delete the documents in the app and upload them again |
| folder `./data/originals` | the files as they were uploaded | "Open original" and Retry do not work |
| volume `images_data` | pictures of the documents | pictures are missing in answers and sources |
| volume `structmem_cache` | the generated `JWT_SECRET`, and what models wrote about each passage | everybody signs in again; the next ingest pays for the calls again. `huggingface/` in it (the reranker) can be left out |

`valkey_data` (queue, cost figures), `ollama_data` (models) and `langfuse_db_data` (traces) can be made
again or missed.

## 9. When something goes wrong

`docker compose logs api` and `docker compose logs worker` write one line for each message, so
`grep` finds the id of a document in them.

| What you see | What to do |
|---|---|
| "The search index does not answer" when deleting or uploading | Look at `docker compose ps elasticsearch` and at the free disk space. On a disk that is 95% full, Elasticsearch refuses every change and says so only in its log; it allows them again by itself when there is space. Then delete, or press Retry, once more. Until then an old version of a file can still be found |
| A source is shown as failed: "not completely deleted" | The same happened while it was being deleted, and some of its passages are gone or will be. Delete it again. To keep it, press Retry, which reads the file again |
| In the log: "is deleted but still searchable" or "What was remembered of the deleted chats" | When Elasticsearch works again: `docker compose exec api python scripts/ops/purge_orphan_segments.py`, then the same with `--apply` |
| An older backup of Postgres was restored | The same script: the index can hold documents that this backup does not know |
| The API does not start: "Embedder returns 1024-dim vectors but index … holds 768-dim vectors" | It names every index that does not fit the embedding model. If the model is the right one, delete the index it names, `curl -X DELETE http://localhost:9200/<index>`, and start it again. For the index of the passages (`ELASTICSEARCH_INDEX_NAME`) follow the end of `presets/README.md`: the documents have to be uploaded again |
| "Hệ thống đang bận, vui lòng thử lại sau giây lát." after a question | The answer took longer than `AGENT_TOTAL_TIMEOUT_S` (90 s). With slow local models raise it, up to 300 s with nginx in front. Right after the first start the reranker may still be downloading |
| A file stays "processing" after the worker crashed (after `docker compose restart worker` it goes on by itself) | The queue waits until the time of the job is over, an hour (`STRUCTMEM_JOB_TIMEOUT_SECONDS`), and runs it again then. Sooner: delete the source and upload the file once more |
| `AUTH_ENABLED` was changed | Everybody loads the page again. An open tab keeps the setting it started with |
| The app was updated | The same: an open tab runs the old web app until it is loaded again |
| "Too many requests" when somebody deletes many documents | 120 changes a minute for each user, `RATE_LIMIT_PER_MIN_DEFAULT`. What was not deleted stays ticked |
