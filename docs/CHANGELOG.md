# VITAL — Changelog (improvement effort 2026-06)

Canonical record of the P0-P4 improvement effort on `feat/ragas-langfuse-reranker`
(merged to `master`). Dated detail lives in the `docs/eval/` + `docs/security/` reports.
Roadmap: `docs/superpowers/specs/2026-06-24-vital-improvement-roadmap-design.md` (P0-P8).

> **Status:** P0 + P1 + P2 complete; P3 tooled (train at home); P4 in progress; P5-P8 roadmapped.
> CI green on GitHub Actions; `master` is the agentrag/VITAL line (the old `pam` project
> retired to tag `archive/pam-master`).

## 🧹 Audit and clean-up, and a second chat flow (2026-12-23, corrected until 2026-12-25)
84 findings of an audit, then a review of those changes. What was fixed is in the commit messages of
these days. About 17,000 lines of code and interface texts fewer, 13,000 lines of tests more.

**When you update a running installation**, in this order. The commands are for Docker; without
it, run the `python` ones in the project folder with `uv run` in front.
1. While the old version still runs: `docker compose exec api cat data/model_overrides.json`. The
   old settings page kept the models picked there in this file, inside the container. Step 3
   replaces the container, and nothing would say that they are gone. "No such file" means that
   nothing was picked.
2. `git pull`, then edit `.env`; the containers read it when they are created.
   - Models and keys are set in `.env` only now; the settings page shows what runs. Copy what
     step 1 printed, `"NAME": "value"` as `NAME=value`, except `EMBEDDING_PROVIDER` and
     `EMBEDDING_MODEL`: the worker never saw that file and embedded your documents with the
     model in `.env`.
   - Google sign-in with an empty `GOOGLE_REDIRECT_URI`: Google returned to the API,
     `http://localhost:8000/on/api/auth/google/callback`, and returns to the web app now,
     `<FRONTEND_URL>/api/auth/google/callback`. Register the new address at Google, or write
     the registered one into `.env`; otherwise Google refuses with `redirect_uri_mismatch`. If
     `API_URL` sends the browser to another host than `FRONTEND_URL`, only the second way works:
     `<API_URL>/api/auth/google/callback`.
   - New values in `.env.example` do not reach an existing `.env`. Worth copying:
     `AGENT_TEMPERATURE=0`, `AGENT_TOOL_TOP_K=30`, `DOMAIN_FILTER_ENABLED=false` (the guess of the
     medical field left out passages that answer the question).
   - The chat in the web app now ends an answer after `AGENT_TOTAL_TIMEOUT_S`, 90 seconds unless set,
     with "Hệ thống đang bận, vui lòng thử lại sau giây lát.". If your models are slower, write a
     higher number, at most 300 behind nginx.
3. When no document is being processed: `docker compose --profile app up -d --build`, or
   `make docker-deploy` for the published images. The web app and the worker need their new image
   as much as the API, and the worker at the same time as the API: they agree on
   how a chat is remembered. The API container brings the database up to date before it starts. If it
   stops instead, `docker compose logs api` says why: a database that the API once created by
   itself needs one `alembic stamp`, see `docs/DEPLOY-RUNBOOK.md`, section 3. Afterwards run the
   command once more: worker and web app were not started.
   - Without Docker: `make migrate`, `npm install` in `frontend/`, then restart API, worker and
     web app. If models were picked in the old settings page, the API stops and prints them. Copy
     them to `.env` and delete `data/model_overrides.json`.
   - If API and worker stop with "Embedder returns …-dim vectors but index … holds …": an index was
     left over from an earlier embedding model, and no new fact or no chat was remembered since. Delete
     the index that the message names (`docs/DEPLOY-RUNBOOK.md`, section 9).
   - `RETRIEVAL_RERANK_BACKEND=tei`: add `--profile tei-rerank` to `docker compose` commands. The
     `make docker-…` targets do it by themselves.
   - The API downloads the reranker (about 2 GB) once more, this time into a volume. Questions can end
     with "the system is busy" until `docker compose logs api` says that it is ready.
4. With nginx: `docker compose restart nginx`. It reads `deploy/nginx.conf` and looks up the other
   containers only when it starts; with the old file, the search page went to the API. With a file of
   your own, set `client_max_body_size` to 110m: a book of exactly 100 MB is larger with its form.
5. Clean the search index, in this order. Without `--apply` both only list what they would do:
   - `docker compose exec api python scripts/ops/backfill_document_ids.py --apply` tells passages
     from before 2026-11-09 which document they belong to.
   - `docker compose exec api python scripts/ops/purge_orphan_segments.py --apply` removes what
     belongs to nothing any more: passages of replaced document versions, which were still found and
     cited, facts of documents and what was remembered of chats that are gone. It leaves an index
     alone when more than half of it would go, because that is what a wrong `POSTGRES_*` looks like.
     If its list is right, repeat with `--force`.
6. Everybody signs in once more if `JWT_SECRET` was empty. `ADMIN_EMAILS` works for Google accounts
   only now; for the others: `docker compose exec api python cli.py users make-admin <email>`.
   Whoever was an admin stays one. Look who that is, because signing up with an address from that
   list used to be enough:
   ```bash
   docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB" -c "select email from users where is_admin"'
   ```
7. The index keeps what the old version made of a file. Delete these documents and upload them again:
   - Excel and CSV tables. A CSV with `;` between its columns was cut at the decimal comma: of
     `Metformin;1,5 g` the index has `Metformin;1`, a wrong dose. Under a title line, columns were
     dropped or lost their names, and 7% was stored as 0.07.
   - PowerPoint, Word, web and text documents with short slides or sections: anything under 80
     characters was left out, for example "Chống chỉ định: eGFR < 30 ml/phút".
   - Documents of the same name, which could share pictures.
   - Documents that are still "enriching" although the worker has nothing to do.
   - Documents without facts, if the model for the facts was ever without credit or away: they were
     "done" all the same. First empty the cache of the facts ("What deleting left behind", below).
     Chat finds their text either way.
   - Scans that are shown as completed although nobody could describe them. This lists them:
   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"' <<'SQL'
   select id, title from documents d where graph_status in ('done', 'done_partial')
     and not exists (select 1 from segments s where s.document_id = d.id);
   SQL
   ```
8. A document that was deleted while it was still being read came back under a new id, without an
   owner and visible to everybody. Look through this list and delete what should be gone; a document
   that belongs there can be in it too:
   ```bash
   docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" "$POSTGRES_DB"' <<'SQL'
   select id, title, created_at from documents where user_id is null
     and source_id ~ '^[0-9a-f-]{36}/' and split_part(source_id, '/', 1) <> id::text;
   SQL
   ```
9. Give a document that was renamed before a new name once more: search knew only its first name.
   Saving the name it has does nothing.
10. Postgres, Elasticsearch, Valkey, Langfuse and Phoenix listen on this machine only. From
    elsewhere: an SSH tunnel.

**For scripts that call the API**
- A blank question is a 422. So are `limit` and `top_k` outside 1 to 500; the activity feed used to
  cut to 200 silently, and `limit: 0` gave 10 passages.
- A question without an answer (model away, unreadable reply, time is up) is a 503 with the reason:
  `/on/api/chat/execute`, `/on/api/search/ask/simple` and `/chat`. It was a 200 with the failure as the
  answer, or a 500.
- Unknown notebooks, sources and documents are a 404, also for an upload into a notebook, for a link
  to one, and for the chat about one document. Before: a 500, or a 200 with an empty list.
- `POST /ingest/folder` reads on after a file that fails. It answers 200 with `status` success,
  partial or failed, and each file has its `status` and `skip_reason`; `graph_error` is gone. When the
  embedding server or Elasticsearch is away it stops and says so in `stopped_by`.
  `POST /ingest/upload` answers 422 for a file it cannot read, 415 for a type it does not know and
  503 when a server is away.
- Text and CSV files must be UTF-8, or UTF-16 with a byte order mark.
- Deleting a source, a document or a notebook with its sources answers 503 while the search index
  does not answer. The rows stay, so that the next try finds them. A source that may have lost some
  of its passages by then has the status `failed`, and says why.
- `POST /ingest/folder` also names the files whose type it cannot read (`left_out`), and those that took
  the place of another file with the same path (`"replaced": true`).
- With `AUTH_ENABLED=false` the activity routes answer; they were a 401.
- Behind nginx, `POST /search` and `GET /config/validate` go to the web app, which has pages of these
  names. Scripts call them on port 8000.
- An answer that was stopped or broke off is kept with `reasoning_path: "interrupted"`.

**New**
- `AGENT_BACKEND=pipeline`: one model call reads the question while the first search runs, one
  scoring pass, then an answer that streams as it is written. Off by default: speed was measured
  with stand-in models only and answer quality not at all. Compare before switching:
  `scripts/eval/compare_backends.py`.
- The interface in Vietnamese, picked by the language of the browser.
- A file that the worker was reading when it was stopped is read again when it is back. An upload that
  nobody reads any more is shown as failed after 10 to 20 minutes, with Retry. Both used to be
  "processing" for ever.
- A long scan is described to its end, over several jobs if one is not enough. It used to be shown as
  completed with the pages that were done in the first hour.
- An answer goes on being written while you look at another conversation or page, and is there, with
  Stop, when you come back. One that was stopped or broke off is kept and marked as incomplete.
- The web app also works without internet when the server is on the same computer or in the building.
- One line in the log for each message. The worker now writes which build it runs, too.
- `docs/DEPLOY-RUNBOOK.md`, section 9: messages and what to do about them.

**What happens to documents**
- A book of several thousand passages can be indexed. Elasticsearch refused it, with every Retry again.
- While a file is read, the web app and other uploads go on.
- Facts survive several restarts of the worker, and waiting jobs are kept 30 days instead of one.
- When the model for the facts does not answer, the document is "Ready (text only)" and says why through
  the API, instead of "done" without facts. A limit of calls a minute is waited for.
- An embedding server that never answers is given up after 5 minutes for each try.
- Facts of an old version of a file no longer appear next to those of the new one.
- A document that is removed from a notebook while it is read stays removed.
- Retry works at once after Redis was away. After a refused delete, it no longer ends as "completed" with
  nothing in the index.
- The activity page says how many passages an upload has; it was always 0.

**What answers got wrong before**
- A question with "chi tiết", "trình bày" or "phân tích" was replaced by the question before it: "Tác
  dụng phụ chi tiết của metformin" after a question about insulin got the insulin dose. What was typed is
  what is searched; "chi tiết hơn" gets the subject of the question before it.
- A question with a greeting or a thank-you in it was answered from the memory of the model, without the
  documents.
- With `DOMAIN_FILTER_ENABLED=true`, the default until now, a model guessed the medical field, and
  passages of any other field were left out: of 4 about contraindications, 1 was read.
- The end of long passages was not sent to the model, though they were shown as sources.
- When the reply of the model could not be read, "the documents have no information" was stored as the
  answer. It is an error now, with Retry.
- With one document, every question with "tổng hợp" or "tổng quan" got a summary of all of it.
- A summary left out the parts that failed, and of a book of 1,000 pages every second one, without a
  word. It covers all pages, or names those that are missing. Of long documents much more text is sent
  now, which costs more with a paid model.
- After Regenerate, the next question was answered with facts of the replaced answer. Under a question
  about a picture, it answered without the picture.
- A question right after an answer was often read without that answer.
- In the chat about one document, "no information" was repeated for five minutes after the document was
  ready.
- In a notebook with more than 30 sources, chat searched only those the page had loaded.
- A passage that only shared words with the question could push out the best one, and
  questions that the documents do not cover were not recognised.
- After a changed file was ingested again, the old version was still found and cited.
- Where `scripts/migrate_structmem_indices.py` was run (since May 2026), chat found no facts of its
  documents and remembered nothing of the conversation. Nothing to do: both are found now.
- A passage that ran over a page break was cited at its second page.
- "Theo bài này ..." and "bài 1" narrowed the search to any document with "bài" or "Bài 12" in its name.
- An answer lost all its sources when it said that one detail is not mentioned in them.

**What the web app lost or hid**
- The model picker offered models without a key. It offers those that can be called, and the pick is
  really used: an old chat with DeepSeek picked goes to that paid service, if there is a key for it.
- The activity page counted no questions asked in the web app. It does from now on.
- "25~50 mg/kg, chia 2~3 lần" was shown as "2550 mg/kg, chia 23 lần", struck out in the middle: in
  answers, cited passages, documents, insights and notes. Only `~~` strikes text out now.
- On the ask page, an answer could be saved under the question typed after it, and opening a cited
  document asked once more and threw the answer away.
- Regenerate under an earlier answer deleted all later questions without a word. It asks first, and
  says how many go.
- Escape or a click beside the window threw away what was typed in a note, a transformation or a new
  document.
- A file above 100 MB left "sending the document" on the screen for ten minutes. It is named before
  anything is sent, the others of a batch go through, and those that fail are listed.
- The dialog for deleting a notebook showed counts of up to five minutes ago: it said 1 document, and
  3 were deleted.
- The page of a document says that it is still being read, or why that failed.
- Buttons out of reach: the end of a long answer on the ask page, conversations from the tenth on, the
  editors on a laptop, the menus of the cards on a touch screen.
- "Open original" broke the Vietnamese letters of `.md`, `.txt` and `.csv` files.
- Every change to a note was refused, and lost. If you corrected a note lately, look whether the
  correction is there.
- For up to five minutes a chat could lack its newest question and answer, on the page and in what the
  model was given.
- The editor of a transformation opened a text of up to five minutes ago, and saving it removed what
  somebody else had changed since.
- A link that was opened without a session ended on the list of notebooks. With `AUTH_ENABLED=false`
  that was every link, and the activity page could not be opened at all.
- Whoever signed in after somebody else in the same tab saw that person's questions on the activity
  page, until the page was loaded again.
- The cost page lacked the newest calls once it had 5,000, and all calls after a failure of Redis.

**When something is away**
- A Redis that accepts connections and does not answer stopped the whole app. It goes on now, some
  seconds slower. After a restart of Postgres the first request no longer fails.

**What deleting left behind**
- Passages stayed in the index and were quoted when Elasticsearch did not answer at that moment, and
  facts and pictures when the background jobs came later.
- Files whose names differ in letters with marks only ("Bỏng.pdf", "Băng.pdf") shared their extracted
  facts: deleting one, or a new version of it, took those of the other along. Each fact names its
  document now.
- Not changed: `.cache/agentrag` keeps what the models wrote about each passage, also of deleted
  documents. It is never searched. This empties it, except for uploads that wait for the worker; the
  next ingest pays for those calls again:
  `docker compose exec api find .cache/agentrag -type f -not -path '*/uploads/*' -delete`

**Installing and running it**
- `docker compose --profile app up` starts on a machine without an NVIDIA card. It also started the
  reranker container, which needs one, and then the app stayed down.
- With `AUTH_ALLOW_SIGNUP=false`, signing in with Google opened an account for any Google address.
- `make health` fails when Postgres, Elasticsearch, Valkey or a model server cannot be reached, and says
  which. It needs the token of an account.
- The API loads the reranker when it starts, not inside the first question.
- `make scaler` stops a worker only when no job waits or runs, and reads `SCALER_*` from `.env`.
- `make use-preset` changes the vision model and the reranker as well. After a cloud preset, pictures
  went on being sent to Google.
- `make api-prod` lets a request take 600 s, as the image does, instead of 30.
- The image contains the file for counting tokens. Without it, a new container could read no document
  where the network does not reach `openaipublic.blob.core.windows.net`.
- `scripts/eval/run_ablation.py` deletes all documents before each run. It never said so, and now it
  starts only with `--delete-all-documents`.
- The guides called the search index rebuildable. It is not: `docs/DEPLOY-RUNBOOK.md`, section 8, lists
  what a backup needs.

**Privacy and limits**
- Whoever opened a note ran the HTML in it, which could read the token of that person's sign-in. The
  preview shows only harmless elements now. Colours and other styles written as HTML no longer show;
  the stored text is unchanged.
- Phoenix received the text of every question and passage through the embeddings, also with
  `OBSERVABILITY_CAPTURE_CONTENT=false`. It gets neither text nor vectors now.
- Without nginx, all browsers shared one limit for signing in and for pictures. Each has its own, and
  reading has one that is ten times higher than `RATE_LIMIT_PER_MIN_DEFAULT`.
- `make use-preset` empties `EMBEDDING_BASE_URL_DOCKER`, so that the containers embed with the server
  of the preset. If you embed with TEI on this machine, set it again.

**Gone, because nothing used it or it only pretended to work:** podcasts, model and key
management in the web app, note tick boxes, multi-hop and semantic-cache settings, the upload option
`async_processing`, `CHAT_REDIS_TTL_SECONDS`, the `make test-fast` target (use `make test`).

**Checks on GitHub:** all tests, lint and types must pass; images are published only after that.

## 🔴 Critical regression fixes (the live system was broken before these)
The `e4eb895` "checkpoint" commit shipped two breakages; unit tests masked both (mocked retrieval).
- **`bootstrap_search(intent=)`** — deleted the `intent` param but left 5 call sites → every
  live chat raised `TypeError`. Fixed (`e7dc53e`).
- **rerank `no_candidate_ids`** — `maybe_rerank` keyed candidates on `id`; the assemble
  pipeline carries `content_hash` → rerank silently skipped → no `rerank_score` → abstain/
  floor/answerability all inert. Backfill `id=content_hash` (`af29043`).

## 🟢 Safety & quality (P1)
- **Abstain re-validated.** Rerank fix revived thin-context abstain (refusal 0.000→0.267 on
  the out-of-corpus set). Prompt-layer abstain is weak alone; the hard relevance-floor gate
  drives distractor citations → 0. See `docs/eval/benchmark_answerability_ab_2026-06-24_vi.md`.
- **Deterministic empty-context refusal** (`b1ca39e`) — when the floor gate empties context,
  refuse WITHOUT calling the answer LLM (kills parametric hallucination). Wording carries a
  canonical uncertainty marker so it scores as a clean abstain.
- **Gray-band answerability gate** + citation-scrub (`f14ba6f`/`9a1c3d2`, default OFF).
- **Lenient LLM JSON parse** (`17716b3`) — tolerate trailing data/prose/fences from
  `gemini-2.5-flash-lite` (cut decide/HyDE parse-failure storms).
- **Rerank config:** `RETRIEVAL_RERANK_BACKEND=local_cross_encoder` is the only backend that
  emits `rerank_score` (powers abstain) — startup guards an API model-name under it.
- **T6 WS1-5 ablation** (separate session): CRAG/fast-path/semantic-cache/multi-hop OFF (no
  above-noise gain). CR+RAPTOR looked like contextual_precision +0.04 at n=10, **but the n=40
  confirmation (80 q/config) did NOT hold it** — precision +0.014 (noise), faithfulness −0.039,
  for a heavy ingest cost (`benchmark_ablation_2026-06-25-n40-gs8.md`). All on the synthetic
  `vn_bkai`/`vn_legal` sets, so **CR+RAPTOR is kept ON in `.env` pending a prod-corpus A/B**
  (synthetic Q-gen over `data/originals`, **deferred**).

## 🧭 Key finding — the correctness ceiling is the EVAL, not the system (2026-06-26)
- **answer-model A/B** (`benchmark_answer_model_ab_2026-06-26.md`): same index + same vn n=40,
  `answer=flash` vs `answer=pro`. pro moved **correctness +0.006 (noise)** — a 2× answer model
  does NOT lift correctness — while faithfulness rose +0.04 (0.93→0.97) at ~2× latency. **Keep
  `answer=deepseek-v4-flash`.**
- **Conclusion:** two independent strong levers — retrieval architecture (T6) AND answer-model
  quality (this A/B) — both fail to move correctness off **~0.74**. When neither better
  retrieval nor a better generator shifts a metric, the metric is the bottleneck. Faithfulness
  (reference-free) *does* move, so the system responds; correctness (reference-based, vs terse
  synthetic public-dataset gold + LLM judge) is **gold/judge-bound**. So the plateau is an
  **eval-fidelity ceiling, not a system limit or design flaw** (architecture is sound; faith
  0.93–0.97 proves the hard part works).
- **Next investment = the ruler, not the engine:** build a prod-corpus eval set over
  `data/originals` with realistic gold (the deferred A/B, now the priority) + consider a
  rubric/reference-free correctness judge. Only then is the P3 embedding/reranker fine-tune
  (the remaining structural lever) worth measuring.
- **✅ RESOLVED (2026-06-26) — the ruler was built; the 0.74 cap was the OLD metric.**
  Ensemble correctness judge (`src/agentrag/eval/correctness_judge.py`, nugget-recall +
  reference-guided rubric, `task`-routable) + prod-corpus eval set
  (`scripts/eval/build_prod_evalset.py`, synth-Q + grounded gold over `Segment.content`, no
  re-ingest) + oracle probe (`scripts/eval/oracle_probe.py`). Prod-corpus probe
  (`docs/eval/eval_fidelity_probe_prod_2026-06-26.md`): the new judge credits a correct answer
  **~0.98** (oracle) — NOT capped at 0.74 — and two judge models (flash vs pro) agree **0.965**
  (trustworthy). So the plateau was **RAGAS `answer_correctness` (claim-F1) penalising
  extra-true/rephrased claims vs terse public gold**, not a universal eval cap. **Adopt the
  ensemble ruler.**

## 🟢 Abstain robustness — flaky false-abstention fixed (2026-06-26)
The prod-corpus probe surfaced 3 questions the live system refused **despite the gold chunk at
rank 0**. Root-caused (systematic-debugging) to the thin-context abstain gate — NOT retrieval,
NOT generation:
- **Floor `0.6→0.55`** (`f5dfe76`) — bge scores paraphrased-relevant VN chunks ~0.61 (others a
  flat 0.5); the agent's query-rewrites made `max(rerank_score)` wobble around 0.6 → flip
  answer↔abstain run-to-run. 0.55 sits mid-band (OOC ~0.50 | floor | relevant ~0.61).
- **Raw-question retrieval injected into the rerank pool** (`c706d6c`,
  `RETRIEVAL_INCLUDE_RAW_QUERY=true`) — the agent's decide-step rewrites (hybrid_kg + variants)
  retrieved worse chunks than the raw question; injecting the raw hits guarantees rewrites only
  ADD, never drop the best chunk below the floor.
- **Deterministic query-rewrite** (temp 0, threaded through `json_response`).
- **Hang budget** (`dcbe196`, `AGENT_TOTAL_TIMEOUT_S=90` + per-call `LLM_REQUEST_TIMEOUT_S=60`) —
  bounds the whole `agent.chat` loop; graceful "busy, retry" on exceed (a 42-min hang was
  observed under a gemini 503 storm).
- **Validated** (`docs/eval/eval_fidelity_probe_prod_v2_2026-06-26.md`): system
  **0.842→0.950**, oracle−system **+0.134→+0.019** (gap → noise), **0 hard misses (was 3)**,
  OOC safety preserved (genuine out-of-corpus still abstains at 0.55). Directional (n=20, high
  gemini-503 skip) — a cleaner higher-n run is the home-run follow-up.
- **Cleaner n=50 follow-up** (`docs/eval/eval_fidelity_probe_prod_v3_2026-06-26.md`, 0 skips):
  oracle−system **+0.046 (< 0.05) → ceiling conclusion HOLDS** at the larger sample. But system
  avg is **0.888, not 0.950** — the v2 0.950 was inflated by the 10/30 gemini-503 skips
  (easy-Q selection bias) + a different judge; trust the clean 0.888. Caveat: free-tier gemini
  serves `gemini-2.5-pro` at limit:0 so this ran **all-DeepSeek** judges (flash vs pro) →
  judge-noise pearson 0.730 is the optimistic same-provider case + mild self-preference risk;
  a **paid-gemini cross-provider judge** is needed before quoting a correctness number with
  confidence. Corpus = indexed `vn_bkai`/`vn_legal` residue, not `data/originals` (real-corpus
  A/B still deferred).

## 🔬 Miss-bucketing + CRAG A/B tooling (2026-07-14, `feat/miss-buckets-crag-flywheel`)
Follow-up to the 2026-07-13 real-corpus read (oracle−system **+0.088** → system-bound, loss in
~5/40 misses): tooling to name those failures and act on them. Plan:
`docs/superpowers/plans/2026-07-14-miss-buckets-crag-flywheel.md`.
- **Per-row probe capture** — `oracle_probe.py --rows-out x.jsonl` dumps per question: system/
  oracle answers, judge1/judge2 scores, packed passages + rerank scores, inline `[n]` citations,
  `classify_refusal` class, tool queries (`src/agentrag/eval/probe_rows.py`).
- **Miss-bucket classifier** — `src/agentrag/eval/miss_buckets.py` +
  `scripts/eval/report_miss_buckets.py`: each miss (sys < 0.5) → `false_abstention` (floor/gate
  work) | `retrieval_miss` (gold never packed, Jaccard < 0.35 — HippoRAG-2 gate evidence) |
  `generation_miss` (gold packed, answer wrong); judge-gap rows (|sys−judge2| ≥ 0.4) flagged.
- **Citation-reward flywheel (RMM)** — `src/agentrag/eval/citation_mining.py` +
  `scripts/eval/mine_citation_pairs.py`: the answer LLM's own inline citations label the rerank
  pool (cited = positive, hardest uncited = hard negative, only rows sys ≥ 0.75) → triplets in
  the exact `finetune_reranker.py`/`finetune_embedding.py` input shape; `--append` accumulates
  across probe runs. Zero manual labels.
- 18 new tests (`test_probe_rows`, `test_miss_buckets`, `test_citation_mining`); eval suite
  84/84. Live runs (bucket report, CRAG on/off A/B + refusal-safety gate, flywheel seed) are a
  home-run — the CRAG loop itself was already built (WS3, default OFF); pre-registered enable
  rule: Δsystem ≥ +0.02 AND zero new hallucinated on the OOC refusal set.
- **Corpus-fingerprint guard** — kills the v3-landmine class (eval set built on residue corpus
  silently scoring sys=0.00 against the real one): `build_prod_evalset.py` stamps every row
  with `corpus_fp` (sha1 over sorted document-title:segment-count pairs);
  `oracle_probe.py --eval-set` recomputes the live fingerprint and REFUSES on mismatch
  (`--allow-corpus-mismatch` to override; unstamped legacy sets warn only).
  `src/agentrag/eval/corpus_fingerprint.py`, 9 tests.
- **Prod-traffic citation miner** — `scripts/eval/mine_citation_pairs_prod.py`: same RMM
  signal from rated production turns (thumbs-up ⨝ `chat_messages.citations`; rating stands in
  for the judge score) → flywheel accumulates from real usage, not just eval runs. Pure
  converter `feedback_to_row` + 4 tests; eval suite 97/97.
- **HippoRAG-2 StructMem spec DRAFT** (`docs/superpowers/specs/2026-07-14-hipporag2-structmem-design.md`)
  — phrase/passage bi-modal graph, synonym edges via embedding threshold (replaces the
  canonicalization prerequisite), query-to-triple seeding + recognition filter + PPR, union
  merge into the existing rerank pool (can only ADD candidates — floor/abstain untouched).
  **GATED: build only if the home-run bucket report shows `retrieval_miss` dominant.**

## 🧭 Miss-bucketing campaign — RESULTS (2026-07-14 → 07-16)
The home run executed both CRAG arms and, after a per-row audit, three eval-set cleaning
passes. Outcome docs under `docs/eval/` (`crag_ab_2026-07-14.md`,
`clean_remeasure_v2_2026-07-16.md`, `miss_buckets_clean_v2_2026-07-16.md`,
`generation_miss_diagnostic_2026-07-16.md`).
- **CRAG: keep OFF (decided).** On the real c2 n=40 set, CRAG-off 0.740 vs CRAG-on 0.755 →
  **Δ+0.015 < the +0.02 threshold**, inside judge-noise (pearson 0.94). Safe (0/15 hallucinated
  on the OOC set) but flips only 1 row — not worth the critique→corrective-retrieve latency.
  `CRAG_ENABLED` stays `False`.
- **The "headroom" was partly a broken-eval-set artifact.** The first bucket read
  (retrieval_miss 6/9) was contaminated: ~6/9 misses were unanswerable synthetic questions —
  dangling demonstratives ("bệnh nhân **này**") and meta-references to the source artifact
  ("câu 8 đến 12 trong **đề thi**", English OCR captions). On those, oracle scores ~1.0 only
  because it is handed the gold; the system has no anchor to retrieve on. New
  `src/agentrag/eval/question_quality.py` (`is_context_dependent`) filters them at build time;
  hardened over three passes (dangling nouns, bare "câu N", `(các|những) câu hỏi`, pure-ASCII
  non-Vietnamese guard).
- **Clean re-measure — headroom shrinks with each cleaning, as predicted:** dirty 0.740/+0.171 →
  clean-v1 0.787/+0.163 → **clean-v2 0.802/+0.118**. The residual **+0.118 is real** (> the ~0.05
  metric-ceiling band); false_abstention went to 0.
- **HippoRAG-2: SHELVED (gate resolved NO).** On the clean set, **both multi-hop misses failed at
  generation, not retrieval** (gold_overlap 1.00) — multi-hop retrieval already works, so an
  entity-graph/PPR traversal targets a non-occurring failure. Spec marked shelved. The real
  +0.118 splits into single-hop **retrieval coverage** (4/7 misses — high rerank ~0.72 but low
  gold_overlap ~0.1: the reranker confidently picks wrong chunks on broad "list" clinical Qs →
  embedding/reranker lever) and **answer generation** (3/7 — gold packed, answer wrong; diagnosed
  per-row in `generation_miss_diagnostic_2026-07-16.md`: 1 trust-low-rerank-context prompt lever,
  1 completeness tweak, 1 needs-eyeballing).
- **Flywheel seeded** — 107 citation triplets accumulated (`data/finetune/citation_pairs.jsonl`);
  a reranker retrain off this seed is the evidence-backed next lever (hits both residual buckets).
  Mining now dedups negatives against positives so a duplicate (hybrid+RRF-merged) passage cannot
  emit a degenerate (q, X, X) training pair. Eval suite 106/106.

## 📊 Observability + feedback loop (P2)
- **Langfuse online + per-turn traces** — `observe_chat_turn`/`update_turn_trace` group each
  `/chat` turn into one trace (`session_id=conversation_id`). Self-host on `:3002`.
- **Feedback → Langfuse score** — thumbs 👍/👎 land as a `user_feedback` score on the turn's trace.
- **Feedback capture** — `adapter_chat_feedback` table (migration `2026062501`) + the miners
  (`mine_finetune_pairs`, `mine_sft`, `mine_preference`).
- **Benchmark preflight** (`run_benchmark.py`) — fails fast on a half-up stack (ES/embedding/judge).
- **CI** — GitHub Actions: backend test gate (pg/ES services) + frontend vitest, both green.

## 🔐 Security & privacy (P4, in progress)
- **PHI trace gate** `OBSERVABILITY_CAPTURE_CONTENT` (default **False**) — question/answer/
  comment TEXT is NOT sent to the trace store unless opted in.
- **Prompt-injection defense** — `ANTI_INJECTION_RULE` in both answer prompts (treat retrieved
  passages as untrusted data, not instructions).
- **Account deletion** — `DELETE /chat/account` + `account_deletion.delete_user_data(user_id)`:
  full PG-authoritative wipe (documents+segments, conversations+messages, feedback, events,
  user row) + best-effort ES/image purge. Auth-gated (refuses anonymous/legacy).
- **AuthZ audit** (`docs/security/authz-audit-2026-06-25.md`) — **finding: IDOR/BOLA** on
  notebooks/sources/notes/insights/transformations (operate by id, no ownership check).
  **Resolved 2026-06-25: tenancy = single-tenant / on-prem → IDOR accepted by design**
  (`AUTH_ENABLED` is an access gate, not isolation). Re-opens as a launch blocker if the
  product goes multi-account / multi-clinic / multi-VM — then add the shared ownership
  dependency (audit Recommendation #2) first.
- **`.env.example` hardening** — empty-value lines no longer take their inline comment as the
  value (`ADAPTER_ADMIN_TOKEN` was silently set to the comment on `cp`-and-go → now disabled).

## 🤖 Fine-tune pipeline (P3, run at home on 16 GB)
- `scripts/mine_preference.py` — KTO/DPO preference data from thumbs.
- `scripts/finetune_dpo.py` — **reference-free KTO/ORPO LoRA, 3B default, VRAM-safe** (avoids the
  7B-DPO 16 GB ceiling).
- Retrieval FT run plan: `docs/superpowers/plans/2026-06-25-retrieval-finetune-run.md`.
- See `docs/FINETUNE_STRATEGY.md` + `docs/HOME-RUN.md`.

## 🧹 Truth & repo (P0)
- README / ARCHITECTURE / `README-full.md` / 18 module READMEs synced to code (structured-SQL
  path removed everywhere; gate flags, PHI gate, endpoints, finetune scripts, langfuse all current).
- Test baseline: `make test-fast` green; full suite minus the un-seeded ontology/ingestion env tests.
- `master` consolidated (was the stale `pam` project); `structmem` branch removed.
