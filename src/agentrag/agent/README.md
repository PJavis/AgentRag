# agent — hai luồng trả lời một câu hỏi

**Vị trí:** `src/agentrag/agent/`

## Mục đích / Purpose

Nhận câu hỏi, tìm đoạn văn liên quan, đóng gói context và viết câu trả lời kèm
citations. Có hai luồng, chọn bằng `AGENT_BACKEND`:

- `graph` (mặc định): `GraphAgentService`, LangGraph. Mọi số đo trong `docs/eval`
  dùng luồng này.
- `pipeline`: `PipelineAgentService`. Hiểu câu hỏi nối tiếp, tìm song song, chấm điểm
  một lần, chữ hiện ra khi model đang viết. Chưa đo trên corpus thật: chạy
  `scripts/eval/compare_backends.py` trước khi đổi.

Cả hai có cùng `chat` (chờ xong mới trả) và `chat_stream` (SSE), cùng kết quả và event.

## Key files

| File | Class / Function | Responsibility |
|---|---|---|
| `factory.py` | `get_agent_service()` | Nơi duy nhất chọn luồng theo `AGENT_BACKEND`. |
| `pipeline.py` | `PipelineAgentService` | Luồng `pipeline`, xem [bên dưới](#luồng-pipeline). |
| `understand.py` | `understand()` → `SearchPlan` | Một LLM call của luồng `pipeline`: câu hỏi đầy đủ chủ ngữ, đoạn văn giả định cho vector search, các câu tìm thêm. Có giới hạn thời gian; lỗi thì dùng câu hỏi như người dùng gõ. |
| `graph_service.py` | `GraphAgentService`, 13-node `StateGraph` | Luồng `graph`. LangGraph state machine wiring các phase; mỗi node gọi helper trên `_INNER = AgentService()`. Không có checkpointer: mỗi lượt bắt đầu từ input của nó. |
| `service.py` | `AgentService`, `answer_prompt()` | Phần dùng chung: `answer_prompt()` giữ toàn bộ quy tắc trả lời của cả hai luồng (JSON cho `graph`, Markdown cho `pipeline`), citations, memory. Các pha `_decide`/`_answer`/`_plan_subqueries`/`_critique` chỉ của `graph`. |
| `context.py` | `ContextAssembler`, `_lost_in_middle_reorder` | Bỏ trùng → rerank → xếp hạng → cắt theo token → đóng gói citations. `assemble()` cho `graph`, `select()` cho `pipeline`. |
| `llm.py` | `AgentLLM` | Wrapper `AsyncOpenAI` (OpenAI-compatible). Resolve backend/provider, json/text/stream/multimodal responses, sticky model fallback. |
| `tools.py` | `AgentTools` | Tool registry — dispatch search_sparse/dense/hybrid/hybrid_kg + segment/chunk lookups. Đọc S5 `domain_filter` qua ContextVar. |
| `followups.py` | `generate_followups()` | Sau khi trả lời, 1 LLM call rẻ (task `followup`) đề xuất 3 câu hỏi tiếp. TTLCache 5 phút. |
| `starters.py` | `generate_starters()` | Empty-state starter questions từ title + summary (task `starter`). TTLCache 10 phút. |

## Public interface

Callers (adapter routers, CLI) chỉ import **qua factory**:

```python
from src.agentrag.agent.factory import get_agent_service
agent = get_agent_service()          # luồng của AGENT_BACKEND
result = await agent.chat(question, document_title, chat_history,
                          conversation_id, domain_filter, verbosity)
```

- `chat(...) -> dict` — blocking. Trả về `answer`, `citations`,
  `tool_trace`, `reasoning_path`, `highlights`, `timings_ms`,
  `context` (= packed_context, cho RAGAS eval), và 2 UI signals
  `retrieval_mode` / `domain_route` (xem `_message_signals`).
- `chat_stream(...) -> AsyncIterator[str]` — SSE. Events: `status` / `token` / `done` /
  `error`. `done` có `langfuse_trace_id`; của `pipeline` còn có `answer`, bản cuối để lưu
  (có thể khác các `token` khi câu từ chối bị bỏ dấu trích dẫn). Lưu lượt chat bằng
  `chat.turns.save_streamed_turn`.
- `generate_followups(...)` / `generate_starters(...)` — gọi trực tiếp từ
  `adapter/routers/chat.py`, nhận `llm_gateway` injected.

`AgentService` không phải public: chỉ hai luồng dùng nó.

## Data flow

Upstream callers: `adapter/routers/chat.py`, `adapter/routers/search.py`,
`cli/chat.py`.

### Luồng pipeline

```
kiểm tra câu hỏi ─ chào hỏi? → trả lời ngay
  ├─ tìm câu hỏi như người dùng gõ ──────────────┐   (không cần model, chạy ngay)
  ├─ đọc Chat StructMem ─────────────────────────┤
  └─ understand() → câu đầy đủ, đoạn giả định,   │
                    tối đa 4 câu tìm thêm → tìm ─┤
                                                 └→ select(): chấm điểm một lần → cắt
       → không có gì: từ chối, không gọi model
       → stream câu trả lời Markdown → citations
```

- Câu hỏi đầu tiên luôn được chấm điểm như người dùng gõ: `RETRIEVAL_RELEVANCE_MIN_PROB`
  được hiệu chỉnh trên điểm đó. Câu hỏi nối tiếp được chấm trên câu đã viết lại, nếu câu
  đó còn giữ ít nhất một nửa số từ của người dùng.
- Đoạn giả định chỉ dùng cho embedding, không dùng cho keyword search.
- Một lượt tìm bị lỗi thì bỏ qua và ghi log; mọi lượt đều lỗi thì báo lỗi, không nói
  "không có thông tin".
- Người đọc rời trang: model dừng ngay. Trả lời đứt giữa chừng: hiện ghi chú rồi `error`.
- Không có answer cache, không CRAG, không vòng tìm thêm.

### Luồng graph

Node sequence (`graph_service._build_graph`):

```
validate → memory → chitchat_check
  ├─[chitchat]→ chitchat_answer → END
  └→ semantic_plan → bootstrap → decide
                                  ├─[more]→ tool_exec → decide  (AGENT_MAX_STEPS − 2 rounds; 0 at default 2)
                                  └─[done]→ assemble → answer → critique
   critique ─[grounded]→ ground → END
            └[not grounded]→ corrective_retrieve → critique  (≤ AGENT_CRITIQUE_MAX_RETRIES)
```

Per-node work:
- `validate` → `SecurityService.validate_chat_request`
- `memory` → `ChatMemoryService.retrieve` (chỉ khi `CHAT_STRUCTMEM_ENABLED`)
- `semantic_plan` → `AgentService._plan_subqueries` (tách câu hỏi dài thành các câu tìm)
- `bootstrap` → `KnowledgeService.bootstrap_search` (+ các câu tìm phụ, song song) → `SecurityService.filter_tool_results`
- `decide` → `AgentService._decide` (LLM tự-phản tỉnh chọn tool kế tiếp)
- `tool_exec` → `KnowledgeService.normalize_tool_call` + `execute_tool` → filter
- `assemble` → `ContextAssembler.assemble`
- `answer` → `AgentService._answer` (LLM synthesis, multimodal nếu có image segments)
- `critique` → `AgentService._critique` (CRAG, no extra LLM call)
- `ground` → `AgentService._build_packed_citations` + `_attach_source_ids`

Downstream deps (qua `ServiceContainer` / services package): `KnowledgeService`,
`ContextAssemblyService`, `SecurityService`, `LLMGateway`, `ChatMemoryService`.
`ContextAssembler` còn pull `retrieval.reranker.LLMReranker` trực tiếp cho
global rerank pass.

### Citation contract (quan trọng)

Answer prompt cite theo **source number** `[n]` = vị trí trong
`packed_context` (1-based). `_build_packed_citations` trả về **toàn bộ** danh
sách packed (mỗi entry tagged `source = n`), nên mọi `[n]` đều resolve được —
khác với việc ground subset citation tự do của model. `_lost_in_middle_reorder`
chỉ áp lên **bản prompt**, packed_context trả về vẫn giữ relevance-order để eval
+ `[n]` map đúng `retrieval_context[n-1]`.

## Config

| Key | Default | Mô tả |
|---|---|---|
| `AGENT_BACKEND` | `graph` | `graph` hoặc `pipeline` |
| `UNDERSTAND_TIMEOUT_S` | `8` | `pipeline`: giới hạn của `understand()` |
| `AGENT_TOTAL_TIMEOUT_S` | `90` | Giới hạn cả lượt, cả hai luồng |
| `DEEPSEEK_NO_THINKING_TASKS` | `""` | Các task DeepSeek trả lời không "thinking". Mặc định của DeepSeek là có: chữ đầu tiên đến muộn và `AGENT_TEMPERATURE` không có tác dụng |
| `AGENT_MAX_STEPS` | `2` | 2 = chỉ bootstrap search, không gọi decide; mỗi +1 thêm một vòng decide→tool (~3 s). Xem `config.py` cho A/B 2026-11-28 |
| `AGENT_TOOL_TOP_K` | `30` | top_k mặc định khi LLM không chỉ định |
| `AGENT_MAX_CONTEXT_CHUNKS` | `8` | Chunk-count cap (chỉ dùng khi token budget = 0) |
| `AGENT_MAX_CONTEXT_TOKENS` | `6000` | Token-aware budget cho packed context (ưu tiên) |
| `AGENT_MAX_OUTPUT_TOKENS` | `131072` | max_tokens cho mọi `AgentLLM` call |
| `AGENT_LOST_IN_MIDDLE_REORDER` | `true` | Reorder prompt copy: best ở đầu + cuối |
| `AGENT_PLAN_THEN_EXECUTE_ENABLED` | `true` | Planner decompose → parallel sub-retrieval |
| `AGENT_PLAN_TRIGGER_MIN_CHARS` | `60` | Skip planner cho câu ngắn (trừ summary intent) |
| `AGENT_PLAN_MAX_SUBQUERIES` | `4` | Cap sub-queries mỗi plan |
| `CHAT_STRUCTMEM_ENABLED` | `true` | Semantic chat memory thay sliding-window history |
| `RETRIEVAL_RERANK_ENABLED` | `false` | Global cross-encoder rerank trong `ContextAssembler` |
| `CRAG_ENABLED` | `false` | Bật critique + corrective re-retrieve loop |
| `CRAG_MIN_HITS` | `1` | Số passage tối thiểu để coi là đủ context |
| `CRAG_GROUNDING_ENABLED` | `true` | Critique fail nếu thiếu citation / answer mơ hồ |
| `AGENT_CRITIQUE_MAX_RETRIES` | `1` | Số lần corrective_retrieve tối đa |
| `AGENT_PROVIDER` / `AGENT_MODEL` / `AGENT_TEMPERATURE` / `AGENT_BASE_URL` | (fallback `EXTRACTION_*`) | Backend cho `AgentLLM` |
| `LLM_FALLBACK_MODEL` | `qwen2.5:7b-instruct` | Sticky fallback khi model 404 |
| `LLM_OLLAMA_NUM_CTX` | `32768` | num_ctx ép cho Ollama base URL (11434) |
| `LLM_TASK_MODEL_MAP` | `"{}"` | Per-task model routing (answer/decide/plan/followup/starter…) |

## Recent additions (2026-06)

Tất cả default-OFF trừ khi ghi rõ. Branch `feat/ragas-langfuse-reranker`:

- **CRAG critique + corrective** (`CRAG_ENABLED`). `critique` node gọi
  `AgentService._critique` — kiểm tra relevance (`len(packed) >= CRAG_MIN_HITS`)
  + grounding (có citation, không phải câu "không tìm thấy…"), **không tốn LLM
  call**. Nếu fail → `corrective_retrieve` (step-back query rewrite → re-retrieve
  → re-answer), loop về critique tới `AGENT_CRITIQUE_MAX_RETRIES`. `timings_ms.critique`
  surface verdict latency cho UI.
- **UI-signal shim.** `_build_packed_citations` / `ContextAssembler._stage_citation_pack`
  carry `node_level` (RAPTOR layer) + `context_text` (Contextual Retrieval prefix).
  `_message_signals` derive `retrieval_mode` / `domain_route`
  từ tool_trace cho UI chips.

> **Lưu ý:** các flag `AGENT_SELF_CRITIQUE_*` trong README cũ **đã bị bỏ** — pha
> self-critique được thay bằng CRAG (`_critique` + critique node). Contextual
> Retrieval / RAPTOR / semantic cache nằm ở `ingestion/` + `services/`; module này
> chỉ *truyền* các signal của chúng ra UI, không tự bật chúng.

## Gotchas

- **`GraphAgentService.chat_stream` không stream thật.** Nó chạy hết graph rồi phát lại
  câu trả lời thành các khung khoảng 40 ký tự. Chữ đầu tiên đến khi cả câu trả lời đã
  xong. `pipeline` stream thật.
- **`GraphAgentService` tái dùng một instance toàn cục** `_INNER = AgentService()`
  + một `_GRAPH` compiled.
- **Verbose/summary follow-up rewrite.** `GraphAgentService.chat` viết lại câu
  hỏi ngắn kiểu "viết dài hơn được không?" bằng cách prepend câu hỏi user gần
  nhất (`effective_question`) — nếu không retrieval miss sạch. Câu trả về vẫn là
  `question` gốc.
- **`AgentLLM` provider auto-derive.** Khi `model_override` bắt đầu bằng
  `gemini-`/`gemma-`/`gpt-`/`o1`/`o3`/`deepseek`, provider được suy ra tự động để
  một entry trong `LLM_TASK_MODEL_MAP` nhắm backend khác `AGENT_PROVIDER`. Model
  404 → sticky fallback `LLM_FALLBACK_MODEL` (giữ tới hết process).
- **`json_response` ép chữ "json".** DeepSeek (và vài backend) từ chối
  `response_format=json_object` nếu prompt không chứa chữ "json" — `AgentLLM` tự
  chèn câu nhắc. `<think>…</think>` được strip qua `clean_thinking_content`.
- **Answer-shape recovery.** Finetune models hay trả sai top-level key
  (`{"summary": …}`, `{"search_results": […]}`, hoặc decide-shape). `_find_answer_field`
  walk cây để cứu; cuối cùng synthesize câu "chưa tìm được…" để UI không hiện
  bubble rỗng.
- **`AgentTools`** đọc `domain_filter` + document scope qua ContextVar
  (`retrieval.context`), không qua tham số.
- **Coverage diversity trong trim.** `ContextAssembler._stage_rank_trim` cap ≤ 3
  chunk / (document, page/section) bucket ở pass đầu rồi backfill — tránh dồn hết
  budget vào trang 1; còn force-inject ít nhất 1 StructMem/graph candidate nếu có.
