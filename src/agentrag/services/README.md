# services — LLM gateway và các service dùng chung

## Mục đích / Purpose

Những phần được nhiều module cùng dùng: gọi LLM, vision, tra cứu tài liệu cho agent và MCP,
lắp context, xoá tài liệu. `ServiceContainer` giữ một instance duy nhất cho mỗi process của ba thứ
dựng tốn kém: LLM gateway, vision và domain router. Các service còn lại được dựng trực tiếp tại nơi dùng.

## Key files

| File | Responsibility |
|---|---|
| `container.py` | `ServiceContainer` + `get_container()` — `.llm`, `.vision`, `.domain_router`, dựng ở lần truy cập đầu. |
| `llm_gateway.py` | `LLMGateway` — điểm gọi LLM duy nhất. Routing theo task, tự đổi model khi context lớn, vision multimodal, cost tracking. |
| `knowledge_service.py` | `KnowledgeService` — HyDE rồi gọi `AgentTools`. Dùng bởi agent và MCP. |
| `context_assembly_service.py` | `ContextAssemblyService` — lớp mỏng trên `agent.context.ContextAssembler` (dedupe, rerank, trim, reorder). |
| `security_service.py` | `SecurityService` — kiểm tra câu hỏi đầu vào, lọc kết quả theo `document_title`. |
| `vision_service.py` | `VisionService` — bọc `ImageParser`. `enabled=False` khi chưa đặt `VISION_PROVIDER`. |
| `document_service.py` | Đổi tên một tài liệu, và xoá nó khỏi Postgres, Elasticsearch và ổ đĩa. Transaction của lệnh xoá mở đến khi Elasticsearch trả lời, nên chỉ `DELETES_AT_ONCE` lệnh chạy cùng lúc. |
| `answer_cache.py` | Cache câu trả lời cho câu hỏi trùng khớp hoàn toàn (`ANSWER_CACHE_ENABLED`, mặc định tắt). |

## Public interface

```python
from src.agentrag.services.container import get_container
c = get_container()

payload, latency = await c.llm.json_response(system, user, task="answer")
route = await c.domain_router.classify(q)
if c.vision.enabled:
    desc = await c.vision.describe(image_bytes, mime="image/jpeg")
```

`LLMGateway` (called by `agent/`, `generation/`, `orchestration/`, `ingestion/`):

| Method | Mô tả |
|---|---|
| `json_response(system, user, task="general", model=None) -> (dict, latency_ms)` | LLM → parse JSON; đo latency. `model` (người dùng chọn trên UI) thắng mọi routing. |
| `json_response_multimodal(system, user_text, image_urls, task) -> (dict, latency_ms)` | Text + image URLs → routes to `settings.VISION_ANSWER_MODEL` (NOT the text answer model). Empty VISION_ANSWER_MODEL → raises `VisionDisabledError` (caller falls back to text). |
| `text_response(system, user, task="general") -> str` | Plain-text completion (dùng bởi `contextualizer`, `raptor`, fast-path `graph_service`). |
| `vision_response(system, text, image_bytes, mime, task="vision") -> (str, latency_ms)` | Single-image vision (dùng bởi `ImageParser`). |
| `vision_response_batch(system, text, images, task="vision") -> list[str]` | N ảnh trong 1 call → tiết kiệm RPM. |
| `cost_summary() -> dict` | Delegate `observability.cost.cost_summary()`. |

Test thay service bằng `monkeypatch.setattr`, ví dụ `monkeypatch.setattr(service, "llm_gateway", fake)`.

`__init__.py` dùng PEP 562 lazy re-export (`ContextAssemblyService`, `KnowledgeService`,
`LLMGateway`, `SecurityService`) để import một leaf không kéo theo
`knowledge_service → agent.tools → elasticsearch_retriever` (tránh circular import).

## Data flow

- `LLMGateway._resolve_client()` chọn client theo thứ tự ưu tiên: (1) large-context auto-route khi
  ước lượng token > `LLM_LARGE_CONTEXT_THRESHOLD`, (2) task routing nếu `LLM_ROUTING_ENABLED` +
  task ∈ `LLM_TASK_MODEL_MAP`, (3) default `AgentLLM`. Mọi call record cost qua `observability.cost`.
- Tra cứu: xem [`retrieval/README.md`](../retrieval/README.md).

## Config

`settings.*` mà module này đọc (từ `src/agentrag/config.py`):

| Key | Default | Đọc bởi |
|---|---|---|
| `LLM_ROUTING_ENABLED` | `False` | `llm_gateway` — bật per-task model routing |
| `LLM_TASK_MODEL_MAP` | `"{}"` | `llm_gateway` — JSON map task→model (tasks: classify, decide, plan, answer, mindmap, summary, domain_router, followup, starter, …) |
| `LLM_LARGE_CONTEXT_MODEL` / `LLM_LARGE_CONTEXT_THRESHOLD` | `None` / `100000` | `llm_gateway` — auto-switch khi prompt vượt threshold tokens |
| `LLM_FALLBACK_MODEL` | `"qwen2.5:7b-instruct"` | `llm_gateway.vision_response` — fallback khi model not found |
| `LLM_COST_TRACKING_ENABLED` | `False` | gate cho ledger + `/metrics/cost` (record ở `observability.cost`) |
| `VISION_PROVIDER` / `VISION_MODEL` / `VISION_BASE_URL` | `None` | `vision_service`, `llm_gateway._get_vision_client` (fallback `EXTRACTION_PROVIDER`/`EXTRACTION_MODEL`) |
| `VISION_TIMEOUT_SECONDS` | `180` | `llm_gateway` — llava cold-start tolerance |
| `AGENT_MAX_OUTPUT_TOKENS` | `131072` | `llm_gateway` — `max_tokens` cho vision calls |
| `QUERY_REWRITE_ENABLED` / `QUERY_REWRITE_HYDE` | `True` / `True` | `knowledge_service` — HyDE |
| `AGENT_TOOL_TOP_K` | `30` | `knowledge_service` — default top_k |

## Gotchas

- **`VisionService.describe()`/`parse_file()` raise nếu disabled.** `enabled` chỉ True khi cả
  `VISION_PROVIDER` lẫn `VISION_MODEL` set. Phải check `c.vision.enabled` trước.
- **Cost ledger không nằm trong module này.** `LLMGateway` chỉ gọi `observability.cost.record_llm_call`
  / `cost_summary`. Ledger backing là Valkey stream (`maxlen` xấp xỉ), fallback process-local
  `deque` khi Valkey unreachable — KHÔNG phải ring buffer in-memory cố định, và KHÔNG nhất thiết mất
  khi restart. USD = provider `usage.*` khi có (`usage_source="provider"`), else char-density estimate
  (`usage_source="estimate"`). API: `GET /metrics/cost`, `GET /metrics/cost/recent`,
  `POST /metrics/cost/reset` (`adapter/routers/config.py`).
- **`__init__.py` lazy re-export** (PEP 562): đừng đổi sang eager import — sẽ tái lập circular
  import qua `agent.tools`.
