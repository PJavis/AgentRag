# health — provider & infra reachability probe (`/health/providers`), index check at start-up

## Mục đích / Purpose
Module này thu thập một snapshot "khỏe mạnh" của các LLM/embedding provider và hạ tầng (Elasticsearch, Postgres, Redis, reranker TEI) mà backend đang cấu hình. Nó được gọi bởi endpoint `GET /health/providers` trong `main.py` để trả về: cấu hình settings có hợp lệ không (`validate_settings`), mỗi provider đã có token chưa, base_url là gì, và với server của riêng mình (`ollama`, hoặc `*_BASE_URL` là `http://`) thì TCP có kết nối được không. `make health` gọi endpoint này. Mục tiêu là giúp ops/dev nhanh chóng chẩn đoán cấu hình sai hoặc service down trước khi chạy ingest/chat.

It is a read-only diagnostic surface — it never mutates state and never performs real LLM calls. Reachability is checked only at the TCP-socket level.

## Key files
| File | Responsibility |
|---|---|
| `providers.py` | Toàn bộ logic của module. Export `collect_provider_health(settings) -> dict`; các helper private build per-provider status, resolve base_url, kiểm tra token, và probe TCP socket. |
| `embedding_dims.py` | `check_embedding_dims_at_startup(settings)` — API và worker gọi khi khởi động: vector của embedder phải có cùng số chiều với ba index (`ELASTICSEARCH_INDEX_NAME`, `STRUCTMEM_INDEX`, `CHAT_MEMORY_INDEX`). Sai → không khởi động và nêu tên index; ES hoặc embedder chưa trả lời → chỉ warning. |

## Public interface
Cho `/health/providers`:

```python
from src.agentrag.health.providers import collect_provider_health
report = collect_provider_health(settings)  # settings: src.agentrag.config.Settings
```

`collect_provider_health(settings: Settings) -> dict` trả về:

```python
{
  "ok": bool,                      # True nếu validate_settings không raise
  "validation_error": str | None,  # message của exception (nếu có)
  "providers": {                   # luôn có "embedding", "extraction"; "agent" chỉ khi AGENT_PROVIDER set
    "embedding":  {role, provider, model, token_present, base_url, reachable, reachability_error},
    "extraction": {...},
    "agent":      {...},           # optional
  },
  "infra": {
    "elasticsearch": {reachable, error},
    "postgres":      {reachable, error},
    "redis":         {reachable, error},  # chỉ có khi REDIS_URL được set
    "reranker":      {reachable, error},  # chỉ có khi rerank bật với backend tei
  },
}
```

Truy cập: **import trực tiếp** function (không qua container, không qua Protocol). Callers:
- `main.py::provider_health()`, map vào `GET /health/providers`; nếu `report["ok"]` là False thì endpoint raise `HTTPException(400, detail=report)`.
- `scripts/ops/stack_monitor.py --api-only` (`make health`) — hỏi endpoint, exit code 0 chỉ khi mọi thứ với tới được.
- `scripts/eval/run_benchmark.py` — dùng làm benchmark preflight: gọi `collect_provider_health(settings)` rồi kiểm tra token/reachability trước khi chạy eval; có thể bỏ qua bằng flag `--skip-preflight`.

Private helpers (không export ra ngoài module):
- `_provider_status(role, provider, model, base_url, settings)` — build dict cho một provider.
- `_resolve_base_url(provider, explicit_base_url, settings)` — chọn base_url ưu tiên `*_BASE_URL` rồi fallback theo provider.
- `_token_present(provider, settings)` — kiểm tra biến môi trường key tương ứng có giá trị.
- `_socket_status(url_or_uri)` — mở `socket.create_connection` với timeout 1.5s; suy luận port nếu URL không có.

## Data flow
Inputs → `Settings` (object cấu hình toàn cục từ `config.py`).

Steps:
1. Gọi `validate_settings(settings)` (từ `config_validation.py`); bắt mọi `Exception` thành `validation_error` để `ok=False` thay vì làm crash request.
2. Build status cho `embedding` và `extraction`, và `agent` nếu `settings.AGENT_PROVIDER` được set (model fallback `AGENT_MODEL or EXTRACTION_MODEL`).
3. Với mỗi provider: xác định `token_present`, resolve `base_url`, và set `reachable`:
   - `ollama`, hoặc base_url bắt đầu bằng `http://` (TEI, vLLM): TCP-probe base_url thật.
   - còn lại: `reachable = None` (không probe các SaaS endpoint).
4. Probe infra: luôn `elasticsearch` và `postgres`; thêm `redis` nếu `REDIS_URL` set, `reranker` nếu dùng TEI.
5. Trả dict (không raise — quyết định HTTP status do caller `main.py` lo).

Outputs → JSON dict (ở trên).

Upstream caller: `main.py`. Downstream dependencies: `src.agentrag.config.Settings`, `src.agentrag.config_validation.validate_settings`, và stdlib `socket` / `urllib.parse.urlparse`. Module này **không** phụ thuộc vào agent/retrieval/ingestion — đứng độc lập.

## Config
Đọc (không ghi) các field sau từ `src/agentrag/config.py::Settings`:

| Nhóm | Settings được đọc |
|---|---|
| Embedding | `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_BASE_URL` |
| Extraction | `EXTRACTION_PROVIDER`, `EXTRACTION_MODEL`, `EXTRACTION_BASE_URL` |
| Agent (optional) | `AGENT_PROVIDER`, `AGENT_MODEL`, `AGENT_BASE_URL` |
| Token keys | `OPENAI_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`, `OLLAMA_API_KEY` |
| Base-url fallback | `OLLAMA_BASE_URL`, `HF_OPENAI_BASE_URL` (gemini dùng URL hard-coded `https://generativelanguage.googleapis.com/v1beta/openai/`) |
| Infra | `ELASTICSEARCH_URL`, `POSTGRES_HOST`, `POSTGRES_PORT`, `REDIS_URL`, `RETRIEVAL_RERANK_TEI_URL` |

## Gotchas
- **`reachable=None` không phải lỗi.** API trên internet không được probe; `None` nghĩa là "chưa kiểm tra".
- **`token_present` chỉ kiểm tra biến môi trường có giá trị — không validate token đúng/sai.** Token rác vẫn báo `True`.
- **TCP probe ≠ health thật.** `_socket_status` chỉ mở socket; ES/Redis có thể bắt port nhưng vẫn unhealthy ở tầng ứng dụng. Timeout 1.5s/host nên endpoint có thể chậm ~vài giây nếu nhiều host down.
- **`ok` chỉ phản ánh `validate_settings`**, không phản ánh `reachable`. Một provider unreachable vẫn cho `ok=True` (miễn cấu hình hợp lệ); chỉ validation error mới làm `ok=False` → `main.py` trả HTTP 400.
- **Port inference**: `_socket_status` suy ra port từ scheme (http→80, https→443, bolt/neo4j→7687). Scheme lạ + không có port → `{"reachable": None, "error": "could not infer port"}` (hiện chưa có caller neo4j/bolt, nhánh đó là dự phòng).
- Provider chưa biết trong `_token_present` mặc định trả `False` (không có nhánh → mọi provider ngoài 4 cái đã liệt kê đều coi như thiếu token).
