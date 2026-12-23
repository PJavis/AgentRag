# mcp — expose AgentRag retrieval as Model Context Protocol tools

## Mục đích / Purpose
Phơi bày (expose) khả năng cốt lõi của AgentRag — **hybrid retrieval** — dưới dạng MCP tools để các MCP-compatible client (Claude Desktop, Claude Code, MCP Inspector, ...) gọi vào. Module mount một `FastMCP` app vào FastAPI tại `/mcp` qua **streamable HTTP transport**. Nó là một lớp adapter mỏng: không chứa business logic riêng, chỉ wrap các service hiện có và áp `SecurityService.filter_tool_results` lên mọi tool response.

## Plane
**Transport adapter**, giống `adapter/`: tool `search` gọi `KnowledgeService`.

## Key files
| File | Responsibility |
|---|---|
| `app.py` | `FastMCP("AgentRag")` instance + 1 tool function (`search`) decorated với `@mcp.tool()`. Đây là entrypoint thực tế được mount vào FastAPI. Services lazy-init qua singleton dict `_svc` / helper `_services()`. |
| `__init__.py` | Rỗng (chỉ đánh dấu package). |

## Public interface
- **`app.mcp`** — đối tượng `FastMCP`. Được mount trong `main.py`:
  ```python
  from src.agentrag.mcp.app import mcp
  app.mount("/mcp", mcp.streamable_http_app())   # main.py:17,52
  ```
  Endpoint: `http://localhost:8000/mcp/mcp`. Một tool đăng ký:
  - `search(query: str, document_title: str | None = None, top_k: int = 5) -> str`

  Trả về **JSON string** (`json.dumps(..., ensure_ascii=False)`), không phải dict — vì MCP tool output là text.

Module **không** đi qua `ServiceContainer` DI — nó tự khởi tạo `KnowledgeService`, `SecurityService`.

## Data flow
**Tool `search`:**
MCP client → `search()` → `_services()` → `KnowledgeService.bootstrap_search(query, document_title, top_k)` (hybrid BM25 + dense + graph, kèm rerank; không có HyDE vì MCP không truyền LLM gateway) → `SecurityService.filter_tool_results(tool_output, document_title)` → ánh xạ mỗi result thành `{content, document_title, section_path, content_hash, score}` (score = `r["score"]` hoặc fallback `r["rrf_score"]`) → JSON string `{query, results: [...]}`.

**Upstream callers:** bất kỳ MCP client nào nối tới `/mcp`. **Downstream deps:** `services.KnowledgeService`, `services.SecurityService`.

## Config
Module này **không đọc trực tiếp** bất kỳ `settings.*` flag nào. Hành vi retrieval (top_k mặc định `AGENT_TOOL_TOP_K`, ...) được quyết định bên trong các service được wrap, không phải ở đây.

## Gotchas
- **Lazy init:** services khởi tạo lần đầu khi tool được gọi, không phải lúc import/mount — tránh mở kết nối DB/ES nếu MCP không bao giờ được dùng.
- **`top_k`:** `app.py` mặc định `5`; nhưng `KnowledgeService.bootstrap_search` coi `top_k=None`/falsy → dùng `settings.AGENT_TOOL_TOP_K`. Giá trị `top_k` truyền vào không phải lúc nào cũng là số chunk cuối cùng.
- **Security filter luôn áp dụng** lên kết quả `search`; nếu `document_title=None` thì không lọc gì.

## Sử dụng / Usage
Claude Code / Claude Desktop (`.mcp.json` hoặc `~/.claude.json`):
```json
{ "mcpServers": { "agentrag": { "type": "http", "url": "http://localhost:8000/mcp/mcp",
    "headers": { "Authorization": "Bearer <JWT hoặc OPEN_NOTEBOOK_PASSWORD>" } } } }
```
`/mcp` cần bearer token như mọi route gốc (khi `AUTH_ENABLED=true`); thiếu token → 401.
MCP Inspector:
```bash
npx @modelcontextprotocol/inspector http://localhost:8000/mcp/mcp
```
