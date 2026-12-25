# ingestion — đưa tài liệu vào PG + ES (parse → chunk → embed → index)

## Mục đích / Purpose
Entry point duy nhất để nạp dữ liệu vào hệ thống. `ingest_folder()` quét một thư
mục, parse từng file theo định dạng, chunk thành 2 lớp (search + graph), embed lớp
search, rồi lưu **PostgreSQL `segments`** (durable spine) + **Elasticsearch
`agentrag_segments`** (retrieval projection). Sau đó kích hoạt StructMem/KG
extraction (sync trực tiếp hoặc async qua ARQ). Đây là nơi các tính năng RAG mới
(Contextual Retrieval, RAPTOR, S5 section tagging, visual/CLIP embedding) cắm vào
*trước khi* embedding/indexing.

## Key files
| File | Responsibility |
|---|---|
| `pipeline.py` | `ingest_folder()` — orchestrator của toàn bộ workflow per-document |
| `ingest_lock.py` | `ingest_lock(source_id)` — mỗi file chỉ một ingest tại một thời điểm, trên mọi process (Postgres advisory lock) |
| `upload_jobs.py` | Ingest một upload từ UI (`run_upload_ingest`); tìm upload bị ngắt giữa chừng (`fail_interrupted_uploads`) |
| `contextualizer.py` | WS1 Contextual Retrieval — sinh 1 câu "situating context" / chunk (file-cached) |
| `raptor.py` | WS2 RAPTOR — cluster embeddings + summarize đệ quy → summary nodes |
| `section_tagger.py` | S5 — gán `system_tag` / `specialty_tag` / `canonical_terms` cho chunk |
| `connectors/folder.py` | `FolderConnector` — quét đệ quy, map extension → `source_type`, tính `content_hash` |
| `parsers/pdf_parser.py` | `PDFParser` — page-aware (PyMuPDF) + Tesseract/vision OCR escalation; page markers; `extract_images()` |
| `parsers/markitdown_parser.py` | `MarkItDownParser` — DOCX/PPTX/HTML → Markdown (không có page info) |
| `parsers/excel_parser.py` | `ExcelParser` — XLSX/XLS/CSV → markdown table hoặc CSV-for-SQL |
| `parsers/text_file.py` | `read_text()` — .md/.txt/.csv: UTF-8 (có hoặc không BOM), UTF-16 có BOM; encoding khác → lỗi, không đoán |
| `parsers/image_parser.py` | `ImageParser` — mô tả ảnh qua Vision LLM (standalone + PDF-extracted) |
| `parsers/audio_parser.py` | `AudioParser` — Whisper transcription (faster-whisper / OpenAI) với timestamp markers |
| `chunkers/hybrid_chunker.py` | `HybridChunker` — split theo heading/paragraph/token; strip page markers → `page_start/page_end` |
| `embedders/base.py` | `BaseEmbeddingProvider` — interface + LRU cache + batch loop |
| `embedders/factory.py` | `build_embedding_provider(settings)` — chọn provider theo `EMBEDDING_PROVIDER` |
| `embedders/{openai,gemini,hf_inference}_embedder.py` | Concrete text embedders |
| `embedders/visual_embedder.py` | `VisualEmbedder` — CLIP text↔image singleton (P0.2 visual retrieval) |
| `stores/postgres_store.py` | `PostgresStore` — upsert Document + Segment, content_hash dedupe, skeleton-fill |
| `stores/elasticsearch_store.py` | `ElasticsearchStore` — index + search segments/entities/relationships/StructMem-memory |

## Public interface
- **`ingest_folder(folder_path, graph_ingest_mode=None, user_id=None) -> dict`**
  (`pipeline.py`) — hàm chính. Gọi trực tiếp (không qua ServiceContainer). Upstream:
  `adapter/routers/sources.py` (background task sau upload) và `eval/freshness.py`.
  Trả về report `{status, ingested, failed, total, stopped_by, graph_ingest_mode, chunking, timings_ms_totals, documents[]}`.
  Một file lỗi không dừng cả thư mục: file đó có `status="failed"` + `skip_reason`, các file sau vẫn
  chạy. `status` chung = `success` | `partial` (có file lỗi) | `failed` (mọi file đều lỗi). Riêng khi
  embedding server hoặc Elasticsearch không kết nối được (`_SERVER_AWAY`) thì dừng ngay và ghi
  `stopped_by`: đọc tiếp chỉ tốn tiền OCR.
- **`ElasticsearchStore`** (`stores/elasticsearch_store.py`) — KHÔNG chỉ dùng khi
  ingest. Đây là search backend cho retrieval: `sparse_search` / `dense_search` /
  `hybrid_search` (RRF fuse), `visual_search` (kNN trên `image_embedding`),
  `search_entries` / `search_synthesis` (StructMem), `fetch_all_segments` (whole-doc
  summary). Readers: `retrieval/elasticsearch_retriever.py`,
  `generation/summary_service.py`, `generation/mindmap_service.py`. Có shared
  process-wide client; `close_shared_es_client()` được gọi từ FastAPI lifespan shutdown.
- **`PostgresStore.save_document_and_segments(session, doc_data, chunks, project_id=None, document_id=None)`**
  → `(doc_id, status)` với `status ∈ {ingested, replaced, skipped, deleted}` (pipeline báo `replaced` là `ingested` + `"replaced": true`; và đường `retry`/`failed`
  do pipeline xử lý). PG là source of truth cho full-text reconstruction + tool API.
  `document_id` = skeleton của upload: chỉ điền vào đúng dòng đó. Dòng không còn → `deleted`,
  không lưu gì.
- Parsers/chunkers/embedders được `pipeline.py` import & dựng trực tiếp (không qua
  Protocol). Embedders tuân `BaseEmbeddingProvider.embed(texts) -> list[list[float]]`.

## Data flow
```
ingest_folder(folder_path, graph_ingest_mode)
  mode = graph_ingest_mode or settings.STRUCTMEM_INGEST_MODE
  FolderConnector.list_documents()        → [{source_id, title, file_path, content_hash, source_type}]
  for each doc, trong ingest_lock(source_id):
    ── PostgresStore.unchanged_document()  → file đã index, hash không đổi: skipped → next doc
    ── parse theo source_type ──
      image  → ImageParser.parse()            (skip nếu VISION_PROVIDER=None)
      pdf    → PDFParser.parse() (+ extract_images() nếu vision bật)
      word   → MarkItDownParser.parse()
      excel/csv → ExcelParser.parse(mode=EXCEL_INGEST_MODE)
      audio  → AudioParser.parse()            (Whisper)
      markdown → text_file.read_text()        (.md, .txt)
    ── HybridChunker (search: SEARCH_CHUNK_*) → chunk < 80 chars gộp vào chunk sau (PDF: drop) ──
    ── HybridChunker (graph: STRUCTMEM_CHUNK_*) → chunks_graph (cho StructMem) ──
    ── [TAGGING_ENABLED]            SectionTagger.tag_chunk  → system/specialty/canonical
    ── [CONTEXTUAL_RETRIEVAL_ENABLED] Contextualizer         → chunk["context_text"]
    ── embed: _embed_input_for_chunk(c) → embedder.embed()   → chunk["embedding"]
    ── PostgresStore.save_document_and_segments() → (doc_id, status)
    ── ElasticsearchStore.index_segments(chunks_search)
    ── [RAPTOR_ENABLED] RaptorBuilder.build() → index summary nodes
    ── mode=sync : StructMemService.sync_chunks() + index_structmem_views() → graph_status=done
       mode=async: graph_status="searchable" → enqueue ARQ "graph_ingest"
                   (+ cache parsed text vào STRUCTMEM_CACHE_DIR/parsed/)
    ── pending PDF vision images (async) → enqueue ARQ "vision_extract" (một job mỗi version)
```
Downstream phụ thuộc: `graph/structmem_service.py`, `graph/structmem_sync.py`,
`worker/pool.py` (ARQ enqueue `graph_ingest` / `vision_extract`),
`services/llm_gateway.py`, `database/models.py` (`Document`, `Segment`, `Project`),
`ontology/resolver.py`, `common/progress.py` (publish "searchable" event).

## Embed-input vs cited content
`_embed_input_for_chunk(chunk)` quyết định text đem đi embed + BM25: nếu WS1 sinh
`context_text` thì embed `f"{context_text}\n\n{content}"`, ngược lại dùng `content`
thô. **`content` gốc luôn là cái được cite** — context chỉ giúp findability, không lộ
ra citation. ES lưu cả `content` và `context_text`; `sparse_search` boost
`context_text^1.5`.

## Config
Đọc từ `src/agentrag/config.py` (`settings.*`):

| Key | Default | Vai trò |
|---|---|---|
| `STRUCTMEM_INGEST_MODE` | `async` | `sync`=chờ StructMem xong; `async`=enqueue ARQ (mark "searchable" ngay) |
| `SEARCH_CHUNK_MAX_TOKENS` / `_OVERLAP_TOKENS` | `512` / `64` | Lớp search chunks |
| `SEARCH_CHUNK_BY_PARAGRAPH` | `True` | Split theo đoạn thay vì cắt cứng token |
| `STRUCTMEM_CHUNK_MAX_TOKENS` / `_OVERLAP_TOKENS` | `1536` / `128` | Lớp graph/StructMem chunks |
| `CHUNK_TOKENIZER_MODEL` | `text-embedding-3-large` | tiktoken model (fallback `cl100k_base` / `SimpleTokenizer`) |
| `EMBEDDING_PROVIDER` | `hf_inference` | `openai`/`gemini`/`hf_inference`/`ollama` |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-large-instruct` | Model embedding |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size (cũng cap concurrency của Contextualizer) |
| `EXCEL_INGEST_MODE` | `markdown` | `markdown` hoặc `sql` |
| `TAGGING_ENABLED` | `True` | Bật SectionTagger (S5 domain tags) |
| `STRUCTMEM_INDEX` | `agentrag_memory_doc` | Index hợp nhất entry+synthesis (discriminator `kind`) |
| `STRUCTMEM_CACHE_DIR` | `.cache/agentrag/extract` | Cache parsed text cho ARQ worker (`/parsed/`) |
| `ELASTICSEARCH_INDEX_NAME` | `agentrag_segments` | Index segment retrieval |
| **PDF / OCR** | | |
| `PDF_OCR_VISION_FALLBACK` | `True` | Cho phép gửi page ảnh qua VISION_PROVIDER khi text-layer mỏng |
| **Vision images** | | |
| `VISION_PROVIDER` / `VISION_MODEL` | `None` | `None`=bỏ qua image parsing hoàn toàn |
| `VISION_INGEST_MODE` | `async` | `sync`=describe inline (block); `async`=ARQ `vision_extract` |
| `IMAGE_STORAGE_DIR` | `data/images` | Lưu ảnh extract; `IMAGE_MIN_SIZE_BYTES=5000` skip icon |
| `ORIGINALS_DIR` | `data/originals` | Giữ bytes gốc cho nút "Open original" |
| **Visual / CLIP** | | |
| `VISUAL_EMBEDDING_ENABLED` | `True` | Bật CLIP `image_embedding` + `visual_search` |
| `VISUAL_EMBEDDING_MODEL` / `_DIMS` / `_DEVICE` | `clip-ViT-B-32-multilingual-v1` / `512` / `auto` | CLIP model |
| **Audio** | | |
| `AUDIO_TRANSCRIBE_PROVIDER` | `faster_whisper` | `faster_whisper` (local) hoặc `openai` |
| `AUDIO_WHISPER_MODEL` / `_LANGUAGE` | `small` / `None` | `None`=auto-detect; `vi` ép tiếng Việt |
| **Contextual Retrieval (WS1)** | | |
| `CONTEXTUAL_RETRIEVAL_ENABLED` | `False` | Bật Contextualizer trước embed |
| `CONTEXTUAL_RETRIEVAL_TASK` | `contextualize` | LLM task key (model-map) |
| `CONTEXTUAL_MAX_DOC_CHARS` | `48000` | Clip doc đưa vào system prompt (cache prefix) |
| `CONTEXTUAL_CACHE_DIR` | `.cache/agentrag/context` | File cache `(sig, doc_hash, chunk_hash)` |
| **RAPTOR (WS2)** | | |
| `RAPTOR_ENABLED` | `False` | Bật RaptorBuilder sau khi index leaf segments |
| `RAPTOR_MAX_LEVELS` / `_MIN_LEAVES` / `_CLUSTER_SIZE` | `3` / `8` / `5` | Tham số cây |
| `RAPTOR_SUMMARY_TASK` | `raptor_summary` | LLM task key |

## Recent additions (2026-06)
Tất cả mặc định **OFF** trừ khi ghi chú khác — flag-gated, không đổi hành vi baseline.

- **WS1 Contextual Retrieval** (`contextualizer.py`, flag `CONTEXTUAL_RETRIEVAL_ENABLED`):
  chèn 1 câu situating-context / chunk vào `chunk["context_text"]` **trước embed**.
  Cả document đi vào *system prompt* (prefix ổn định → provider context-cache reuse),
  chỉ passage thay đổi. Kết quả file-cached keyed `(provider_sig, doc_hash, chunk_hash)`
  → backfill idempotent. ES lưu `context_text` (mapping mới) và boost nó trong
  `sparse_search`. Citation vẫn dùng `content` gốc.
- **WS2 RAPTOR** (`raptor.py`, flag `RAPTOR_ENABLED`): sau khi index leaf segments,
  `RaptorBuilder.build()` cluster embeddings (UMAP→GaussianMixture, fallback
  contiguous), summarize mỗi cluster bằng LLM, embed summary, đệ quy đến root. Summary
  nodes (`segment_type="raptor_summary"`, mang `node_level`, `child_ids`, domain tags
  union từ con) được append vào **cùng index `agentrag_segments`** qua `index_segments`.
- **S5 SectionTagger** (`section_tagger.py`, flag `TAGGING_ENABLED`, default **ON**):
  resolve `section_path` qua `ontology/resolver.py`, fallback `find_in_text()` trên
  content → `system_tag` / `specialty_tag` / `canonical_terms`. ES dùng làm `terms`
  filter cho domain routing (`_tag_filter_clauses`).
- **UI-signal shim**: ES segment mapping + `_normalize_hits` giờ expose `node_level`
  và `context_text` để citation downstream gắn được node-level (leaf vs RAPTOR summary)
  và context text vào UI.
- **Visual retrieval (P0.2)**: `embedders/visual_embedder.py` (CLIP) + cột
  `image_embedding` trên segment index + `ElasticsearchStore.visual_search()`. Gate
  `VISUAL_EMBEDDING_ENABLED`.

## Gotchas
- **Mọi PDF đi qua `PDFParser`**: PyMuPDF trước, trang nào quá ít chữ thì Tesseract, rồi vision LLM
  (`PDF_OCR_*`).
- **Page markers `\x00P{N}\x00`** là ký tự null không in được, embed trong full text.
  `HybridChunker._resolve_page_numbers` strip chúng + gán `page_start/page_end` rồi
  **recompute `content_hash`**. Đừng dedupe/so hash trước khi qua chunker.
- **Order bắt buộc**: tag → contextualize → embed. Embed phải chạy SAU contextualize
  (vì embed input gồm `context_text`) và RAPTOR phải chạy SAU khi leaf chunks đã có
  `embedding` (RAPTOR cluster trên `chunk["embedding"]`).
- **Async ≠ searchable-only ngay.** Ở `mode=async`, text segments đã vào PG+ES (chat
  trả lời được) nhưng `graph_status="searchable"`; StructMem/KG extract chạy ở async
  tail (ARQ → `enriching` → `done`). RAPTOR + contextualize vẫn chạy **inline** ngay
  cả async (chúng nằm trên đường chính của `ingest_folder`, không phải trong worker).
- **Dedupe & skeleton**: `PostgresStore` so `content_hash` cấp document. Hash trùng +
  đã extract → `"skipped"` trước khi parse/embed (bỏ qua cả ES re-index); đổi chunk
  size, contextual retrieval hay embedding model thì phải xóa document rồi ingest lại. Skeleton (`graph_status="pending"`,
  chưa có segment, tạo trước bởi `/sources` upload) hoặc doc `"failed"` → được
  populate/reset thay vì tạo mới. Doc `done`/`done_partial` mà không có segment nào (scan không
  mô tả được) cũng được ingest lại, trừ khi job `vision_extract` của nó còn chờ hoặc đang chạy. Hash khác → cập nhật
  document cũ tại chỗ: giữ id, owner, notebook và insight, thay toàn bộ segment. Upload cũ cũng dùng
  tên file trần làm `source_id`: nếu nhiều dòng trùng `source_id` thì file trong thư mục là dòng
  không có owner, document của người dùng để yên.
- **Mỗi file chỉ một ingest tại một thời điểm.** `ingest_folder` giữ `ingest_lock(source_id)` từ trước
  khi hỏi "file có đổi không" đến khi document có trạng thái cuối của lần chạy đó. Ingest thứ hai của
  cùng file chờ, rồi thấy file không đổi → `skipped`, không parse hay trả tiền lần nữa. Lock nằm trên
  connection riêng nên tự mất khi process chết. Không gọi `ingest_folder` khi đang giữ lock của một file
  trong thư mục đó: nó sẽ chờ chính mình.
- **Document có thể bị xoá trong lúc đang ingest.** Code nào ghi vào Elasticsearch cho một
  document thì khoá dòng đó trong lúc ghi (`document_service.locked_version`), hoặc sau khi ghi phải
  gọi `document_service.purge_if_deleted`: text ghi sau lệnh xoá sẽ nằm lại trong index mà không
  lệnh xoá nào tới được nữa. Một `select` thường không đủ: lệnh xoá dọn index trước rồi mới
  commit, đến lúc đó dòng vẫn còn; `purge_if_deleted` chờ lệnh xoá đó xong rồi mới trả lời.
- **ES index KHÔNG tự xoá khi lệch embedding dims.** `_recreate_index_if_dims_changed`
  raise `EmbeddingDimMismatch` (trước đây DROP index → một embedder sai là mất cả corpus).
  Đổi model có chủ đích: set `ES_ALLOW_INDEX_RECREATE_ON_DIM_CHANGE=true`, rồi re-ingest. CLIP `image_embedding` dims cố định
  `VISUAL_EMBEDDING_DIMS` (512), độc lập text dims.
- **StructMem index hợp nhất**: `entries_index_name` / `synthesis_index_name` chỉ là
  alias trỏ về `STRUCTMEM_INDEX` (`agentrag_memory_doc`); phân biệt entry/synthesis qua
  field `kind` lúc query, không phải index riêng.
- **Chunk < 80 chars không đứng riêng** ở lớp search: nó được gộp vào chunk kế tiếp (chunk cuối thì gộp
  ngược lại), vì một slide hay mục ngắn như "Chống chỉ định: eGFR < 30" cũng phải tìm được. Riêng PDF vẫn
  drop: text của nó không có heading, và corpus của `docs/eval` đã được cắt như vậy. Chỉ áp cho
  `chunks_search`, không áp `chunks_graph`.
- **File bảng:** header là dòng đầu có hơn một ô, dòng phía trên (tiêu đề, ghi chú) đứng thành text. Riêng
  bảng hai cột mà ô góc trống: text đó có tên cột duy nhất, nên đi kèm cả các phần sau của bảng, chừng nào
  mỗi dòng còn là một tên với một con số cùng kiểu. Sau một dòng khác có thể đã là bảng khác. CSV được đọc
  với dấu `;`, tab hoặc `,`, tuỳ dấu nào cho nhiều dòng cùng số cột nhất, không kể phần trong ngoặc kép:
  Excel tiếng Việt ghi `;` vì dấu phẩy là dấu thập phân. `.txt`, `.md`, `.csv` phải là UTF-8 hoặc UTF-16;
  bảng mã cũ bị từ chối.
