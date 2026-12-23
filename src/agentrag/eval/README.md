# eval — offline RAG quality evaluation harness (retrieval, answer, chunking, benchmarks)

## Mục đích / Purpose
Thư viện đo chất lượng RAG **offline**, chạy bởi scripts ngoài (`scripts/eval/*`), không phải đường đi request runtime. Nó cung cấp: (1) golden-dataset schema + generator, (2) DeepEval 5-metric harness, (3) RAGAS row mappers, (4) HuggingFace benchmark-dataset loaders, và (5) freshness probe (re-ingest → stale chunk phải bị fresh out-rank). Mục tiêu là cổng chất lượng (quality gates) trước khi merge/release, và ablation so sánh các flag RAG.

These are pure/async helper functions + dataclasses. They are imported by CLI runners in `scripts/eval/`; nothing in the serving path imports this package.

## Plane
**Offline tooling:** không phục vụ request, không đăng ký vào `ServiceContainer`, không đọc `settings.*`. Nó *gọi vào* các plane khác (retriever, llm_gateway, ingestion pipeline, ES client) thông qua các đối tượng được truyền vào từ caller.

## Key files
| File | Responsibility |
|------|----------------|
| `dataset.py` | `GoldenQuestion` / `GoldenDataset` dataclasses (load/save JSON ở `data/eval/<title>.json`) + `generate_golden_dataset(...)` — dùng LLM sinh QA pairs từ nội dung tài liệu. |
| `deepeval_metrics.py` | DeepEval harness cho 5 metric LLM-judged (`build_judge`, `build_metrics`, `score_cases`) + `METRIC_TARGETS` thresholds. Judge mặc định Gemini 2.5 Flash; chọn được deepseek/openai. |
| `ragas_eval.py` | Pure mappers `build_ragas_row(...)` / `extract_context_texts(...)` → RAGAS sample dict. **Không** import ragas/langchain (xem Gotchas). |
| `benchmark_datasets.py` | HF dataset loaders (`load_eval_examples`, `load_suite`) → `EvalExample`. Registry `DATASETS` (vn_bkai/vn_legal/en_covidqa/en_pubmedqa) + `SUITES` (vn/en/both). |
| `freshness.py` | `run_freshness_check()` — ingest v1(stale)→v2(fresh) cùng title, query, pass nếu fresh out-ranks stale. Có side-effect lên ES (eval metric #9). |
| `refusal.py` | `is_abstention(answer, citations)`, `is_hallucination(answer)`, `classify_refusal(answer, citations)` — phân loại 3 chiều phản hồi out-of-corpus (abstained / hedged_cited / hallucinated / empty). Cộng `group_contexts(contexts, group_size)` — gộp gold contexts thành multi-passage docs để ingest sinh nhiều chunk (kích hoạt RAPTOR + cross-passage distractors). |
| `__init__.py` | Rỗng — không re-export; import trực tiếp theo submodule. |

## Public interface
Tất cả truy cập là **direct import theo submodule** (không qua `ServiceContainer`, không qua Protocol). Dependency bên ngoài được **dependency-injected qua tham số** (caller dựng và truyền vào):

- `dataset.generate_golden_dataset(document_title, document_content, llm_gateway, n_questions=15, content_preview_chars=8000) -> GoldenDataset` — `llm_gateway` phải có `async json_response(system_prompt, user_prompt, task) -> (dict|list, latency)`.
- `dataset.GoldenDataset.load(path) / .save(path)`, `GoldenQuestion` dataclass.
- `deepeval_metrics.build_judge(provider="gemini", model=None, api_key=None)`, `build_metrics(judge)`, `score_cases(cases: list[CaseInput], judge) -> {"summary", "per_case"}`, `CaseInput`, `METRIC_TARGETS`.
- `ragas_eval.build_ragas_row(*, question, answer, context_items, ground_truth="") -> dict`, `extract_context_texts(context_items) -> list[str]`.
- `benchmark_datasets.load_suite(suite, n=30)`, `load_eval_examples(name, n=30)`, `normalize_row(...)`, `EvalExample`, `DATASETS`, `SUITES`.
- `freshness.run_freshness_check() -> {"pass", "fresh_rank", "stale_rank", "detail"}` — tự import `ingestion.pipeline.ingest_folder` và `retrieval.elasticsearch_retriever.ElasticsearchRetriever`.
- `refusal.is_abstention(answer, citations) -> bool`, `refusal.is_hallucination(answer) -> bool`, `refusal.classify_refusal(answer, citations) -> str` — phân loại phản hồi out-of-corpus; dùng `agent.service._has_uncertainty` nội bộ.
- `refusal.group_contexts(contexts, group_size) -> list[str]` — gộp danh sách gold contexts thành docs nhiều đoạn cho ingest; `group_size <= 0` giữ nguyên hành vi cũ.

Mọi report dataclass có `.as_dict()` để serialize ra JSON.

## Data flow
**Callers (scripts/eval/):**
- `run_benchmark.py` → `load_suite` (benchmark_datasets) + `build_judge`/`score_cases`/`CaseInput`/`METRIC_TARGETS` (deepeval) + `extract_context_texts` (ragas) + `run_freshness_check` (freshness) + `group_contexts` (refusal) = 9-metric benchmark. Cũng gọi `health.providers.collect_provider_health` làm preflight kiểm tra env trước khi chạy.
- `run_ablation.py` → subprocess sweep gọi `run_benchmark.py` một lần / cấu hình flag, đọc `METRIC_TARGETS` keys để tabulate.
- `run_ragas.py` → `GoldenDataset` + `build_ragas_row`, dump rows JSON cho `score_ragas.py` (venv riêng).

**Flow điển hình (run_benchmark):** load golden/HF examples → ingest `gold_contexts` vào ES → chạy agent `chat()` → đóng gói thành `CaseInput` (question, actual_output, expected_output, retrieval_context) → `score_cases` chạy 5 DeepEval metrics qua judge LLM → trả summary (mean / pass_rate / meets_target). Retrieval và answer metrics đọc shape result/packed_context mà retrieval + agent layers phát ra.

**Downstream deps:** retriever Protocol shape (`search`), llm gateway (`json_response`), ES client, `ingestion.pipeline`, `retrieval.elasticsearch_retriever`, các thư viện ngoài `deepeval` / `datasets` (HF).

## Config
**Module này KHÔNG đọc `settings.*` nào.** Đã verify: không có import `config`/`settings`/`ServiceContainer` trong package. Tham số (top_k, min_chars, judge provider/model/api_key) được truyền trực tiếp hoặc qua CLI args của runner. Các RAG flag (`CONTEXTUAL_RETRIEVAL_ENABLED`, `RAPTOR_ENABLED`, `CRAG_ENABLED`) được `scripts/eval/run_ablation.py` set qua **environment của subprocess con** — chúng tác động tới ingestion/agent đang được đo, không phải tới code eval. RAGAS judge/embedding config nằm ở `scripts/eval/score_ragas.py` (venv cô lập).

## Recent additions (2026-06)
Toàn bộ workstream RAG mới (Contextual Retrieval, RAPTOR, CRAG) được **đo từ bên ngoài** qua eval module này — eval code không tham chiếu trực tiếp các flag/đường đi đó, nhưng các file mới của module phục vụ chính việc đo chúng:
- `benchmark_datasets.py` — loaders 2 ngôn ngữ (VN sailor2 + EN ragbench), suites vn/en/both.
- `deepeval_metrics.py` — 5-metric judged harness (recall, precision, faithfulness, answer_correctness, citation_accuracy) với `METRIC_TARGETS`.
- `ragas_eval.py` — pure RAGAS row mappers, decoupled khỏi langchain.
- `freshness.py` — re-ingest freshness probe (metric #9).
Ablation matrix (`run_ablation.py`) re-ingest + re-score mỗi cấu hình flag để so sánh trung thực; `STRUCTMEM_INGEST_MODE=sync` được ép trong child để extraction hoàn tất trước khi chấm. (Tham chiếu commit gần đây: báo cáo benchmark VN+EN 06/06, so sánh StructMem/KG có-vs-không.)

## Gotchas
- **RAGAS venv split:** `ragas_eval.py` chỉ chứa pure mappers — KHÔNG import `ragas`/`langchain`. Lý do: RAGAS hard-require `langchain-core <0.3` xung đột với `langchain-core 1.x` của `langgraph`. Eval RAGAS là 2 bước: `run_ragas.py` (venv app) dump rows JSON → `score_ragas.py` (venv cô lập) chấm. Đừng thêm import ragas vào file này.
- **freshness.py có side-effect & cần live stack:** nó thực sự ingest 2 lần vào ES rồi query; phải đóng `retriever.store.client`. Chỉ chạy trên live stack, không phải CI.
- **`score_cases` nuốt lỗi judge per-case:** một metric lỗi (JSON judge fail, v.v.) ghi `"ERR:<Exception>"` cho case đó và bị loại khỏi mean — toàn run không crash, nhưng `n` của metric có thể nhỏ hơn số case. Kiểm tra `n` trong summary.
- **`load_eval_examples` skip rows thiếu question hoặc thiếu gold_contexts** — số example trả về có thể < `n` yêu cầu. Stream từ HF (cần mạng + `datasets`).
