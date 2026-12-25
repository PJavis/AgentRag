# Tier presets

Model choices for common hardware and budgets.

| File | Profile |
|---|---|
| `tier-1.env` | CPU only, RAM ≥ 16 GB |
| `tier-2.env` | GPU 6–8 GB VRAM |
| `tier-3a.env` | GPU 16 GB VRAM (full feature set, qwen 7B + vision) |
| `tier-3b.env` | GPU 24 GB VRAM (qwen 14B/32B) |
| `tier-4.env` | Cloud API (OpenAI) |
| `tier-5.env` | 6 GB VRAM laptop + Gemini cloud |

```bash
make use-preset TIER=3a
```

This replaces the keys of the preset in `.env` and keeps every other line, such as passwords and
API keys. The old file stays next to it as `.env.bak-<time>`.

A preset with another embedding model needs new vectors. Delete the documents in the app while the
old model still runs, change the preset, then upload them again: an upload of a document that is
still listed is skipped. When the vector size changes too, also delete the three indexes
(`ELASTICSEARCH_INDEX_NAME`, `STRUCTMEM_INDEX`, `CHAT_MEMORY_INDEX`) before the API starts again; it
refuses to start and names those that do not fit. Two models with the same size (768:
`nomic-embed-text`, `agentrag-embed-v1`) cannot be told apart.
