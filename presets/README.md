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

A preset with another embedding model needs new vectors: delete the search index and ingest the
documents again. The API refuses to start when the vector size does not match the index, but two
models with the same size (768: `nomic-embed-text`, `agentrag-embed-v1`) cannot be told apart.
