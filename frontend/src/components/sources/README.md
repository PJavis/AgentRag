# Sources

- `AddSourceDialog` — a short wizard that adds one source or a batch: files or
  pasted text, a title, and the notebooks they belong to. Reading and embedding
  happen on the server afterwards; `useSourceStatus()` follows the status.
- `AddExistingSourceDialog` — links sources that are in the library already.
- `SourceCard` — one source in a list, with its status, menu and tick box.

```tsx
<AddSourceDialog open={open} onOpenChange={setOpen} defaultNotebookId={notebookId} />
```

The file types on offer are those the server reads: `SOURCE_TYPE_BY_EXT` in
`src/agentrag/ingestion/connectors/folder.py` (a test compares the two lists).
Pictures need `VISION_PROVIDER`.
