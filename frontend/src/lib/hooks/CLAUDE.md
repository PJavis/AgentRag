# Hooks Module

React hooks for API data fetching, state management, and complex workflows (chat, streaming, file handling).

## Key Components

- **Query hooks** (`useNotebookSources`, `useSources`): TanStack Query wrappers for source data with infinite scroll and refetch strategies
- **Mutation hooks** (`useCreateSource`, `useDeleteSource`, `useRetrySource`): Server mutations with toast notifications and cache invalidation
- **Chat hooks** (`useNotebookChat`, `useSourceChat`): how each chat sends a question and reads its answer. The conversations, the running answer, Stop and Retry are the same in both and live in `useConversations`
- **Streaming hooks** (`useAsk`): SSE parsing for multi-stage Ask workflows (strategy → answers → final answer)
- **Model hooks** (`useModels`, `useModelDefaults`): the models in use, read only; `useTransformations`: the saved prompts
- **Utility hooks** (`useToast`, `useAuth`): UI state and auth checking
- **i18n hook** (`useTranslation`): Thin wrapper around react-i18next with `t('section.key')` pattern and language switching

## Important Patterns

- **TanStack Query integration**: All data hooks use `useQuery`/`useMutation` with `QUERY_KEYS` for cache consistency
- **Local turn**: `useConversations` keeps the last question of each conversation and its answer in `chat-turns-store` until the server's list has them; `messagesOnScreen` joins the two. Not in the component: an answer goes on, with Stop, while the reader is in another conversation or on another page
- **Cache invalidation**: Broad invalidation of query keys on mutations (e.g., `['sources']` catches all source queries)
- **Auto-refetch on return**: `refetchOnWindowFocus: true` on frequently-changing data (sources, notebooks)
- **Editors** (`use-editor.ts`, for notes and transformations): `showSaved` gives the answer of a save to the editor, unless it has a newer text; while `useIsSaving`, its fields are locked, also in a window that was opened after the save began
- **Manual refetch controls**: Hooks return `refetch()` for parent components to trigger refresh
- **SSE streaming pattern**: `useAsk` manually parses newline-delimited JSON from `/api/search/ask`; handles incomplete buffers
- **Following an upload**: a list of sources asks again every 3s while one of its sources is `processing` (one request for the whole list), and `useIngestProgress` refreshes the lists after live events, at most once a second. Both count towards the user's request limit, so no card asks for itself
- **What a question searches**: `useNotebookChat` sends the un-ticked sources; the server searches the rest of the notebook, also what the page has not loaded. A quick summary sends the id of its source instead. Notes are not searched
- **i18n pattern**: `useTranslation` returns standard react-i18next `t` function; access translations via `t('section.key')`

## Key Dependencies

- `@tanstack/react-query`: Data fetching and caching
- `sonner`: Toast notifications
- `@/lib/api/*`: API module exports (sourcesApi, chatApi, searchApi, etc.)
- `@/lib/types/api`: TypeScript response types
- Zustand stores: `useAuthStore`, modal managers

## How to Add New Hooks

1. **Data queries**: Create `useQuery` hook wrapping API call; use `QUERY_KEYS.entityName(id)` for cache key
2. **Mutations**: Create `useMutation` hook with `onSuccess` cache invalidation + toast feedback
3. **Complex state**: Use `useState` + callbacks for local state (see `useAsk`, `useNotebookChat`)
4. **Return shape**: Export object with both state and action functions for composability

## Important Quirks & Gotchas

- **Cache invalidation breadth**: Invalidating `['sources']` affects ALL source queries; be precise if performance matters
- **Late results in chat**: Bring them to the screen through what `ask` hands to the request, or the `update` that `startTurn` returns; both ignore a turn that another one has replaced
- **SSE buffer handling**: `useAsk` keeps incomplete lines in buffer between reads; incomplete JSON silently skipped
- **Model override timing**: `useConversations` keeps a model that is picked before there is a conversation, and gives it to the first one
- **Pagination cursor**: `useNotebookSources` uses offset-based pagination; `nextOffset` calculated from page size
- **Keyboard trap in dialogs**: Some hooks manage modal state; ensure Dialog/Modal components handle escape key properly
- **Form data handling**: source creation converts JSON fields to strings in FormData
- **useTranslation**: Thin wrapper preserving `setLanguage` with language change events for `LanguageLoadingOverlay`

## Testing Patterns

```typescript
// Mock API
const mockApi = {
  list: vi.fn().mockResolvedValue([...])
}

// Test hook with QueryClientProvider + wrapper
render(<Component />, { wrapper: QueryClientProvider })

// Assert mutations trigger cache invalidation
await waitFor(() => expect(queryClient.invalidateQueries).toHaveBeenCalled())
```
