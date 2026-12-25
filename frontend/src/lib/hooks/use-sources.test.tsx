import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { toast } from 'sonner'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { useDeleteNotebook } from './use-notebooks'
import { useCreateNote, useDeleteNote } from './use-notes'
import {
  useAddSourcesToNotebook, useCreateSource, useDeleteSource, useNotebookSources, useRemoveSourceFromNotebook,
} from './use-sources'

const { list, remove } = vi.hoisted(() => ({ list: vi.fn(), remove: vi.fn() }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/hooks/use-translation', () => ({
  useTranslation: () => ({ t: (key: string) => key === 'sources.alreadyThere' ? `${key} {title}` : key }),
}))
vi.mock('@/lib/api/sources', () => ({ sourcesApi: { list, delete: remove, create: remove } }))
vi.mock('@/lib/api/notebooks', () => ({ notebooksApi: { delete: remove, addSource: remove, removeSource: remove } }))
vi.mock('@/lib/api/notes', () => ({ notesApi: { delete: remove, create: remove } }))

const sources = (...states: string[]) => states.map((status, n) => ({ id: String(n), status }))
const wrapper = ({ children }: { children: ReactNode }) =>
  <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>

beforeEach(() => { vi.useFakeTimers(); list.mockReset() })
afterEach(() => { vi.useRealTimers() })

it('asks for the list again while a document is being read, one request for all of them', async () => {
  list.mockResolvedValue(sources(...Array(10).fill('processing'), 'completed'))
  const { result } = renderHook(() => useNotebookSources('n'), { wrapper })
  await act(() => vi.advanceTimersByTimeAsync(60_000))
  expect(list.mock.calls.length).toBeGreaterThan(10)
  expect(list.mock.calls.length).toBeLessThan(25)

  list.mockResolvedValue(sources('completed', 'failed'))
  await act(() => vi.advanceTimersByTimeAsync(10_000))
  expect(result.current.sources.map((s) => s.status)).toEqual(['completed', 'failed'])
  const asked = list.mock.calls.length
  await act(() => vi.advanceTimersByTimeAsync(60_000))
  expect(list.mock.calls.length).toBe(asked)
})

it('loads the next page after a reload that is under way, not instead of it', async () => {
  const stored = sources(...Array(150).fill('completed'))
  list.mockImplementation(({ limit, offset }) => {
    const rows = stored.slice(offset, offset + limit)
    return new Promise((resolve) => setTimeout(() => resolve(rows), 100))
  })
  const { result } = renderHook(() => useNotebookSources('n'), { wrapper })
  const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
  await wait(200)
  expect(result.current.sources).toHaveLength(100)

  stored.shift() // somebody deletes one, and the reader comes back to the page
  void result.current.refetch()
  await wait(50)
  void result.current.fetchNextPage() // at the end of the list
  await wait(300)
  expect(result.current.sources.map((s) => s.id)).toEqual(stored.map((s) => s.id))
})

// A source can have lost some of its passages by then, and the list says so.
it.each<[string, () => { mutateAsync: (what: never) => Promise<unknown> }, unknown]>([
  ['a source', useDeleteSource, 's'],
  ['a notebook and its sources', useDeleteNotebook, { id: 'n', deleteExclusiveSources: true }],
])('loads the lists again when the delete of %s is refused, too', async (_, useDelete, what) => {
  const client = new QueryClient()
  client.setQueryData(['sources', 'all'], {})
  remove.mockRejectedValue(new Error('refused'))
  const { result } = renderHook(useDelete, {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
  await act(() => result.current.mutateAsync(what as never).catch(() => {}))
  expect(client.getQueryState(['sources', 'all'])!.isInvalidated).toBe(true)
})

it.each<[string, () => { mutateAsync: (what: never) => Promise<unknown> }, unknown]>([
  ['a new source', useCreateSource, { type: 'text', notebooks: ['n'] }],
  ['a deleted source', useDeleteSource, 's'],
  ['a source of another notebook', useAddSourcesToNotebook, { notebookId: 'n', sourceIds: ['s'] }],
  ['a source taken out', useRemoveSourceFromNotebook, { notebookId: 'n', sourceId: 's' }],
  ['a new note', useCreateNote, { notebook_id: 'n' }],
  ['a deleted note', useDeleteNote, 'a'],
])('has the numbers on the cards of the notebooks counted again after %s', async (_, useChange, what) => {
  const client = new QueryClient(), cards = ['notebooks', { archived: false }]
  client.setQueryData(cards, [])
  remove.mockResolvedValue({ status: 'processing' })
  const { result } = renderHook(useChange, {
    wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  })
  await act(() => result.current.mutateAsync(what as never))
  expect(client.getQueryState(cards)!.isInvalidated).toBe(true)
})

// It said "queued" for the same file under another name, and nothing new ever came.
it.each([
  [{ title: 'Suy tim $& 2024', deduplicated: true }, 'sources.alreadyThere Suy tim $& 2024'],
  [{ title: 'Suy tim', status: 'processing' }, 'sources.sourceQueued'],
])('says whether a file is new or there already', async (answer, said) => {
  remove.mockResolvedValue(answer)
  const { result } = renderHook(useCreateSource, { wrapper })
  await act(() => result.current.mutateAsync({ type: 'upload' }))
  expect(vi.mocked(toast.success).mock.lastCall![0]).toBe(said)
})
