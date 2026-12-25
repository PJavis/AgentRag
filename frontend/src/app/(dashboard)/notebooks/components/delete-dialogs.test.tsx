import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactElement } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import type { NoteResponse, SourceListResponse } from '@/lib/types/api'
import { NotebookDeleteDialog } from './NotebookDeleteDialog'
import { NotesColumn } from './NotesColumn'
import { SourcesColumn } from './SourcesColumn'

const push = vi.hoisted(() => vi.fn())
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push }), usePathname: () => '/', useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
// The menu of a card opens with a pointer, which jsdom does not have.
vi.mock('@/components/ui/dropdown-menu', () => ({
  DropdownMenu: 'div', DropdownMenuTrigger: 'div', DropdownMenuContent: 'div', DropdownMenuSeparator: 'hr',
  DropdownMenuItem: ({ onClick, children }: { onClick?: () => void; children: ReactElement }) => <button onClick={onClick}>{children}</button>,
}))

let asked: string[]
let answer: () => void
let stored: unknown = []

beforeEach(() => {
  asked = []
  push.mockClear()
  apiClient.defaults.adapter = async (config) => {
    const ok = { status: 200, statusText: '', headers: {}, config, data: stored }
    if (config.method === 'get') return ok
    asked.push(`${config.method} ${config.url}`)
    await new Promise<void>((resolve) => { answer = resolve })
    return ok
  }
})

const sources = ['a', 'b'].map(id => ({ id, title: id, status: 'completed', topics: [] }) as unknown as SourceListResponse)
const notes = ['a', 'b'].map(id => ({ id, title: id, content: '', updated: '2026-12-24T08:00:00Z' }) as unknown as NoteResponse)

// The dialog for the second one closed by itself when the server had deleted the first.
it.each([
  { what: 'delete a source', item: 'sources.deleteSource', confirm: 'common.delete', page: <SourcesColumn sources={sources} isLoading={false} notebookId="n" /> },
  { what: 'take a source out of the notebook', item: 'sources.removeFromNotebook', confirm: 'common.remove', page: <SourcesColumn sources={sources} isLoading={false} notebookId="n" /> },
  { what: 'delete a note', item: 'notebooks.deleteNote', confirm: 'common.delete', page: <NotesColumn notes={notes} isLoading={false} notebookId="n" /> },
])('$what: the dialog stays open for the next one', async ({ item, confirm, page }) => {
  render(<QueryClientProvider client={new QueryClient()}>{page}</QueryClientProvider>)
  const choose = (n: number) => fireEvent.click(screen.getAllByRole('button', { name: item, hidden: true })[n])

  choose(0)
  fireEvent.click(screen.getByRole('button', { name: confirm }))
  await waitFor(() => expect(asked).toHaveLength(1))
  choose(1)
  expect(screen.getByRole('alertdialog')).toBeTruthy()
  await act(async () => { answer(); await new Promise((r) => setTimeout(r, 20)) })

  await waitFor(() => expect(screen.getByRole('button', { name: confirm })).toBeEnabled())
  fireEvent.click(screen.getByRole('button', { name: confirm }))
  await waitFor(() => expect(asked).toHaveLength(2))
  expect(asked[1]).toBe(asked[0].replace(/a$/, 'b'))
})

const notebook = (props = {}) => <NotebookDeleteDialog open onOpenChange={() => {}} notebookId="n" notebookName="N" {...props} />

// It said that one document would be deleted, and three were.
it('names what the notebook holds now, not at the last opening', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { staleTime: 5 * 60 * 1000 } } })
  const page = (open: boolean) => <QueryClientProvider client={client}>{notebook({ open })}</QueryClientProvider>
  stored = { note_count: 0, exclusive_source_count: 0, shared_source_count: 0 }
  const { rerender } = render(page(true))
  expect(await screen.findByText('notebooks.deleteNotebookNoSources')).toBeTruthy()

  rerender(page(false))
  stored = { note_count: 0, exclusive_source_count: 3, shared_source_count: 0 }
  rerender(page(true))
  expect(screen.queryByText('notebooks.deleteNotebookNoSources')).toBeNull()
  expect(screen.getByRole('button', { name: 'common.delete' })).toBeDisabled()
  expect(await screen.findByText('notebooks.deleteNotebookExclusiveSources')).toBeTruthy()
})

it.each([
  ['goes back to the list when the notebook is deleted', false, [['/notebooks']]],
  ['leaves somebody alone who has gone on to another page meanwhile', true, []],
])('%s', async (_, leaves, went) => {
  const { unmount } = render(<QueryClientProvider client={new QueryClient()}>{notebook({ redirectAfterDelete: true })}</QueryClientProvider>)
  await waitFor(() => expect(screen.getByRole('button', { name: 'common.delete' })).toBeEnabled())
  fireEvent.click(screen.getByRole('button', { name: 'common.delete' }))
  await waitFor(() => expect(asked).toHaveLength(1))
  if (leaves) unmount()
  await act(async () => { answer(); await new Promise((r) => setTimeout(r, 20)) })
  expect(push.mock.calls).toEqual(went)
})
