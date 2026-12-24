import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactElement } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { apiClient } from '@/lib/api/client'
import type { NoteResponse, SourceListResponse } from '@/lib/types/api'
import { NotesColumn } from './NotesColumn'
import { SourcesColumn } from './SourcesColumn'

vi.mock('next/navigation', () => ({
  useRouter: () => ({}), usePathname: () => '/', useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
// The menu of a card opens with a pointer, which jsdom does not have.
vi.mock('@/components/ui/dropdown-menu', () => ({
  DropdownMenu: 'div', DropdownMenuTrigger: 'div', DropdownMenuContent: 'div', DropdownMenuSeparator: 'hr',
  DropdownMenuItem: ({ onClick, children }: { onClick?: () => void; children: ReactElement }) => <button onClick={onClick}>{children}</button>,
}))

let asked: string[]
let answer: () => void

beforeEach(() => {
  asked = []
  apiClient.defaults.adapter = async (config) => {
    const ok = { status: 200, statusText: '', headers: {}, config, data: [] }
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
