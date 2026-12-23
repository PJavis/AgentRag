import { act, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import NotebookPage from './page'

const view = vi.hoisted(() => ({ desktop: true }))
const columns = vi.hoisted(() => ({ sources: vi.fn(), chat: vi.fn() }))
vi.mock('next/navigation', () => ({ useParams: () => ({ id: 'n' }) }))
vi.mock('@/lib/hooks/use-media-query', () => ({ useIsDesktop: () => view.desktop }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebook: () => ({ data: { id: 'n', name: 'N' }, isLoading: false }) }))
vi.mock('@/lib/hooks/use-sources', () => ({ useNotebookSources: () => ({ sources: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-notes', () => ({ useNotes: () => ({ data: [], isLoading: false }) }))
vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: React.ReactNode }) => children }))
vi.mock('../components/NotebookHeader', () => ({ NotebookHeader: () => null }))
vi.mock('../components/NotesColumn', () => ({ NotesColumn: () => null }))
vi.mock('../components/SourcesColumn', () => ({ SourcesColumn: (props: object) => { columns.sources(props); return <p>sources</p> } }))
vi.mock('../components/ChatColumn', () => ({ ChatColumn: (props: object) => { columns.chat(props); return <p>chat</p> } }))

beforeEach(() => { columns.sources.mockClear(); columns.chat.mockClear() })

it.each([false, true])('mounts one chat (desktop: %s)', (desktop) => {
  view.desktop = desktop
  render(<NotebookPage />)
  expect(screen.getAllByText('chat')).toHaveLength(1)
})

it('sends a quick summary from the source menu to the chat, on a desktop too', () => {
  view.desktop = true
  render(<NotebookPage />)
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('Phác đồ'))
  expect(columns.chat.mock.lastCall![0].pendingMessage.text).toContain('Phác đồ')
})

it('shows the chat after a quick summary on a phone', () => {
  view.desktop = false
  render(<NotebookPage />)
  act(() => screen.getAllByRole('tab')[0].dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 })))
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('Phác đồ'))
  expect(columns.chat.mock.lastCall![0].pendingMessage.text).toContain('Phác đồ')
})
