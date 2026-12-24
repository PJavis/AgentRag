import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import NotebookPage from './page'

const columns = vi.hoisted(() => ({ sources: vi.fn(), chat: vi.fn() }))
vi.mock('next/navigation', () => ({ useParams: () => ({ id: 'n' }) }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebook: () => ({ data: { id: 'n', name: 'N' }, isLoading: false }) }))
vi.mock('@/lib/hooks/use-sources', () => ({ useNotebookSources: () => ({ sources: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-notes', () => ({ useNotes: () => ({ data: [], isLoading: false }) }))
vi.mock('@/components/layout/AppShell', () => ({ AppShell: ({ children }: { children: React.ReactNode }) => children }))
vi.mock('../components/NotebookHeader', () => ({ NotebookHeader: () => null }))
vi.mock('../components/NotesColumn', () => ({ NotesColumn: () => null }))
vi.mock('../components/SourcesColumn', () => ({ SourcesColumn: (props: object) => { columns.sources(props); return <p>sources</p> } }))
vi.mock('../components/ChatColumn', () => ({ ChatColumn: (props: object) => { columns.chat(props); return <textarea aria-label="chat" /> } }))

// The width of the window, for whoever asks. Styles do not work here.
const view = { desktop: false, listeners: new Set<() => void>() }
window.matchMedia = vi.fn(() => ({
  get matches() { return view.desktop },
  addEventListener: (_: string, listener: () => void) => view.listeners.add(listener),
  removeEventListener: (_: string, listener: () => void) => view.listeners.delete(listener),
})) as unknown as typeof window.matchMedia
const resize = (desktop: boolean) => act(() => {
  view.desktop = desktop
  view.listeners.forEach(changed => changed())
})
const open = (tab: number) => fireEvent.mouseDown(screen.getAllByRole('tab')[tab], { button: 0 })

beforeEach(() => { view.desktop = false; columns.sources.mockClear(); columns.chat.mockClear() })

it('keeps what the chat holds when another tab is open or the window changes its width', () => {
  render(<NotebookPage />)
  fireEvent.change(screen.getByLabelText('chat'), { target: { value: 'half a question' } })
  open(0)
  open(2)
  expect(screen.getByLabelText('chat')).toHaveValue('half a question')
  resize(true)
  expect(screen.getByLabelText('chat')).toHaveValue('half a question')
})

it('shows the chosen column on a phone and hides the others', () => {
  render(<NotebookPage />)
  const hidden = () => ['chat', 'sources'].map(column =>
    (column === 'chat' ? screen.getByLabelText('chat') : screen.getByText('sources')).closest('.hidden') !== null)
  expect(hidden()).toEqual([false, true])
  open(0)
  expect(hidden()).toEqual([true, false])
})

it('sends a quick summary from the source menu to the chat, on a desktop too', () => {
  view.desktop = true
  render(<NotebookPage />)
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('Phác đồ'))
  expect(columns.chat.mock.lastCall![0].pendingMessage.text).toContain('Phác đồ')
})

it('shows the chat after a quick summary on a phone', () => {
  render(<NotebookPage />)
  open(0)
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('Phác đồ'))
  expect(columns.chat.mock.lastCall![0].pendingMessage.text).toContain('Phác đồ')
})
