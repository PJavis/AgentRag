import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import NotebookPage from './page'

const columns = vi.hoisted(() => ({ sources: vi.fn(), chat: vi.fn() }))
vi.mock('next/navigation', () => ({ useParams: () => ({ id: 'n' }) }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebook: () => ({ data: { id: 'n', name: 'N' }, isLoading: false }) }))
vi.mock('@/lib/hooks/use-sources', () => ({ useNotebookSources: () => ({ sources: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-notes', () => ({ useNotes: () => ({ data: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-translation', () => ({
  useTranslation: () => ({ t: (key: string) => key === 'chat.summaryRequest' ? 'Summarize "{title}"' : key }),
}))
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
// The chat and the sources
const hidden = () => [screen.getByLabelText('chat'), screen.getByText('sources')].map(column => !!column.closest('.hidden'))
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
  expect(hidden()).toEqual([false, true])
  open(0)
  expect(hidden()).toEqual([true, false])
})

it('hands quick summaries to the chat, one after the other and each source once', () => {
  render(<NotebookPage />)
  const summarize = (...source: string[]) => act(() => columns.sources.mock.lastCall![0].onQuickSummary(...source))
  const next = () => columns.chat.mock.lastCall![0].nextSummary
  expect(next()).toBeUndefined()
  summarize('a', 'Phác đồ')
  summarize('b', 'Liều dùng')
  summarize('a', 'Phác đồ')
  expect(next()).toEqual({ sourceId: 'a', text: 'Summarize "Phác đồ"' })
  act(() => columns.chat.mock.lastCall![0].onSummarySent())
  expect(next()).toEqual({ sourceId: 'b', text: 'Summarize "Liều dùng"' })
  act(() => columns.chat.mock.lastCall![0].onSummarySent())
  expect(next()).toBeUndefined()
})

it('names the source in a quick summary letter for letter', () => {
  render(<NotebookPage />)
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('a', 'Ghi chép $& Aspirin $$.txt'))
  expect(columns.chat.mock.lastCall![0].nextSummary.text).toBe('Summarize "Ghi chép $& Aspirin $$.txt"')
})

it('shows the chat after a quick summary on a phone', () => {
  render(<NotebookPage />)
  open(0)
  act(() => columns.sources.mock.lastCall![0].onQuickSummary('a', 'Phác đồ'))
  expect(hidden()).toEqual([false, true])
})
