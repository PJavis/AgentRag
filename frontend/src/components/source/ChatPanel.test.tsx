import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ChatMessage } from '@/lib/types/api'
import { ChatPanel } from './ChatPanel'

vi.mock('@/lib/hooks/use-translation', () => ({
  useTranslation: () => ({ t: (key: string) => key === 'chat.regenerateDeletes' ? `${key} {count}` : key }),
}))
vi.mock('@/lib/hooks/use-modal-manager', () => ({
  useModalManager: () => ({ openModal: vi.fn() }),
}))

// jsdom doesn't implement scrollIntoView, which ChatPanel calls in an effect.
Element.prototype.scrollIntoView = vi.fn()

const turn = (answer: Partial<ChatMessage>): ChatMessage[] => [
  { id: 'q', type: 'human', content: 'Nguyên nhân là gì?' },
  { id: 'a', type: 'ai', content: 'Nguyên nhân gồm', ...answer },
]

const show = (props: Partial<ComponentProps<typeof ChatPanel>>) => render(
  <QueryClientProvider client={new QueryClient()}>
    <ChatPanel messages={[]} isStreaming={false} onSendMessage={vi.fn()} {...props} />
  </QueryClientProvider>
)

describe('an answer that was stopped or broke off', () => {
  it('says that it is not complete, and can be made again but not rated', () => {
    const again = vi.fn()
    show({ messages: turn({ reasoning_path: 'interrupted' }), onRegenerateMessage: again })
    expect(screen.getByText('Nguyên nhân gồm')).toBeInTheDocument()
    expect(screen.getByText('chat.answerIncomplete')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByText('interrupted')).toBeNull()
    expect(screen.queryByLabelText('Helpful')).toBeNull()
    fireEvent.click(screen.getByLabelText('chat.regenerate'))
    expect(again).toHaveBeenCalledWith('a', undefined, null)
  })

  it('is told from a complete one', () => {
    show({ messages: turn({ reasoning_path: 'semantic' }) })
    expect(screen.queryByText('chat.answerIncomplete')).toBeNull()
    expect(screen.getByLabelText('Helpful')).toBeInTheDocument()
  })
})

// Everything after the answer goes, and it went without a word.
it('asks before an answer is made again to which the conversation goes on', () => {
  const again = vi.fn()
  const messages = [1, 2, 3].flatMap((n): ChatMessage[] => [
    { id: `q${n}`, type: 'human', content: `Câu ${n}` }, { id: `a${n}`, type: 'ai', content: `Đáp ${n}` },
  ])
  show({ messages, onRegenerateMessage: again })
  const buttons = screen.getAllByLabelText('chat.regenerate')

  fireEvent.click(buttons[2])
  expect(again.mock.calls).toEqual([['a3', undefined, null]])
  expect(screen.queryByRole('alertdialog')).toBeNull()

  fireEvent.click(buttons[0])
  expect(screen.getByRole('alertdialog')).toHaveTextContent('chat.regenerateDeletes 2')
  fireEvent.click(screen.getByRole('button', { name: 'common.cancel' }))
  expect(screen.queryByRole('alertdialog')).toBeNull()
  expect(again).toHaveBeenCalledTimes(1)

  fireEvent.click(buttons[1])
  expect(screen.getByRole('alertdialog')).toHaveTextContent('chat.regenerateDeletes 1')
  fireEvent.click(screen.getByRole('button', { name: 'common.confirm' }))
  expect(again).toHaveBeenLastCalledWith('a2', undefined, null)
})

it('has the button for the conversations above the messages, not on them', () => {
  const { container } = show({
    messages: turn({}), onSelectSession: vi.fn(), onCreateSession: vi.fn(), onDeleteSession: vi.fn(),
  })
  const button = screen.getByRole('button', { name: 'chat.sessions' })
  const messages = container.querySelector('[data-slot="scroll-area"]')!
  expect(button.closest('.absolute')).toBeNull()
  expect(button.compareDocumentPosition(messages) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

it('asks again what the failed answer was about', () => {
  const ask = vi.fn()
  show({
    messages: turn({ content: '', error: 'offline', question: 'Tóm tắt "b"', source_ids: ['b'] }),
    onSendMessage: ask,
  })
  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }))
  expect(ask).toHaveBeenCalledWith('Tóm tắt "b"', undefined, undefined, null, ['b'])
})

it('asks about the same sources again when the server has stored the failure', () => {
  const ask = vi.fn()
  const [question, answer] = turn({ content: '⚠️ Agent failed: busy', reasoning_path: 'error' })
  show({ messages: [{ ...question, source_ids: ['b'] }, answer], onSendMessage: ask })
  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }))
  expect(ask).toHaveBeenCalledWith(question.content, undefined, undefined, null, ['b'])
})

describe('the end of the conversation', () => {
  // The panel has no size while another tab of a phone is open.
  const resized: (() => void)[] = []
  beforeEach(() => {
    resized.length = 0
    vi.stubGlobal('ResizeObserver', class {
      constructor(callback: () => void) { resized.push(callback) }
      observe() {}
      unobserve() {}
      disconnect() {}
    })
  })
  afterEach(() => vi.unstubAllGlobals())

  const scrolls = (before?: (viewport: Element) => void) => {
    const { container } = show({ messages: turn({}) })
    before?.(container.querySelector('[data-slot="scroll-area-viewport"]')!)
    vi.mocked(Element.prototype.scrollIntoView).mockClear()
    act(() => resized.forEach(callback => callback()))
    return vi.mocked(Element.prototype.scrollIntoView).mock.calls.length > 0
  }

  it('is in view again when the panel is', () => {
    expect(scrolls()).toBe(true)
  })

  it('leaves a reader alone who had scrolled up', () => {
    expect(scrolls(viewport => {
      Object.defineProperties(viewport, { scrollHeight: { value: 2000 }, clientHeight: { value: 300 } })
      viewport.scrollTop = 100
      fireEvent.scroll(viewport)
    })).toBe(false)
  })
})
