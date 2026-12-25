import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { ChatColumn } from './ChatColumn'
import { useNotebookChat } from '@/lib/hooks/useNotebookChat'

vi.mock('@/lib/hooks/useNotebookChat')
vi.mock('@/lib/hooks/useChatStarters', () => ({
  useChatStarters: () => ({ starters: [], isLoading: false }),
}))
vi.mock('@/components/source/ChatPanel', () => ({
  ChatPanel: () => <div data-testid="chat-panel" />
}))

describe('ChatColumn', () => {
  const show = (sourcesLoading: boolean) => {
    vi.mocked(useNotebookChat).mockReturnValue(
      { messages: [], isSending: false, sessions: [], currentSessionId: null } as unknown as ReturnType<typeof useNotebookChat>)
    render(<ChatColumn notebookId="test-notebook" contextSelections={{}} sources={[]} sourcesLoading={sourcesLoading} />)
  }

  it('shows loading spinner when fetching data', () => {
    show(true)
    expect(screen.getByTestId('loading-spinner')).toBeInTheDocument()
  })

  it('renders chat panel when data is loaded', () => {
    show(false)
    expect(screen.getByTestId('chat-panel')).toBeInTheDocument()
  })

  it('asks for a quick summary of that source as soon as no answer is running', () => {
    const chat = { messages: [], isSending: true, sessions: [], currentSessionId: null, sendMessageStreaming: vi.fn() }
    vi.mocked(useNotebookChat).mockImplementation(() => ({ ...chat }) as unknown as ReturnType<typeof useNotebookChat>)
    const sent = vi.fn()
    const column = () => (
      <ChatColumn notebookId="n" contextSelections={{}} sources={[]} sourcesLoading={false}
        nextSummary={{ sourceId: 'a', text: 'Summarize a' }} onSummarySent={sent} />
    )
    const { rerender } = render(column())
    expect(chat.sendMessageStreaming).not.toHaveBeenCalled()

    chat.isSending = false
    rerender(column())
    expect(chat.sendMessageStreaming).toHaveBeenCalledExactlyOnceWith('Summarize a', undefined, null, null, ['a'])
    expect(sent).toHaveBeenCalledTimes(1)
  })
})
