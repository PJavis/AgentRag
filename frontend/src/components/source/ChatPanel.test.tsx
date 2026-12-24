import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { describe, expect, it, vi } from 'vitest'
import type { SourceChatMessage } from '@/lib/types/api'
import { ChatPanel } from './ChatPanel'

vi.mock('@/lib/hooks/use-modal-manager', () => ({
  useModalManager: () => ({ openModal: vi.fn() }),
}))

// jsdom doesn't implement scrollIntoView, which ChatPanel calls in an effect.
Element.prototype.scrollIntoView = vi.fn()

const turn = (answer: Partial<SourceChatMessage>): SourceChatMessage[] => [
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
    fireEvent.click(screen.getByLabelText('Sinh lại câu trả lời'))
    expect(again).toHaveBeenCalledWith('a', undefined, null)
  })

  it('is told from a complete one', () => {
    show({ messages: turn({ reasoning_path: 'semantic' }) })
    expect(screen.queryByText('chat.answerIncomplete')).toBeNull()
    expect(screen.getByLabelText('Helpful')).toBeInTheDocument()
  })
})
