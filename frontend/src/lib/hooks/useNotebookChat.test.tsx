import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, it, vi } from 'vitest'
import { useNotebookChat } from './useNotebookChat'

const regenerate = vi.hoisted(() => vi.fn().mockResolvedValue({ messages: [] }))
vi.mock('@/lib/api/chat', () => ({
  chatApi: {
    regenerate,
    listSessions: vi.fn().mockResolvedValue([{ id: 's' }]),
    getSession: vi.fn().mockResolvedValue({ id: 's', messages: [] }),
  },
}))

it('answers again from the ticked sources only', async () => {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  const sources = [{ id: 'a' }, { id: 'b' }] as Parameters<typeof useNotebookChat>[0]['sources']
  const contextSelections = { sources: { a: 'full' as const, b: 'off' as const }, notes: {} }
  const { result } = renderHook(
    () => useNotebookChat({ notebookId: 'n', sources, notes: [], contextSelections }), { wrapper })
  await waitFor(() => expect(result.current.currentSessionId).toBe('s'))

  await act(() => result.current.regenerateMessage('m'))

  expect(regenerate).toHaveBeenCalledWith(
    expect.objectContaining({ session_id: 's', assistant_message_id: 'm', source_ids: ['a'] }))
})
