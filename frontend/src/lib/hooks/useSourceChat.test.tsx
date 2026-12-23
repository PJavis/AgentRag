import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, it, vi } from 'vitest'
import { useSourceChat } from './useSourceChat'

const sendMessage = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api/source-chat', () => ({
  sourceChatApi: {
    sendMessage,
    listSessions: vi.fn().mockResolvedValue([{ id: 's' }]),
    getSession: vi.fn().mockResolvedValue({ id: 's', messages: [] }),
  },
}))

it('sends the picked answer length', async () => {
  sendMessage.mockResolvedValue(new Response('{"type": "complete"}\n').body)
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  const { result } = renderHook(() => useSourceChat('d'), { wrapper })
  await waitFor(() => expect(result.current.currentSessionId).toBe('s'))

  await act(() => result.current.sendMessage('q', undefined, 'detailed'))

  expect(sendMessage.mock.calls[0][2]).toMatchObject({ message: 'q', verbosity: 'detailed' })
})
