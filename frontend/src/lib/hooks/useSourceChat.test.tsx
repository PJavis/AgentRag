import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useSourceChat } from './useSourceChat'

const api = vi.hoisted(() => ({ sendMessage: vi.fn(), listSessions: vi.fn(), getSession: vi.fn(), deleteSession: vi.fn() }))
vi.mock('@/lib/api/source-chat', () => ({ sourceChatApi: api }))

beforeEach(() => {
  api.listSessions.mockReset().mockResolvedValue([{ id: 's' }])
  api.getSession.mockReset().mockImplementation(async (_, id) => ({ id, messages: [] }))
  api.sendMessage.mockReset().mockImplementation(async () => new Response('{"type": "complete"}\n').body)
  api.deleteSession.mockReset().mockResolvedValue(undefined)
})

async function open(sessionId: string) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  const { result } = renderHook(() => useSourceChat('d'), { wrapper })
  await waitFor(() => expect(result.current.currentSessionId).toBe(sessionId))
  return result
}

it('sends the picked answer length', async () => {
  const chat = await open('s')
  await act(() => chat.current.sendMessage('q', undefined, 'detailed'))
  expect(api.sendMessage.mock.calls[0][2]).toMatchObject({ message: 'q', verbosity: 'detailed' })
})

it('opens the next conversation when the open one is deleted', async () => {
  api.listSessions.mockResolvedValue([{ id: 'later' }, { id: 's' }])
  const chat = await open('later')
  // The list is loaded again, but not at once.
  api.listSessions.mockImplementation(() => new Promise(resolve => setTimeout(resolve, 50, [{ id: 's' }])))
  act(() => chat.current.deleteSession('later'))
  await waitFor(() => expect(chat.current.sessions).toEqual([{ id: 's' }]))
  await waitFor(() => expect(chat.current.currentSessionId).toBe('s'))
  await act(() => chat.current.sendMessage('q'))
  expect(api.sendMessage.mock.calls.map(([, session]) => session)).toEqual(['s'])
})
