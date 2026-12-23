import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ContextMode } from '@/app/(dashboard)/notebooks/[id]/page'
import { useNotebookChat } from './useNotebookChat'

const regenerate = vi.hoisted(() => vi.fn())
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/lib/api/chat', () => ({
  chatApi: {
    regenerate,
    listSessions: vi.fn().mockResolvedValue([{ id: 's' }]),
    getSession: vi.fn().mockResolvedValue({ id: 's', messages: [] }),
  },
}))

async function open(contextSelections: Record<string, ContextMode>) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  const sources = [{ id: 'a' }, { id: 'b' }] as Parameters<typeof useNotebookChat>[0]['sources']
  const { result } = renderHook(() => useNotebookChat({ notebookId: 'n', sources, contextSelections }), { wrapper })
  await waitFor(() => expect(result.current.currentSessionId).toBe('s'))
  return result
}

// The list of sources loads in pages: naming the ticked ones would leave out
// every source that is further down.
describe('what a question searches', () => {
  const ask = vi.fn()

  beforeEach(() => {
    regenerate.mockReset().mockResolvedValue({ messages: [] })
    ask.mockReset().mockResolvedValue(new Response('event: done\ndata: {"answer": "x"}\n\n'))
    vi.stubGlobal('fetch', ask)
  })
  afterEach(() => vi.unstubAllGlobals())

  const asked = async (picks: Record<string, ContextMode>) => {
    const chat = await open(picks)
    await act(() => chat.current.sendMessageStreaming('q'))
    await act(() => chat.current.regenerateMessage('m'))
    const bodies = [JSON.parse(ask.mock.calls[0][1].body), JSON.parse(JSON.stringify(regenerate.mock.calls[0][0]))]
    expect(bodies.map(b => b.source_ids)).toEqual([undefined, undefined])
    return bodies.map(b => b.excluded_source_ids)
  }

  it('is the notebook without the un-ticked sources', async () => {
    expect(await asked({ a: 'full', b: 'off' })).toEqual([['b'], ['b']])
  })

  it('is the whole notebook when all are ticked', async () => {
    expect(await asked({ a: 'full', b: 'full' })).toEqual([[], []])
  })

  it('is left to the server when nothing is ticked', async () => {
    expect(await asked({ a: 'off', b: 'off' })).toEqual([undefined, undefined])
  })
})
