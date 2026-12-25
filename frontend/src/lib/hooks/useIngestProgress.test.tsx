import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { useAuthStore } from '@/lib/stores/auth-store'
import { useIngestProgress } from './useIngestProgress'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

beforeEach(() => { vi.useFakeTimers(); useAuthStore.setState({ token: 't' }) })
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

async function listen() {
  let out!: ReadableStreamDefaultController<Uint8Array>
  const body = new ReadableStream<Uint8Array>({ start: (c) => { out = c } })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(body)))
  const client = new QueryClient()
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const { unmount } = renderHook(() => useIngestProgress(), { wrapper })
  await act(() => vi.advanceTimersByTimeAsync(0))
  return {
    client,
    refresh: vi.spyOn(client, 'invalidateQueries'),
    event: () => out.enqueue(new TextEncoder().encode('event: progress\ndata: {"source_id": "a", "stage": "done"}\n\n')),
    unmount,
  }
}

it('refreshes the lists once for many events, and again for a later one', async () => {
  const { refresh, event, unmount } = await listen()

  for (let n = 0; n < 40; n++) event()
  await act(() => vi.advanceTimersByTimeAsync(1_500))
  expect(refresh.mock.calls).toEqual([[{ queryKey: ['sources'] }]])

  event()
  await act(() => vi.advanceTimersByTimeAsync(1_500))
  expect(refresh).toHaveBeenCalledTimes(2)

  event()
  await act(() => vi.advanceTimersByTimeAsync(0))
  unmount()
  await act(() => vi.advanceTimersByTimeAsync(5_000))
  expect(refresh).toHaveBeenCalledTimes(2)
})

// A long list is loaded page by page. Each event started it again from the first one,
// and a search did not get to the end as long as documents were being read.
it('does not break off a list that is still loading', async () => {
  const { client, refresh, event } = await listen()
  let loaded!: (rows: unknown[]) => void
  void client.prefetchQuery({ queryKey: ['sources', 'all'], queryFn: () => new Promise<unknown[]>((r) => { loaded = r }) })

  event()
  await act(() => vi.advanceTimersByTimeAsync(3_500))
  expect(refresh).not.toHaveBeenCalled()

  loaded([])
  await act(() => vi.advanceTimersByTimeAsync(1_500))
  expect(refresh).toHaveBeenCalledTimes(1)
})
