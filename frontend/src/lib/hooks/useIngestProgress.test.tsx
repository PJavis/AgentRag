import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { useAuthStore } from '@/lib/stores/auth-store'
import { useIngestProgress } from './useIngestProgress'

vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))

beforeEach(() => { vi.useFakeTimers(); useAuthStore.setState({ token: 't' }) })
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

it('refreshes the lists once for many events, and again for a later one', async () => {
  let out!: ReadableStreamDefaultController<Uint8Array>
  const body = new ReadableStream<Uint8Array>({ start: (c) => { out = c } })
  vi.stubGlobal('fetch', vi.fn(async () => new Response(body)))
  const event = () => out.enqueue(new TextEncoder().encode('event: progress\ndata: {"source_id": "a", "stage": "done"}\n\n'))
  const client = new QueryClient()
  const refresh = vi.spyOn(client, 'invalidateQueries')
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const { unmount } = renderHook(() => useIngestProgress(), { wrapper })
  await act(() => vi.advanceTimersByTimeAsync(0))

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
