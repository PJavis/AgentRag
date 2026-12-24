import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { useNotebookSources } from './use-sources'

const list = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api/sources', () => ({ sourcesApi: { list } }))

const sources = (...states: string[]) => states.map((status, n) => ({ id: String(n), status }))
const wrapper = ({ children }: { children: ReactNode }) =>
  <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>

beforeEach(() => { vi.useFakeTimers(); list.mockReset() })
afterEach(() => { vi.useRealTimers() })

it('asks for the list again while a document is being read, one request for all of them', async () => {
  list.mockResolvedValue(sources(...Array(10).fill('processing'), 'completed'))
  const { result } = renderHook(() => useNotebookSources('n'), { wrapper })
  await act(() => vi.advanceTimersByTimeAsync(60_000))
  expect(list.mock.calls.length).toBeGreaterThan(10)
  expect(list.mock.calls.length).toBeLessThan(25)

  list.mockResolvedValue(sources('completed', 'failed'))
  await act(() => vi.advanceTimersByTimeAsync(10_000))
  expect(result.current.sources.map((s) => s.status)).toEqual(['completed', 'failed'])
  const asked = list.mock.calls.length
  await act(() => vi.advanceTimersByTimeAsync(60_000))
  expect(list.mock.calls.length).toBe(asked)
})
