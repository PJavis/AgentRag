import { onlineManager, QueryClientProvider, useMutation, useQuery } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'
import { queryClient } from './query-client'

const wrapper = ({ children }: { children: ReactNode }) =>
  <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>

afterEach(() => onlineManager.setOnline(true))

// The first request may have done its work although no answer came back: a
// second one made a second notebook.
it('sends a request that changes something once', async () => {
  const send = vi.fn<() => Promise<void>>().mockRejectedValue(new Error('Network Error'))
  const { result } = renderHook(() => useMutation({ mutationFn: send }), { wrapper })
  await act(() => result.current.mutateAsync().catch(() => {}))
  expect(send).toHaveBeenCalledTimes(1)
})

// The server may run on this very computer. Without internet the lists said that
// there is nothing, and a delete was carried out when the internet was back.
it('does not wait for the internet', async () => {
  onlineManager.setOnline(false)
  const { result } = renderHook(() => ({
    list: useQuery({ queryKey: ['list'], queryFn: async () => 'loaded' }),
    change: useMutation({ mutationFn: async () => 'changed' }),
  }), { wrapper })
  await waitFor(() => expect(result.current.list.data).toBe('loaded'))
  act(() => result.current.change.mutate())
  await waitFor(() => expect(result.current.change.data).toBe('changed'))
})
