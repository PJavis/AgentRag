import { QueryClientProvider, useMutation } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { queryClient } from './query-client'

// The first request may have done its work although no answer came back: a
// second one made a second notebook.
it('sends a request that changes something once', async () => {
  const send = vi.fn<() => Promise<void>>().mockRejectedValue(new Error('Network Error'))
  const { result } = renderHook(() => useMutation({ mutationFn: send }), {
    wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
  })
  await act(() => result.current.mutateAsync().catch(() => {}))
  expect(send).toHaveBeenCalledTimes(1)
})
