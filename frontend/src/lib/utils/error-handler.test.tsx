import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook } from '@testing-library/react'
import { AxiosError, type AxiosAdapter, type AxiosResponse } from 'axios'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import apiClient from '@/lib/api/client'
import { useDeleteNotebook } from '@/lib/hooks/use-notebooks'
import { useDeleteNote } from '@/lib/hooks/use-notes'
import { useDeleteSource } from '@/lib/hooks/use-sources'

const { error } = vi.hoisted(() => ({ error: vi.fn() }))
vi.mock('sonner', () => ({ toast: { error, success: vi.fn() } }))
vi.mock('@/lib/config', () => ({ getApiUrl: () => Promise.resolve('') }))

const answer = (status: number, data: unknown): AxiosAdapter => async (config) => {
  const response = { status, data, statusText: '', headers: {}, config } as AxiosResponse
  throw new AxiosError(`Request failed with status code ${status}`, undefined, config, null, response)
}

const wrapper = ({ children }: { children: ReactNode }) =>
  <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>

const deletes: [string, () => { mutateAsync: (what: never) => Promise<unknown> }, unknown, string][] = [
  ['notebook', useDeleteNotebook, { id: 'x' }, 'apiErrors.genericError'],
  ['note', useDeleteNote, 'x', 'notebooks.failedToDeleteNote'],
  ['source', useDeleteSource, 'x', 'sources.failedToDeleteSource'],
]

async function toldAfter([, useDelete, what]: typeof deletes[number], adapter: AxiosAdapter) {
  apiClient.defaults.adapter = adapter
  const { result } = renderHook(useDelete, { wrapper })
  await act(() => result.current.mutateAsync(what as never).catch(() => {}))
  return error.mock.calls.map(([, more]) => more.description)
}

beforeEach(() => error.mockClear())

// It was "Error: Error" for a notebook.
it.each(deletes)('says why a %s was not deleted', async (...one) => {
  const down = 'The search index does not answer, so nothing was deleted. Try again in a moment.'
  expect(await toldAfter(one, answer(503, { detail: down }))).toEqual(['apiErrors.searchIndexDown'])
})

it.each(deletes)('shows a reason without a translation as it came (%s)', async (...one) => {
  expect(await toldAfter(one, answer(409, { detail: 'Still in use' }))).toEqual(['Still in use'])
})

it.each(deletes)('has a sentence when the server gives no reason (%s)', async (...one) => {
  expect(await toldAfter(one, answer(500, 'Internal Server Error'))).toEqual([one[3]])
})
