import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import { AxiosError, type AxiosAdapter, type AxiosResponse } from 'axios'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import apiClient from '@/lib/api/client'
import { useAsk } from '@/lib/hooks/use-ask'
import { useDeleteNotebook } from '@/lib/hooks/use-notebooks'
import { useDeleteNote } from '@/lib/hooks/use-notes'
import { useDeleteSource } from '@/lib/hooks/use-sources'
import { useNotebookChat } from '@/lib/hooks/useNotebookChat'
import { useSourceChat } from '@/lib/hooks/useSourceChat'

const { error } = vi.hoisted(() => ({ error: vi.fn() }))
vi.mock('sonner', () => ({ toast: { error, success: vi.fn() } }))
vi.mock('@/lib/config', () => ({ getApiUrl: () => Promise.resolve('') }))

const answer = (status: number, data: unknown): AxiosAdapter => async (config) => {
  const response = { status, data, statusText: '', headers: {}, config } as AxiosResponse
  throw new AxiosError(`Request failed with status code ${status}`, undefined, config, null, response)
}

const wrapper = ({ children }: { children: ReactNode }) =>
  <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>{children}</QueryClientProvider>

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
  const down = 'The search index does not answer, so the delete is not complete. Try again in a moment.'
  expect(await toldAfter(one, answer(503, { detail: down }))).toEqual(['apiErrors.searchIndexDown'])
})

it.each(deletes)('shows a reason without a translation as it came (%s)', async (...one) => {
  expect(await toldAfter(one, answer(409, { detail: 'Still in use' }))).toEqual(['Still in use'])
})

it.each(deletes)('has a sentence when the server gives no reason (%s)', async (...one) => {
  expect(await toldAfter(one, answer(500, 'Internal Server Error'))).toEqual([one[3]])
})

// The chats showed "Request failed with status code 500", and "HTTP error! status:
// 404" or "Failed to fetch" where they do not go through the api client.
const useInNotebook = () => useNotebookChat({ notebookId: 'n', sources: [], contextSelections: {} })
const useInDocument = () => useSourceChat('d')
type Chat = ReturnType<typeof useInNotebook> & ReturnType<typeof useInDocument>
const chats = [['notebook', useInNotebook], ['document', useInDocument]] as unknown as [string, () => Chat][]

/** What a chat with one conversation says after something was refused. */
async function toldBy(useChat: () => Chat, change: (chat: Chat) => unknown, refused: AxiosAdapter) {
  const session = { id: 's', messages: [] }
  apiClient.defaults.adapter = async (config) =>
    ({ status: 200, data: config.url!.endsWith('/s') ? session : [session], statusText: '', headers: {}, config })
  const { result } = renderHook(useChat, { wrapper })
  await waitFor(() => expect(result.current.currentSessionId).toBe('s'))
  apiClient.defaults.adapter = refused
  await act(async () => { await change(result.current) })
  await waitFor(() => expect(error).toHaveBeenCalled())
  return error.mock.calls.map(([text]) => text)
}

describe.each(chats)('the chat of a %s', (_, useChat) => {
  beforeEach(() => { vi.spyOn(console, 'error').mockImplementation(() => {}); vi.spyOn(console, 'warn').mockImplementation(() => {}) })

  it.each<[string, (chat: Chat) => unknown]>([
    ['Create', chat => chat.createSession(undefined as never)],
    ['Update', chat => chat.updateSession('s', { title: 'x' })],
    ['Delete', chat => chat.deleteSession('s')],
  ])('has a sentence when the server gives no reason (%s)', async (what, change) => {
    expect(await toldBy(useChat, change, answer(500, 'Internal Server Error'))).toEqual([`apiErrors.failedTo${what}Session`])
  })

  const send = (chat: Chat) => (chat.sendMessageStreaming ?? chat.sendMessage)('q')

  it('has one when the connection is lost', async () => {
    vi.stubGlobal('fetch', async () => { throw new TypeError('Failed to fetch') })
    const lost: AxiosAdapter = async (config) => { throw new AxiosError('Network Error', 'ERR_NETWORK', config) }
    expect(await toldBy(useChat, send, lost)).toEqual(['apiErrors.failedToSendMessage'])
  })

  it('says why a question was refused', async () => {
    const gone = { detail: 'Source not found' }
    vi.stubGlobal('fetch', async () => new Response(JSON.stringify(gone), { status: 404 }))
    expect(await toldBy(useChat, send, answer(404, gone))).toEqual(['apiErrors.sourceNotFound'])
  })
})

it.each<[string, () => Promise<Response>, string]>([
  ['the connection is lost', async () => { throw new TypeError('Failed to fetch') }, 'apiErrors.genericError'],
  ['the server gives no reason', async () => new Response('Bad Gateway', { status: 502, statusText: 'Bad Gateway' }), 'apiErrors.genericError'],
  ['the server lists refused fields', async () => new Response('{"detail": [{"loc": ["body"]}]}', { status: 422 }), 'apiErrors.genericError'],
  ['there were too many requests', async () => new Response('{"detail": "Rate limit exceeded"}', { status: 429 }), 'apiErrors.tooManyRequests'],
  ['the server gives a reason', async () => new Response('{"detail": "Still in use"}', { status: 409 }), 'Still in use'],
])('says for a question on the search page when %s', async (_, asked, text) => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.stubGlobal('fetch', asked)
  const { result } = renderHook(useAsk, { wrapper })
  await act(() => result.current.sendAsk('q'))
  expect(error.mock.calls).toEqual([['apiErrors.askFailed', { description: text }]])
})
