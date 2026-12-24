import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useChatTurnsStore } from '@/lib/stores/chat-turns-store'
import { retryQuestionFor } from '@/lib/utils/chat-errors'
import { useSourceChat } from './useSourceChat'

// What the chat of a notebook does in the same way is tested in useNotebookChat.test.tsx.
const api = vi.hoisted(() => ({
  sendMessage: vi.fn(), listSessions: vi.fn(), getSession: vi.fn(), createSession: vi.fn(), deleteSession: vi.fn(),
}))
vi.mock('@/lib/api/source-chat', () => ({ sourceChatApi: api }))

type Saved = [type: 'human' | 'ai', content: string]
/** The conversations on the server, the latest one first. */
let saved: Record<string, Saved[]>
let streams: { session: string; sent: object; send: (frame: object) => Promise<void>; end: () => Promise<void>; lose: () => Promise<void> }[]

beforeEach(() => {
  saved = { later: [], s: [['human', 'old question'], ['ai', 'old answer']] }
  streams = []
  useChatTurnsStore.setState({ turns: [] })
  Object.values(api).forEach(call => call.mockReset())
  api.listSessions.mockImplementation(async () => Object.keys(saved).map(id => ({ id })))
  api.getSession.mockImplementation(async (_, id: string) => ({
    id, messages: saved[id].map(([type, content], i) => ({ id: `${id}${i}`, type, content })),
  }))
  api.deleteSession.mockImplementation(async (_, id: string) => { delete saved[id] })
  api.sendMessage.mockImplementation(async (_, session: string, sent: { message: string }, signal: AbortSignal) => {
    saved[session].push(['human', sent.message])
    let out!: ReadableStreamDefaultController<Uint8Array>
    const body = new ReadableStream<Uint8Array>({ start: controller => { out = controller } })
    signal.addEventListener('abort', () => out.error(new DOMException('aborted', 'AbortError')))
    const send = (frame: object) => act(async () => out.enqueue(new TextEncoder().encode(`${JSON.stringify(frame)}\n`)))
    streams.push({
      session, sent, send,
      end: () => act(async () => out.close()),
      lose: () => act(async () => out.error(new TypeError('network error'))),
    })
    await Promise.resolve()
    out.enqueue(new TextEncoder().encode(`${JSON.stringify({ type: 'user', content: sent.message })}\n`))
    return body
  })
})

const client = () => new QueryClient({ defaultOptions: { queries: { staleTime: 5 * 60 * 1000, retry: false } } })

function visit(queryClient = client()) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  return renderHook(() => useSourceChat('d'), { wrapper })
}
type Chat = ReturnType<typeof visit>['result']

const onScreen = (chat: Chat) =>
  chat.current.messages.map(m => `${m.type === 'human' ? 'Q' : 'A'}: ${m.content}${m.error ? ` !${m.error}` : ''}`)
const isRunning = (chat: Chat) => chat.current.isSending

async function open(session = 'later', queryClient = client()) {
  const page = visit(queryClient)
  await waitFor(() => expect(page.result.current.currentSessionId).toBe('later'))
  if (session !== 'later') act(() => page.result.current.switchSession(session))
  await waitFor(() => expect(page.result.current.messages).toHaveLength(saved[session].length))
  return page
}

async function ask(chat: Chat, question: string, ...options: [model?: string, verbosity?: 'detailed']) {
  const before = streams.length
  act(() => { void chat.current.sendMessage(question, ...options) })
  await waitFor(() => expect(streams).toHaveLength(before + 1))
  return streams[before]
}

const OLD = ['Q: old question', 'A: old answer']

it('sends the picked answer length', async () => {
  const { result: chat } = await open()
  const { sent } = await ask(chat, 'q', undefined, 'detailed')
  expect(sent).toMatchObject({ message: 'q', verbosity: 'detailed' })
})

it('shows the answer while it arrives, then as the server has it', async () => {
  const { result: chat } = await open('s')
  const stream = await ask(chat, 'new question')
  await stream.send({ type: 'ai', content: 'the ' })
  await stream.send({ type: 'ai', content: 'answer' })
  expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: the answer'])
  await stream.send({ type: 'context', citations: [{ source: 1 }], follow_ups: ['and then?'] })
  expect(chat.current.messages.at(-1)).toMatchObject({ citations: [{ source: 1 }], follow_ups: ['and then?'] })
  expect(isRunning(chat)).toBe(true)

  saved.s.push(['ai', 'the saved answer'])
  await stream.end()
  await waitFor(() => expect(isRunning(chat)).toBe(false))
  expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: the saved answer'])
})

it('keeps an answer in its conversation when another one is opened meanwhile', async () => {
  const { result: chat } = await open()
  const stream = await ask(chat, 'first')
  await stream.send({ type: 'ai', content: 'one' })
  act(() => chat.current.switchSession('s'))
  await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
  expect(isRunning(chat)).toBe(false)

  await stream.send({ type: 'ai', content: ' and more' })
  expect(onScreen(chat)).toEqual(OLD)
  act(() => chat.current.switchSession('later'))
  expect(onScreen(chat)).toEqual(['Q: first', 'A: one and more'])
  expect(isRunning(chat)).toBe(true)
})

it('finds the answer again after leaving the page', async () => {
  const queryClient = client()
  const page = await open('later', queryClient)
  const stream = await ask(page.result, 'first')
  await stream.send({ type: 'ai', content: 'one' })
  page.unmount()
  await stream.send({ type: 'ai', content: ' two' })

  const { result: chat } = visit(queryClient)
  await waitFor(() => expect(onScreen(chat)).toEqual(['Q: first', 'A: one two']))
  expect(isRunning(chat)).toBe(true)
  saved.later.push(['ai', 'one two three'])
  await stream.send({ type: 'context' })
  await stream.end()
  await waitFor(() => expect(onScreen(chat)).toEqual(['Q: first', 'A: one two three']))
  expect(isRunning(chat)).toBe(false)
})

// The server saves the answer before it sends it, and then thinks of follow-up
// questions for some seconds.
it.each<[string, Saved[], string[]]>([
  ['the answer once when the server has it', [['ai', 'the answer']], ['A: the answer']],
  ['what arrived, with Retry, when the server has no answer', [], ['A: the  !apiErrors.genericError']],
])('shows %s and the connection is lost', async (_, answer, shown) => {
  const { result: chat } = await open()
  const stream = await ask(chat, 'q')
  await stream.send({ type: 'ai', content: 'the ' })
  saved.later.push(...answer)
  await stream.lose()
  await waitFor(() => expect(isRunning(chat)).toBe(false))
  expect(onScreen(chat)).toEqual(['Q: q', ...shown])
  expect(retryQuestionFor(chat.current.messages, 1)?.text).toBe('q')
})

it('keeps a question that did not get through, with Retry', async () => {
  const { result: chat } = await open()
  api.sendMessage.mockRejectedValueOnce(new TypeError('Failed to fetch'))
  await act(() => chat.current.sendMessage('q'))
  expect(onScreen(chat)).toEqual(['Q: q', 'A:  !apiErrors.failedToSendMessage'])
})

it('has a text for the reader when the server gives no reason', async () => {
  const { result: chat } = await open()
  await (await ask(chat, 'q')).send({ type: 'error', message: '' })
  await waitFor(() => expect(isRunning(chat)).toBe(false))
  expect(onScreen(chat)).toEqual(['Q: q', 'A:  !apiErrors.genericError'])
})

it('opens the next conversation when the open one is deleted', async () => {
  const { result: chat } = await open()
  // The list is loaded again, but not at once.
  api.listSessions.mockImplementation(() => new Promise(resolve => setTimeout(resolve, 50, [{ id: 's' }])))
  act(() => chat.current.deleteSession('later'))
  await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
  expect((await ask(chat, 'q')).session).toBe('s')
})
