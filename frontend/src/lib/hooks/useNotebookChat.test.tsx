import { QueryClient, QueryClientProvider, onlineManager } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { toast } from 'sonner'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { ContextMode } from '@/app/(dashboard)/notebooks/[id]/page'
import { chatApi } from '@/lib/api/chat'
import { queryClient } from '@/lib/api/query-client'
import { useChatTurnsStore } from '@/lib/stores/chat-turns-store'
import { retryQuestionFor } from '@/lib/utils/chat-errors'
import { useNotebookChat } from './useNotebookChat'

// Like the real server, this one has a question as soon as it is sent and an
// answer when there is one. The latest conversation comes first.
const server = vi.hoisted(() => {
  type Message = { id: string; type: 'human' | 'ai'; content: string; reasoning_path?: string }
  const chats = new Map<string, Message[]>()
  let ids = 0
  const say = (chat: string, type: Message['type'], content: string, reasoning_path?: string) => {
    const last = chats.get(chat)!.at(-1)
    if (type === 'human' && last?.type === 'human' && last.content === content) return // asked again: once is enough
    chats.set(chat, [...chats.get(chat)!, { id: `m${++ids}`, type, content, reasoning_path }])
  }
  return { chats, say, reply: (chat: string) => ({ id: chat, session_id: chat, messages: chats.get(chat)! }) }
})
vi.mock('@/lib/config', () => ({ getApiUrl: async () => '' }))
vi.mock('@/lib/api/chat', () => ({
  chatApi: {
    listSessions: vi.fn(async () => [...server.chats.keys()].reverse().map(id => ({ id }))),
    getSession: vi.fn(async (id: string) => server.reply(id)),
    createSession: vi.fn(async () => {
      const id = `new${server.chats.size}`
      server.chats.set(id, [])
      return { id }
    }),
    deleteSession: vi.fn(async (id: string) => { server.chats.delete(id) }),
    sendMessage: vi.fn(async (sent: { session_id: string; message: string }) => {
      server.say(sent.session_id, 'human', sent.message)
      server.say(sent.session_id, 'ai', 'at once')
      return server.reply(sent.session_id)
    }),
    sendWithImage: vi.fn(),
    regenerate: vi.fn(),
  },
}))

/** A stream the test writes, one for each question that is asked. */
interface Stream {
  asked: Record<string, unknown>
  signal: AbortSignal
  send: (event: string, data: object) => Promise<void>
  end: () => Promise<void>
  lose: () => Promise<void>
  finish: () => Promise<void>
}
const streams: Stream[] = []
const openStream = vi.fn(async (_url: string, init: RequestInit) => {
  const asked = JSON.parse(init.body as string)
  server.say(asked.session_id, 'human', asked.message)
  let out!: ReadableStreamDefaultController<Uint8Array>
  const body = new ReadableStream<Uint8Array>({ start: controller => { out = controller } })
  init.signal!.addEventListener('abort', () => out.error(new DOMException('aborted', 'AbortError')))
  const send = (event: string, data: object) =>
    act(async () => out.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)))
  const end = () => act(async () => out.close())
  const lose = () => act(async () => out.error(new TypeError('network error')))
  const finish = async () => {
    await send('done', { reasoning_path: 'semantic' })
    await end()
  }
  streams.push({ asked, signal: init.signal!, send, end, lose, finish })
  return new Response(body)
})

type Chat = { current: ReturnType<typeof useNotebookChat> }

let client: QueryClient

function visit(contextSelections: Record<string, ContextMode> = {}) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const sources = [{ id: 'a' }, { id: 'b' }] as Parameters<typeof useNotebookChat>[0]['sources']
  return renderHook(() => useNotebookChat({ notebookId: 'n', sources, contextSelections }), { wrapper })
}
const render = (contextSelections?: Record<string, ContextMode>): Chat => visit(contextSelections).result

/** The chat of a notebook with a conversation of one turn, on screen. */
async function open(contextSelections?: Record<string, ContextMode>) {
  const chat = render(contextSelections)
  await waitFor(() => expect(onScreen(chat)).toEqual(['Q: old question', 'A: old answer']))
  return chat
}

async function ask(chat: Chat, question: string) {
  const before = streams.length
  act(() => { void chat.current.sendMessageStreaming(question) })
  await waitFor(() => expect(streams).toHaveLength(before + 1))
  return streams[before]
}

const onScreen = (chat: Chat) =>
  chat.current.messages.map(m => `${m.type === 'human' ? 'Q' : 'A'}: ${m.content}${m.error ? ` !${m.error}` : ''}`)

const OLD = ['Q: old question', 'A: old answer']

beforeEach(() => {
  server.chats.clear()
  server.chats.set('s', [])
  server.say('s', 'human', 'old question')
  server.say('s', 'ai', 'old answer')
  streams.length = 0
  const { queries, mutations } = queryClient.getDefaultOptions()
  client = new QueryClient({ defaultOptions: { queries: { ...queries, retry: false }, mutations } })
  useChatTurnsStore.setState({ turns: [] })
  vi.mocked(chatApi).regenerate.mockResolvedValue({ session_id: 's', messages: [] })
  vi.stubGlobal('fetch', openStream)
})
afterEach(() => {
  vi.unstubAllGlobals()
  Object.values(vi.mocked(chatApi)).forEach(call => call.mockReset())
})

// The list of sources loads in pages: naming the ticked ones would leave out
// every source that is further down.
describe('what a question searches', () => {
  const asked = async (picks: Record<string, ContextMode>) => {
    const chat = await open(picks)
    await (await ask(chat, 'q')).finish()
    await act(() => chat.current.regenerateMessage('m'))
    const bodies = [streams[0].asked, JSON.parse(JSON.stringify(vi.mocked(chatApi).regenerate.mock.calls[0][0]))]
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

  it('is one source when the question is about that one, also with Retry', async () => {
    const chat = await open({ a: 'full', b: 'off' })
    act(() => { void chat.current.sendMessageStreaming('sum b up', undefined, null, null, ['b']) })
    await waitFor(() => expect(streams).toHaveLength(1))
    expect(streams[0].asked).toMatchObject({ message: 'sum b up', source_ids: ['b'] })
    expect(streams[0].asked).not.toHaveProperty('excluded_source_ids')
    await streams[0].end()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(chat.current.messages.at(-1)).toMatchObject({ question: 'sum b up', source_ids: ['b'] })
  })
})

describe('a question and its answer', () => {
  it('stand on screen while the answer is written, then as the server has them', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: '])
    await stream.send('token', { text: 'part' })
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part'])
    expect(chat.current.isSending).toBe(true)

    server.say('s', 'ai', 'partly corrected')
    await stream.finish()

    expect(chat.current.isSending).toBe(false)
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: partly corrected'])
  })

  it('stay when the list cannot be loaded afterwards', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'the answer' })
    vi.mocked(chatApi).getSession.mockRejectedValueOnce(new Error('offline'))
    await stream.finish()

    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: the answer'])
  })

  it('stand there too when the list cannot be loaded before', async () => {
    const chat = await open()
    vi.mocked(chatApi).getSession.mockRejectedValue(new Error('offline'))
    await (await ask(chat, 'new question')).finish()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    await ask(chat, 'next question')
    expect(onScreen(chat)).toEqual([...OLD, 'Q: next question', 'A: '])
  })
})

describe('an answer that breaks off', () => {
  const breakOff = async (chat: Chat, { saved = false } = {}) => {
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'part' })
    await stream.send('error', { message: 'model down' })
    if (saved) server.say('s', 'ai', 'part', 'interrupted')
    await stream.end()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
  }

  it('stands under its question, and Retry asks that one again', async () => {
    const chat = await open()
    await breakOff(chat)
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part !model down'])
    expect(retryQuestionFor(chat.current.messages, 3)).toEqual({ text: 'new question', sourceIds: undefined })

    const again = await ask(chat, 'new question')
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: '])
    await again.end()
  })

  it('does so when the server cannot be asked what it has', async () => {
    const chat = await open()
    vi.mocked(chatApi).getSession.mockRejectedValueOnce(new Error('offline'))
    await breakOff(chat)
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part !model down'])
  })

  it('is there once when the server has saved what there was of it', async () => {
    const chat = await open()
    await breakOff(chat, { saved: true })
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part'])
    expect(chat.current.messages[3].reasoning_path).toBe('interrupted')
  })

  it('is recognized when the stream just ends', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'part' })
    await stream.end()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part !apiErrors.genericError'])
  })

  it('has a text for the reader when the server gives no reason', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'part' })
    await stream.send('error', { message: '' })
    await stream.end()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part !apiErrors.genericError'])
  })

  it('is recognized when the connection is lost', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'part' })
    await stream.lose()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part !apiErrors.genericError'])
  })

  it('leaves the chat free at once, however long the server takes to say what it has', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    vi.mocked(chatApi).getSession.mockReturnValueOnce(new Promise(() => {}))
    await stream.lose()
    await waitFor(() => expect(onScreen(chat).at(-1)).toBe('A:  !apiErrors.failedToSendMessage'))
    expect(chat.current.isSending).toBe(false)
  })

  it('is not asked for again when the connection is lost before it begins', async () => {
    const chat = await open()
    vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
      await openStream(url, init) // the question has arrived
      throw new TypeError('Failed to fetch')
    })
    await act(() => chat.current.sendMessageStreaming('new question'))
    expect(chatApi.sendMessage).not.toHaveBeenCalled()
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A:  !apiErrors.failedToSendMessage'])
    expect(retryQuestionFor(chat.current.messages, 3)?.text).toBe('new question')
  })

  it('is not asked for again without a word when the stream ends at once', async () => {
    const chat = await open()
    await (await ask(chat, 'new question')).end()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(chatApi.sendMessage).not.toHaveBeenCalled()
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A:  !apiErrors.failedToSendMessage'])
  })

  it('gives way to the same question when that is asked again', async () => {
    server.chats.clear()
    const chat = render()
    await waitFor(() => expect(chat.current.loadingSessions).toBe(false))
    vi.mocked(chatApi).createSession.mockRejectedValueOnce(new Error('no conversation'))
    await act(() => chat.current.sendMessageStreaming('first question'))
    expect(onScreen(chat)).toEqual(['Q: first question', 'A:  !no conversation'])

    vi.mocked(chatApi).createSession.mockReturnValueOnce(new Promise(() => {}))
    act(() => { void chat.current.sendMessageStreaming('first question') })
    expect(onScreen(chat)).toEqual(['Q: first question', 'A: '])
  })

  it('does not follow into another conversation', async () => {
    server.chats.set('later', [])
    server.say('later', 'human', 'later question')
    const chat = render()
    await waitFor(() => expect(onScreen(chat)).toEqual(['Q: later question']))
    const stream = await ask(chat, 'new question')
    await stream.send('error', { message: 'model down' })
    await stream.end()
    await waitFor(() => expect(onScreen(chat).at(-1)).toBe('A:  !model down'))

    act(() => chat.current.switchSession('s'))
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
  })
})

describe('Stop', () => {
  it('keeps the question and the text so far, until the server has saved them', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'part' })
    await act(async () => chat.current.cancelStreaming())
    expect(chat.current.isSending).toBe(false)
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part'])

    server.say('s', 'ai', 'part and more', 'interrupted')
    await waitFor(() => expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part and more']), { timeout: 3000 })
  })

  it('keeps the question when there is no text yet', async () => {
    const chat = await open()
    await ask(chat, 'new question')
    await act(async () => chat.current.cancelStreaming())
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question'])
  })

  it('has nothing to stop when only the follow-up questions are missing', async () => {
    const chat = await open()
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'draft' })
    server.say('s', 'ai', 'the answer', 'semantic')
    await stream.send('done', { reasoning_path: 'semantic' })
    const stopped = vi.spyOn(toast, 'info')
    await act(async () => chat.current.cancelStreaming())
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(chat.current.messages.at(-1)).toMatchObject({ content: 'the answer', reasoning_path: 'semantic' })
    expect(stopped).not.toHaveBeenCalled()
  })

  it('does not disturb the next question when the server saves the text late', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'], shouldAdvanceTime: true })
    try {
      const chat = await open()
      await (await ask(chat, 'new question')).send('token', { text: 'part' })
      await act(async () => chat.current.cancelStreaming())
      server.say('s', 'ai', 'part', 'interrupted')
      // The list takes longer than the second after which it is loaded again.
      vi.mocked(chatApi).getSession.mockImplementationOnce(id => new Promise(resolve => {
        setTimeout(() => resolve(server.reply(id) as unknown as Awaited<ReturnType<typeof chatApi.getSession>>), 1500)
      }))
      const before = streams.length
      act(() => { void chat.current.sendMessageStreaming('next question') })
      for (let waited = 0; streams.length === before && waited < 4000; waited += 100) {
        expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part', 'Q: next question', 'A: '])
        await act(() => vi.advanceTimersByTimeAsync(100))
      }
      await act(() => vi.advanceTimersByTimeAsync(2000))
      expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part', 'Q: next question', 'A: '])
      await streams[before].send('token', { text: 'next answer' })
      await streams[before].send('done', {})
      expect(onScreen(chat).slice(-2)).toEqual(['Q: next question', 'A: next answer'])
    } finally {
      vi.useRealTimers()
    }
  })

  it('ends the waiting for the list of conversations, and opens none', async () => {
    let arrive!: () => void
    vi.mocked(chatApi).listSessions.mockImplementationOnce(() => new Promise(resolve => { arrive = () => resolve([]) }))
    const chat = render()
    act(() => { void chat.current.sendMessageStreaming('too early') })
    await act(async () => chat.current.cancelStreaming())
    expect(chat.current.isSending).toBe(false)
    expect(onScreen(chat)).toEqual(['Q: too early'])
    await act(async () => arrive())
    expect(chatApi.createSession).not.toHaveBeenCalled()
    expect(streams).toHaveLength(0)
  })

  it('leaves the turn on screen when the next question follows at once', async () => {
    const chat = await open()
    await (await ask(chat, 'new question')).send('token', { text: 'part' })
    await act(async () => chat.current.cancelStreaming())
    server.say('s', 'ai', 'part', 'interrupted')
    await ask(chat, 'next question')
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part', 'Q: next question', 'A: '])
  })
})

describe('without a connection', () => {
  afterEach(() => onlineManager.setOnline(true))

  it('a question fails instead of waiting, and Retry too', async () => {
    const chat = await open()
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    vi.mocked(chatApi).getSession.mockRejectedValue(new Error('Network Error'))
    act(() => onlineManager.setOnline(false))
    for (let round = 0; round < 2; round++) {
      await act(() => chat.current.sendMessageStreaming('new question'))
      expect(chat.current.isSending).toBe(false)
      expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A:  !apiErrors.failedToSendMessage'])
    }
  })
})

describe('two answers at a time', () => {
  it('do not disturb each other: the end of the first leaves the second running', async () => {
    const chat = await open()
    await (await ask(chat, 'first')).send('token', { text: 'one' })
    const second = await ask(chat, 'second')
    await second.send('token', { text: 'two' })
    expect(chat.current.isSending).toBe(true)
    expect(chat.current.streamingStep).toBe('writing')
    expect(onScreen(chat).slice(-2)).toEqual(['Q: second', 'A: two'])
  })

  it('may belong to two conversations', async () => {
    server.chats.set('later', [])
    const chat = render()
    await waitFor(() => expect(chat.current.currentSessionId).toBe('later'))
    const first = await ask(chat, 'first')
    await first.send('token', { text: 'one' })

    act(() => chat.current.switchSession('s'))
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
    expect(chat.current.isSending).toBe(false)
    const second = await ask(chat, 'second')
    act(() => chat.current.switchSession('later'))
    // The first one is still being written: Stop is there, and the box is closed.
    expect(chat.current.isSending).toBe(true)
    await first.send('token', { text: ' and more' })
    expect(onScreen(chat)).toEqual(['Q: first', 'A: one and more'])
    server.say('later', 'ai', 'one is ready')
    await first.finish()
    await waitFor(() => expect(onScreen(chat)).toEqual(['Q: first', 'A: one is ready']))
    expect(chat.current.isSending).toBe(false)

    act(() => chat.current.switchSession('s'))
    expect(chat.current.isSending).toBe(true)
    server.say('s', 'ai', 'two is ready')
    await second.finish()
    expect(onScreen(chat)).toEqual([...OLD, 'Q: second', 'A: two is ready'])
  })

  it('may be stopped one by one', async () => {
    server.chats.set('later', [])
    const chat = render()
    await waitFor(() => expect(chat.current.currentSessionId).toBe('later'))
    await (await ask(chat, 'first')).send('token', { text: 'one' })
    act(() => chat.current.switchSession('s'))
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
    await ask(chat, 'second')
    await act(async () => chat.current.cancelStreaming())
    expect(chat.current.isSending).toBe(false)
    act(() => chat.current.switchSession('later'))
    expect(chat.current.isSending).toBe(true)
    expect(onScreen(chat)).toEqual(['Q: first', 'A: one'])
  })
})

describe('leaving the page', () => {
  it('and coming back finds the answer that is being written, with Stop', async () => {
    const page = visit()
    await waitFor(() => expect(onScreen(page.result)).toEqual(OLD))
    const stream = await ask(page.result, 'new question')
    await stream.send('token', { text: 'part' })
    page.unmount()
    await stream.send('token', { text: ' two' })

    const chat = render()
    await waitFor(() => expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: part two']))
    expect(chat.current.isSending).toBe(true)
    await stream.send('token', { text: ' three' })
    expect(onScreen(chat).at(-1)).toBe('A: part two three')
    server.say('s', 'ai', 'all of it')
    await stream.finish()
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: new question', 'A: all of it'])
  })
})

describe('the conversation of a question', () => {
  it('is the same when the answer cannot be streamed', async () => {
    server.chats.clear()
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 500 })))
    const chat = render()
    await waitFor(() => expect(chat.current.loadingSessions).toBe(false))
    await act(() => chat.current.sendMessageStreaming('first question'))
    expect(chatApi.createSession).toHaveBeenCalledTimes(1)
    expect(onScreen(chat)).toEqual(['Q: first question', 'A: at once'])
  })

  it('is the latest one, also before the list has arrived', async () => {
    let arrive!: () => void
    const arrived = new Promise<void>(resolve => { arrive = resolve })
    vi.mocked(chatApi).listSessions.mockImplementationOnce(async () => {
      await arrived
      return [{ id: 's' }] as Awaited<ReturnType<typeof chatApi.listSessions>>
    })
    const chat = render()
    act(() => { void chat.current.sendMessageStreaming('quick question') })
    const atOnce = onScreen(chat)
    await act(async () => arrive())
    await waitFor(() => expect(streams).toHaveLength(1))
    expect(chatApi.createSession).not.toHaveBeenCalled()
    expect(streams[0].asked.session_id).toBe('s')
    expect(atOnce).toEqual(['Q: quick question', 'A: '])
    expect(onScreen(chat)).toEqual([...OLD, 'Q: quick question', 'A: '])
  })

  it('is not one that has been deleted', async () => {
    server.chats.set('later', [])
    server.say('later', 'human', 'later question')
    const chat = render()
    await waitFor(() => expect(onScreen(chat)).toEqual(['Q: later question']))
    const list = [{ id: 's' }] as Awaited<ReturnType<typeof chatApi.listSessions>>
    vi.mocked(chatApi).listSessions.mockReturnValueOnce(new Promise(resolve => setTimeout(resolve, 50, list)))
    act(() => chat.current.deleteSession('later'))
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
    expect((await ask(chat, 'next question')).asked.session_id).toBe('s')
  })

  it('takes the answer that is being written with it when it is deleted', async () => {
    server.chats.set('later', [])
    const chat = render()
    await waitFor(() => expect(chat.current.currentSessionId).toBe('later'))
    const stream = await ask(chat, 'new question')
    await stream.send('token', { text: 'half an answer' })
    act(() => chat.current.deleteSession('later'))
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
    expect(stream.signal.aborted).toBe(true)
  })

  it('counts as empty only when that is known', async () => {
    const seen = new Set<boolean>()
    const wrapper = ({ children }: { children: ReactNode }) =>
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    const { result: chat } = renderHook(() => {
      const chat = useNotebookChat({ notebookId: 'n', sources: [], contextSelections: {} })
      seen.add(chat.isEmpty)
      return chat
    }, { wrapper })
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
    expect([...seen]).toEqual([false])

    act(() => chat.current.deleteSession('s'))
    await waitFor(() => expect(chat.current.isEmpty).toBe(true))
  })

  it('stays on screen until the next one is loaded', async () => {
    server.chats.set('later', [])
    server.say('later', 'human', 'later question')
    const chat = render()
    await waitFor(() => expect(onScreen(chat)).toEqual(['Q: later question']))
    act(() => chat.current.switchSession('s'))
    expect(onScreen(chat)).toEqual(['Q: later question'])
    await waitFor(() => expect(onScreen(chat)).toEqual(OLD))
  })
})

describe('a question about an image', () => {
  const file = new File(['x'], 'scan.png', { type: 'image/png' })
  const answered = async () => {
    server.say('s', 'human', 'what is this')
    server.say('s', 'ai', 'a scan')
    return server.reply('s') as unknown as Awaited<ReturnType<typeof chatApi.sendWithImage>>
  }

  it('is on screen while the answer is made, then as the server has it', async () => {
    const chat = await open()
    let answer!: () => void
    vi.mocked(chatApi).sendWithImage.mockImplementationOnce(() => new Promise(resolve => {
      answer = () => resolve(answered())
    }))
    act(() => { void chat.current.sendImageMessage('what is this', file) })
    await waitFor(() => expect(chatApi.sendWithImage).toHaveBeenCalledWith('s', 'what is this', file))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: what is this'])
    expect(chat.current.isSending).toBe(true)

    await act(async () => answer())
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual([...OLD, 'Q: what is this', 'A: a scan'])
  })

  it('shows what the server has when the reply got lost', async () => {
    const chat = await open()
    vi.mocked(chatApi).sendWithImage.mockImplementationOnce(async () => {
      await answered()
      throw new Error('connection lost')
    })
    await act(() => chat.current.sendImageMessage('what is this', file))
    expect(chat.current.isSending).toBe(false)
    expect(onScreen(chat)).toEqual([...OLD, 'Q: what is this', 'A: a scan'])
  })
})

describe('Regenerate', () => {
  it('hides the answer it replaces and all after it, and shows the new one', async () => {
    server.say('s', 'human', 'later question')
    server.say('s', 'ai', 'later answer')
    const chat = render()
    await waitFor(() => expect(onScreen(chat)).toHaveLength(4))
    let answer!: () => void
    vi.mocked(chatApi).regenerate.mockImplementationOnce(() => new Promise(resolve => {
      answer = () => {
        server.chats.set('s', server.chats.get('s')!.slice(0, 1))
        server.say('s', 'ai', 'better answer')
        resolve(server.reply('s') as unknown as Awaited<ReturnType<typeof chatApi.regenerate>>)
      }
    }))
    const id = chat.current.messages[1].id
    act(() => { void chat.current.regenerateMessage(id) })
    expect(onScreen(chat)).toEqual(['Q: old question'])
    expect(chat.current.isSending).toBe(true)

    await act(async () => answer())
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual(['Q: old question', 'A: better answer'])
  })

  it('leaves the old answer when there is no new one', async () => {
    const chat = await open()
    let fail!: () => void
    vi.mocked(chatApi).regenerate.mockImplementationOnce(() => new Promise((_, reject) => {
      fail = () => reject(new Error('no new answer'))
    }))
    act(() => { void chat.current.regenerateMessage(chat.current.messages[1].id) })
    expect(onScreen(chat)).toEqual(['Q: old question'])
    await act(async () => fail())
    await waitFor(() => expect(chat.current.isSending).toBe(false))
    expect(onScreen(chat)).toEqual(OLD)
  })
})
