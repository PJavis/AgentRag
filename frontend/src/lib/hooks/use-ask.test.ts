import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { toast } from 'sonner'
import { searchApi } from '@/lib/api/search'
import { useAsk } from './use-ask'

vi.mock('@/lib/api/search', () => ({ searchApi: { askKnowledgeBase: vi.fn() } }))
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

const event = (data: object) => new TextEncoder().encode(`data: ${JSON.stringify(data)}\n\n`)

/** A server that sends what the test pushes. */
function server() {
  let out!: ReadableStreamDefaultController<Uint8Array>
  const stream = new ReadableStream<Uint8Array>({ start: (c) => { out = c } })
  vi.mocked(searchApi.askKnowledgeBase).mockResolvedValue(stream)
  return {
    send: (bytes: Uint8Array) => act(async () => { out.enqueue(bytes); await new Promise((r) => setTimeout(r)) }),
    end: () => act(async () => { out.close(); await new Promise((r) => setTimeout(r)) }),
  }
}

describe('useAsk', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows the answer while it is written, then the final text with its citations', async () => {
    const { send, end } = server()
    const { result } = renderHook(() => useAsk())
    await act(async () => { void result.current.sendAsk('Liều?') })
    expect(searchApi.askKnowledgeBase).toHaveBeenCalledWith({ question: 'Liều?' }, expect.any(AbortSignal))

    const first = event({ type: 'answer', content: 'Liều ' })
    await send(first.slice(0, 32)) // cut inside the letter ề
    await send(first.slice(32))
    await send(event({ type: 'answer', content: '500 mg [1]' }))
    expect(result.current).toMatchObject({ answer: 'Liều 500 mg [1]', isStreaming: true, citations: [] })

    const citation = { document_title: 'Phác đồ', source_id: 's1' }
    await send(event({ type: 'final_answer', content: 'Liều 500 mg [1].', citations: [citation] }))
    await send(event({ type: 'complete' }))
    await end()
    expect(result.current).toMatchObject({ answer: 'Liều 500 mg [1].', isStreaming: false, citations: [citation] })
    expect(toast.error).not.toHaveBeenCalled()
  })

  it('says so when the model failed', async () => {
    const { send, end } = server()
    const { result } = renderHook(() => useAsk())
    await act(async () => { void result.current.sendAsk('Liều?') })
    await send(event({ type: 'error', message: 'model is down' }))
    await end()
    expect(result.current).toMatchObject({ answer: '', isStreaming: false })
    expect(toast.error).toHaveBeenCalledOnce()
  })

  it('shows only the answer to the newest question', async () => {
    const first = server()
    const { result } = renderHook(() => useAsk())
    await act(async () => { void result.current.sendAsk('Liều?') })
    await first.send(event({ type: 'answer', content: 'cũ' }))
    const second = server()
    await act(async () => { void result.current.sendAsk('Chỉ định?') })
    await first.send(event({ type: 'answer', content: ' cũ' }))
    await second.send(event({ type: 'answer', content: 'mới' }))
    await first.end()
    expect(result.current).toMatchObject({ answer: 'mới', isStreaming: true })
    await second.end()
    expect(result.current).toMatchObject({ answer: 'mới', isStreaming: false })
    expect(toast.error).not.toHaveBeenCalled()
  })
})
