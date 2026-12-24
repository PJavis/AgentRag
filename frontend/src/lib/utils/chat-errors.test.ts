import { describe, expect, it } from 'vitest'
import { chatFailure, dropClientFailures, mergeServerMessages, retryQuestionFor } from './chat-errors'

describe('chatFailure', () => {
  it('flags a server-side agent failure persisted as an answer', () => {
    const f = chatFailure({
      type: 'ai',
      content: '⚠️ Agent failed: APIConnectionError: Connection refused',
      reasoning_path: 'error',
    })
    expect(f.failed).toBe(true)
    expect(f.detail).toBe('APIConnectionError: Connection refused')
    expect(f.partial).toBe('')
  })

  it('flags a stream that broke mid-answer and keeps the partial text', () => {
    const f = chatFailure({ type: 'ai', content: 'Nguyên nhân gồm', error: 'HTTP 502' })
    expect(f).toEqual({ failed: true, incomplete: false, detail: 'HTTP 502', partial: 'Nguyên nhân gồm' })
  })

  it('tells an answer that was stopped or broke off from one that failed', () => {
    const f = chatFailure({ type: 'ai', content: 'Nguyên nhân gồm', reasoning_path: 'interrupted' })
    expect(f).toEqual({ failed: false, incomplete: true, detail: '', partial: '' })
  })

  it('does not flag a normal answer', () => {
    expect(chatFailure({ type: 'ai', content: 'Câu trả lời', reasoning_path: 'rag' }))
      .toEqual({ failed: false, incomplete: false, detail: '', partial: '' })
  })

  it('never flags a human message', () => {
    expect(chatFailure({ type: 'human', content: 'x', error: 'boom' }).failed).toBe(false)
  })
})

describe('retryQuestionFor', () => {
  const messages = [
    { type: 'human' as const, content: 'câu 1' },
    { type: 'ai' as const, content: 'trả lời 1' },
    { type: 'human' as const, content: 'câu 2' },
    { type: 'ai' as const, content: '⚠️ Agent failed: X', reasoning_path: 'error' },
  ]

  it('returns the question right before the failed answer', () => {
    expect(retryQuestionFor(messages, 3)).toEqual({ text: 'câu 2' })
  })

  it('returns the sources that a stored question names', () => {
    const summary = { type: 'human' as const, content: 'tóm tắt', source_ids: ['a'] }
    expect(retryQuestionFor([...messages, summary, messages[3]], 5)).toEqual({ text: 'tóm tắt', sourceIds: ['a'] })
  })

  it('returns the question that the failed answer carries', () => {
    const failed = { type: 'ai' as const, content: '', error: 'offline', question: 'câu 3' }
    expect(retryQuestionFor([...messages, failed], 4)).toEqual({ text: 'câu 3' })
  })

  it('returns null when there is no earlier question', () => {
    expect(retryQuestionFor([{ type: 'ai' as const, content: 'x' }], 0)).toBeNull()
  })
})

describe('mergeServerMessages', () => {
  type Message = { id: string; type: 'human' | 'ai'; content: string; error?: string }
  const q: Message = { id: 'srv-q', type: 'human', content: 'question' }
  const local: Message[] = [
    { id: 'temp-user-1', type: 'human', content: 'question' },
    { id: 'temp-ai-1', type: 'ai', content: 'partial', error: 'stream error' },
  ]

  it('keeps a client-side failure when the server has no answer', () => {
    // Used to be wiped by setMessages(server) the tick after isSending flipped.
    expect(mergeServerMessages([q], local)).toEqual([q, local[1]])
  })

  it('returns the server copy untouched when it has the answer', () => {
    const server: Message[] = [q, { id: 'srv-a', type: 'ai', content: 'answer' }]
    expect(mergeServerMessages(server, local)).toBe(server)
  })

  it('returns the server copy untouched when nothing failed', () => {
    const server = [q]
    expect(mergeServerMessages(server, [local[0]])).toBe(server)
  })
})

describe('dropClientFailures', () => {
  it('removes earlier failed bubbles when a new turn starts', () => {
    const msgs = [{ id: 'a', type: 'ai' as const, error: 'x' }, { id: 'b', type: 'ai' as const }]
    expect(dropClientFailures(msgs)).toEqual([msgs[1]])
  })
})
