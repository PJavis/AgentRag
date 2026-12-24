import { describe, expect, it } from 'vitest'
import { messagesOnScreen, type ChatTurn } from './chat-turn'

const human = (id: string) => ({ id, type: 'human' as const })
const ai = (id: string) => ({ id, type: 'ai' as const })

const old = [human('q1'), ai('a1'), human('q2'), ai('a2')]
const [question, answer] = [human('local-q'), ai('local-a')]
const turn = (more: Partial<ChatTurn<typeof question | typeof answer>> = {}) =>
  ({ sessionId: 's', known: new Set(old.map(m => m.id)), question, answer, ...more })

describe('messagesOnScreen', () => {
  it('is the list of the server when nothing is on its way', () => {
    expect(messagesOnScreen(old, null, 's')).toBe(old)
  })

  it('puts the question and its answer under a list that has neither', () => {
    expect(messagesOnScreen(old, turn(), 's')).toEqual([...old, question, answer])
  })

  it('shows the question once when the server has it', () => {
    expect(messagesOnScreen([...old, human('q3')], turn(), 's')).toEqual([...old, human('q3'), answer])
  })

  it('shows the answer once when the server has that too', () => {
    const all = [...old, human('q3'), ai('a3')]
    expect(messagesOnScreen(all, turn(), 's')).toBe(all)
  })

  it('leaves the question alone when it was stopped before the first word', () => {
    expect(messagesOnScreen(old, turn({ answer: undefined }), 's')).toEqual([...old, question])
    expect(messagesOnScreen([...old, human('q3')], turn({ answer: undefined }), 's')).toEqual([...old, human('q3')])
  })

  it('keeps out of other conversations', () => {
    expect(messagesOnScreen(old, turn(), 'other')).toBe(old)
    expect(messagesOnScreen(old, turn({ sessionId: null }), 's')).toBe(old)
  })

  it('stands under what was on screen until the list is loaded', () => {
    const stopped = [...old, human('stopped-q'), ai('stopped-a')]
    expect(messagesOnScreen(old, turn({ known: undefined, before: stopped }), 's')).toEqual([...stopped, question, answer])
  })

  describe('for an answer that is made again', () => {
    const again = { question: undefined, answer: undefined, replaces: 'a1' }

    it('hides that answer and what came after it', () => {
      expect(messagesOnScreen(old, turn(again), 's')).toEqual([human('q1')])
    })

    it('shows the new one in its place', () => {
      expect(messagesOnScreen(old, turn({ ...again, answer }), 's')).toEqual([human('q1'), answer])
    })

    it('shows it once when the server has replaced the old one', () => {
      const all = [human('q1'), ai('a1-new')]
      expect(messagesOnScreen(all, turn({ ...again, answer }), 's')).toBe(all)
    })
  })
})
