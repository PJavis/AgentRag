import { describe, expect, it } from 'vitest'
import { messagesOnScreen, type ChatTurn } from './chat-turn'

const human = (id: string, content = id) => ({ id, type: 'human' as const, content })
const ai = (id: string) => ({ id, type: 'ai' as const, content: id })

const old = [human('q1'), ai('a1'), human('q2'), ai('a2')]
const [question, answer] = [human('local-q', 'my question'), ai('local-a')]
const mine = human('q3', 'my question')
const turn = (more: Partial<ChatTurn<typeof question | typeof answer>> = {}) =>
  ({ known: new Set(old.map(m => m.id)), question, answer, ...more })

describe('messagesOnScreen', () => {
  it('is the list of the server when nothing is on its way', () => {
    expect(messagesOnScreen(old, undefined)).toBe(old)
  })

  it('puts the question and its answer under a list that has neither', () => {
    expect(messagesOnScreen(old, turn())).toEqual([...old, question, answer])
  })

  it('shows the question once when the server has it', () => {
    expect(messagesOnScreen([...old, mine], turn())).toEqual([...old, mine, answer])
  })

  it('shows the answer once when the server has that too', () => {
    const all = [...old, mine, ai('a3')]
    expect(messagesOnScreen(all, turn({ ended: true }))).toBe(all)
  })

  it('shows a question once that is asked again because it got no answer', () => {
    const unanswered = [...old, mine]
    const known = new Set(unanswered.map(m => m.id))
    expect(messagesOnScreen(unanswered, turn({ known }))).toEqual([...unanswered, answer])
    expect(messagesOnScreen([], turn({ known: undefined, before: unanswered }))).toEqual([...unanswered, answer])
  })

  it('shows a question twice that is asked again after an answer', () => {
    const answered = [...old, mine, ai('a3')]
    const known = new Set(answered.map(m => m.id))
    expect(messagesOnScreen(answered, turn({ known }))).toEqual([...answered, question, answer])
  })

  it('leaves the question alone when it was stopped before the first word', () => {
    const stopped = turn({ answer: undefined, ended: true })
    expect(messagesOnScreen(old, stopped)).toEqual([...old, question])
    expect(messagesOnScreen([...old, mine], stopped)).toEqual([...old, mine])
  })

  it('stands under what was on screen until the list is loaded', () => {
    const stopped = [...old, human('stopped-q'), ai('stopped-a')]
    expect(messagesOnScreen(old, turn({ known: undefined, before: stopped }))).toEqual([...stopped, question, answer])
  })

  describe('next to somebody else in the same conversation', () => {
    it('shows the running answer also when another one is ready first', () => {
      const all = [...old, mine, human('theirs'), ai('to them')]
      expect(messagesOnScreen(all, turn())).toEqual([...all, answer])
    })

    it('shows the question also when only theirs has arrived', () => {
      const all = [...old, human('theirs')]
      expect(messagesOnScreen(all, turn())).toEqual([...all, question, answer])
    })

    it('does not repeat its answer under a question that came later', () => {
      const all = [...old, mine, ai('a3'), human('theirs')]
      expect(messagesOnScreen(all, turn({ ended: true }))).toBe(all)
    })
  })

  describe('for an answer that is made again', () => {
    const again = { question: undefined, answer: undefined, replaces: 'a1' }

    it('hides that answer and what came after it', () => {
      expect(messagesOnScreen(old, turn(again))).toEqual([human('q1')])
    })

    it('hides them also when the text of a stopped answer arrives late', () => {
      const all = [...old, mine, ai('stopped')]
      expect(messagesOnScreen(all, turn(again))).toEqual([human('q1')])
      expect(messagesOnScreen(all, turn({ ...again, answer, ended: true }))).toEqual([human('q1'), answer])
    })

    it('shows the new one in its place', () => {
      expect(messagesOnScreen(old, turn({ ...again, answer, ended: true }))).toEqual([human('q1'), answer])
    })

    it('shows it once when the server has replaced the old one', () => {
      const all = [human('q1'), ai('a1-new')]
      expect(messagesOnScreen(all, turn({ ...again, answer, ended: true }))).toBe(all)
    })
  })
})
