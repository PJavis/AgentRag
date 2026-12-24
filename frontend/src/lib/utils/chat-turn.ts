/**
 * The part of a conversation that only this side has: a question whose answer
 * is on its way, broke off or was stopped. All the rest comes from the server.
 */
export interface ChatTurn<M> {
  /** Ids of the server's messages when it began; unset until they are loaded. */
  known?: Set<string>
  /** What it stands under as long as `known` is unset. */
  before?: M[]
  /** Unset for an answer that is made again: the server has the question. */
  question?: M
  /** The text so far, with the error if it broke. */
  answer?: M
  /** Id of the answer that is made again. */
  replaces?: string
  /** No more of the answer will come. Until then, a new answer in the server's
   *  list is that of somebody else, or the rest of one that was stopped before. */
  ended?: boolean
}

/**
 * What the chat shows: the server's list of the conversation, and of the local
 * turn what that list does not have yet.
 */
export function messagesOnScreen<M extends { id: string; type: 'human' | 'ai'; content: string }>(
  server: M[],
  turn: ChatTurn<M> | undefined,
): M[] {
  if (!turn) return server
  const { known, before = [], question, answer, replaces, ended } = turn
  const list = known ? server : before
  const isKnown = (m: M) => !known || known.has(m.id)

  // The server saves a new answer before it takes the old one away.
  const replaced = list.findIndex(m => m.id === replaces)
  if (ended && replaced < 0 && list.some(m => m.type === 'ai' && !isKnown(m))) return list

  // The server has the question. It may have had it before: one that is asked
  // again because it got no answer stands there once.
  const asked = question ? list.findLastIndex(m => m.type === 'human' && m.content === question.content) : -1
  const hasQuestion = asked >= 0 && !list.slice(asked + 1).some(isKnown)

  // The new answer takes the place of the old one and of all that followed it.
  const kept = replaced < 0 ? list : list.slice(0, replaced)
  return [...kept, hasQuestion ? undefined : question, answer].filter(m => m !== undefined)
}
