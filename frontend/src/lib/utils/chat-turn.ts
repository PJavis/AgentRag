/**
 * The part of a conversation that only this side has: a question whose answer
 * is on its way, broke off or was stopped. All the rest comes from the server.
 */
export interface ChatTurn<M> {
  /** The conversation it belongs to; null until there is one. */
  sessionId: string | null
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
}

/**
 * What the chat shows: the server's list of the conversation, and of the local
 * turn what that list does not have yet.
 */
export function messagesOnScreen<M extends { id: string; type: 'human' | 'ai' }>(
  server: M[],
  turn: ChatTurn<M> | null,
  sessionId: string | null,
): M[] {
  if (!turn || turn.sessionId !== sessionId) return server
  const { known, before = [], question, answer, replaces } = turn
  if (!known) return [...before, question, answer].filter(m => m !== undefined)

  // What came to the list since the turn began belongs to it. An answer at the
  // end means that the server has all of it.
  const saved = server.filter(m => !known.has(m.id))
  if (saved.at(-1)?.type === 'ai') return server

  // The new answer takes the place of the old one and of all that followed it.
  const replaced = server.findIndex(m => m.id === replaces)
  const kept = replaced < 0 ? server : server.slice(0, replaced)
  return [...kept, saved.length ? undefined : question, answer].filter(m => m !== undefined)
}
