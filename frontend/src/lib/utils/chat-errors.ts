/**
 * Detecting failed chat turns.
 *
 * The backend persists an agent failure as a normal AI message
 * (`reasoning_path: 'error'`, answer `⚠️ Agent failed: <Exc>: <msg>`), and a
 * stream can also break mid-answer (client-side `error`). Both used to render
 * as ordinary answers with feedback/save buttons — or trigger a silent full
 * re-run. These helpers let the UI show an error state with Retry instead.
 */

const AGENT_FAILED_PREFIX = '⚠️ Agent failed:'

interface ChatLikeMessage {
  type: 'human' | 'ai'
  content: string
  reasoning_path?: string | null
  error?: string | null
  question?: string
  source_ids?: string[] | null
}

export interface ChatFailure {
  failed: boolean
  /** Stopped or broken off, and saved as far as it got: an answer, but not all of it. */
  incomplete: boolean
  /** Technical detail for the collapsed line under the friendly message. */
  detail: string
  /** Answer text produced before the failure (shown above the error). */
  partial: string
}

export function chatFailure(message: ChatLikeMessage): ChatFailure {
  if (message.type !== 'ai') return { failed: false, incomplete: false, detail: '', partial: '' }
  if (message.error) {
    return { failed: true, incomplete: false, detail: message.error, partial: message.content }
  }
  if (message.reasoning_path === 'error') {
    const content = message.content.trim()
    const detail = content.startsWith(AGENT_FAILED_PREFIX)
      ? content.slice(AGENT_FAILED_PREFIX.length).trim()
      : content
    return { failed: true, incomplete: false, detail, partial: '' }
  }
  return { failed: false, incomplete: message.reasoning_path === 'interrupted', detail: '', partial: '' }
}

/** What the AI message at `index` was to answer, for Retry, and from which
 *  sources if the question named them (a quick summary). */
export function retryQuestionFor(messages: ChatLikeMessage[], index: number) {
  const failed = messages[index]
  if (failed.question) return { text: failed.question, sourceIds: failed.source_ids ?? undefined }
  const asked = messages.slice(0, index).findLast(m => m.type === 'human')
  return asked ? { text: asked.content, sourceIds: asked.source_ids ?? undefined } : null
}

interface IdentifiedMessage {
  id: string
  type: 'human' | 'ai'
  error?: string | null
}

/**
 * Reconcile local messages with a fresh server copy without losing a
 * client-side failure. When the answer failed, the server has only the
 * question, and a plain `setMessages(server)` (run whenever a send finishes)
 * erased the error bubble and its Retry one tick after it rendered. It is kept
 * after the question. An answer at the end means that only the connection was
 * lost: the server saves all of it before it sends the first word.
 */
export function mergeServerMessages<T extends IdentifiedMessage>(server: T[], local: T[]): T[] {
  const failures = server.at(-1)?.type === 'ai' ? [] : local.filter(m => m.error)
  return failures.length ? [...server, ...failures] : server
}

/** A new turn supersedes an earlier failed one (it would sort after it otherwise). */
export function dropClientFailures<T extends IdentifiedMessage>(messages: T[]): T[] {
  return messages.some(m => m.error) ? messages.filter(m => !m.error) : messages
}
