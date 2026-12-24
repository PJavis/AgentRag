import { create } from 'zustand'
import type { StreamingStep } from '@/lib/hooks/useNotebookChat'
import type { NotebookChatMessage } from '@/lib/types/api'
import type { ChatTurn } from '@/lib/utils/chat-turn'

/** The last question of a conversation and its answer, as far as the server does not have them. */
export interface NotebookTurn extends ChatTurn<NotebookChatMessage> {
  notebookId: string
  /** The conversation; null until the notebook has one. */
  sessionId: string | null
  /** The request is open. After `ended` only the follow-up questions are missing. */
  running: boolean
  step: StreamingStep
  /** Stop ends the request through it. It also tells this turn from a later one. */
  controller: AbortController
}

/**
 * Not kept in the page: an answer goes on being written while the reader looks at
 * another conversation or another page, and is found there, with Stop, on return.
 */
export const useChatTurnsStore = create<{ turns: NotebookTurn[] }>(() => ({ turns: [] }))
