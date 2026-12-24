import { create } from 'zustand'
import type { ChatMessage } from '@/lib/types/api'
import type { ChatTurn } from '@/lib/utils/chat-turn'

/** What the agent is doing: the steps of `event: status`, and a few of this side. */
export type StreamingStep =
  | 'idle'
  | 'connecting'
  | 'chitchat'
  | 'classify'
  | 'structured_reasoning'
  | 'retrieve'
  | 'decide'
  | 'tool'
  | 'answer'
  | 'writing'
  | 'finalizing'

/** The last question of a conversation and its answer, as far as the server does not have them. */
export interface LocalTurn extends ChatTurn<ChatMessage> {
  /** 'notebook:<id>' or 'source:<id>': what it is about. */
  scope: string
  /** The conversation; null until there is one. */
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
export const useChatTurnsStore = create<{ turns: LocalTurn[] }>(() => ({ turns: [] }))
