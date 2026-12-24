'use client'

import { sourceChatApi } from '@/lib/api/source-chat'
import { useConversations } from '@/lib/hooks/use-conversations'
import type { SourceChatSession } from '@/lib/types/api'
import { createNdjsonReader } from '@/lib/utils/ndjson'

/** The chat about one document. */
export function useSourceChat(sourceId: string) {
  const { chat, ask } = useConversations<SourceChatSession>('source', sourceId, {
    list: () => sourceChatApi.listSessions(sourceId),
    get: (sessionId) => sourceChatApi.getSession(sourceId, sessionId),
    create: (data) => sourceChatApi.createSession(sourceId, data),
    update: (sessionId, changes) => sourceChatApi.updateSession(sourceId, sessionId, changes),
    remove: (sessionId) => sourceChatApi.deleteSession(sourceId, sessionId),
  })

  const sendMessage = (message: string, modelOverride?: string, verbosity?: 'concise' | 'detailed' | null) =>
    ask(message, async (session, answer) => {
      const body = await sourceChatApi.sendMessage(sourceId, session.id, {
        message,
        model_override: modelOverride ?? session.model,
        verbosity: verbosity ?? undefined,
      }, answer.signal)
      if (!body) throw new Error('No response body')

      const reader = body.getReader()
      // Keeps decoder state + the unfinished line across chunks (multi-byte
      // Vietnamese characters and JSON lines can be cut between reads).
      const readLines = createNdjsonReader()
      while (true) {
        const { done, value } = await reader.read()
        for (const line of readLines(value, done)) {
          let data
          try {
            data = JSON.parse(line)
          } catch {
            continue
          }
          if (data.type === 'user') answer.step('retrieve') // the server has the question
          else if (data.type === 'ai') answer.add(data.content || '')
          // The sources, for the [n] in the text, come after it, with the follow-up questions.
          else if (data.type === 'context') answer.complete({ citations: data.citations, follow_ups: data.follow_ups })
          else if (data.type === 'error') throw new Error(data.message || 'stream error')
        }
        if (done) return
      }
    })

  return { ...chat, sendMessage }
}
