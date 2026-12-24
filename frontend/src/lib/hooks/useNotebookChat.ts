'use client'

import { useMemo } from 'react'
import { toast } from 'sonner'
import type { ContextMode } from '@/app/(dashboard)/notebooks/[id]/page'
import { chatApi } from '@/lib/api/chat'
import { getApiUrl } from '@/lib/config'
import { bubble, useConversations } from '@/lib/hooks/use-conversations'
import { useTranslation } from '@/lib/hooks/use-translation'
import { useAuthStore } from '@/lib/stores/auth-store'
import type {
  DomainFilterValue,
  NotebookChatSession,
  SendNotebookChatMessageRequest,
  SourceListResponse,
} from '@/lib/types/api'
import { getApiErrorMessage } from '@/lib/utils/error-handler'

interface UseNotebookChatParams {
  notebookId: string
  sources: SourceListResponse[]
  contextSelections: Record<string, ContextMode>
}

/** Without its empty fields: for the server, what is not there is no filter. */
function filledIn(filter?: DomainFilterValue | null): DomainFilterValue | undefined {
  const { system, specialties } = filter ?? {}
  if (!system && !specialties?.length) return undefined
  return { ...(system ? { system } : {}), ...(specialties?.length ? { specialties } : {}) }
}

/** The chat of a notebook. */
export function useNotebookChat({ notebookId, sources, contextSelections }: UseNotebookChatParams) {
  const { t } = useTranslation()
  const { chat, ask, startTurn, openSession, reloadSession, serverMessages } =
    useConversations<NotebookChatSession>('notebook', notebookId, {
      list: () => chatApi.listSessions(notebookId),
      get: chatApi.getSession,
      create: (data) => chatApi.createSession({ notebook_id: notebookId, ...data }),
      update: chatApi.updateSession,
      remove: chatApi.deleteSession,
    })

  // What a question may search. The list of sources loads in pages, so the
  // un-ticked ones are named and the server searches the rest of the notebook.
  // With nothing ticked it gets no list and searches everything.
  const excludedSourceIds = useMemo(() => {
    const off = sources.filter(s => contextSelections[s.id] === 'off').map(s => s.id)
    return off.length === sources.length ? undefined : off
  }, [sources, contextSelections])

  // Send a question and show the answer while /chat/execute-stream writes it.
  // When the server refuses to stream, /chat/execute answers in one piece.
  const sendMessageStreaming = (
    message: string,
    modelOverride?: string,
    domainFilter?: DomainFilterValue | null,
    verbosity?: 'concise' | 'detailed' | null,
    // To ask about these sources only, whatever is ticked
    sourceIds?: string[]
  ) => ask(message, async (session, answer) => {
    const request: SendNotebookChatMessageRequest = {
      session_id: session.id,
      message,
      ...(sourceIds ? { source_ids: sourceIds } : { excluded_source_ids: excludedSourceIds }),
      model_override: modelOverride ?? session.model,
      domain_filter: filledIn(domainFilter),
      verbosity: verbosity ?? undefined,
    }
    const token = useAuthStore.getState().token
    // When the connection is lost here, the question may have arrived. Sent again, it
    // would be asked twice: Retry leaves that to the reader.
    const response = await fetch(`${await getApiUrl()}/api/chat/execute-stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(request),
      signal: answer.signal,
    })
    if (!response.ok) {
      console.warn('no streaming, status', response.status)
      answer.complete((await chatApi.sendMessage(request)).messages.at(-1))
      return
    }

    const reader = response.body!.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let failure = ''
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      // SSE frames are separated by blank line ("\n\n").
      let sep
      while ((sep = buffer.indexOf('\n\n')) !== -1) {
        const frame = buffer.slice(0, sep)
        buffer = buffer.slice(sep + 2)
        let eventName = 'message'
        let dataLine = ''
        for (const line of frame.split('\n')) {
          if (line.startsWith('event: ')) eventName = line.slice(7).trim()
          else if (line.startsWith('data: ')) dataLine = line.slice(6)
        }
        if (!dataLine) continue
        let data
        try {
          data = JSON.parse(dataLine)
        } catch {
          continue
        }
        if (eventName === 'status' && typeof data.step === 'string') {
          answer.step(data.step)
        } else if (eventName === 'token' && typeof data.text === 'string') {
          answer.add(data.text)
        } else if (eventName === 'done') {
          answer.complete({ reasoning_path: data.reasoning_path })
        } else if (eventName === 'error') {
          // Backend emits {"message": ...}; older paths use {"detail": ...}.
          // Read on: at the end of the stream the server has saved the text.
          failure = String(data.message || data.detail || 'stream error')
        }
      }
    }
    if (failure) throw new Error(failure)
  }, sourceIds)

  // Send a message with an attached image — routes to /chat/with-image
  // (ad-hoc multimodal Q&A, no retrieval, vision LLM grounds on the bytes).
  const sendImageMessage = async (message: string, file: File) => {
    const handle = startTurn({ question: bubble('human', message || 'Mô tả hình này') })
    const { update, signal } = handle
    let sessionId: string | null = null
    try {
      sessionId = (await openSession(message || file.name, handle)).id
      const response = await chatApi.sendWithImage(sessionId, message, file)
      update({ answer: response?.messages?.at(-1) })
    } catch (err: unknown) {
      if (!signal.aborted) {
        console.error('sendImageMessage error', err)
        toast.error(getApiErrorMessage(err, (key) => t(key), 'apiErrors.failedToSendMessage'))
      }
    }
    update({ ended: true })
    if (sessionId) await reloadSession(sessionId)
    update({ running: false })
  }

  // Regenerate a specific assistant message
  const regenerateMessage = async (
    assistantMessageId: string,
    domainFilter?: DomainFilterValue | null,
    verbosity?: 'concise' | 'detailed' | null
  ) => {
    const sessionId = chat.currentSessionId
    if (!sessionId) return
    // Optimistic: drop the stale assistant bubble AND every turn after it.
    // Regenerating invalidates that downstream conversation branch — the
    // server will purge them too, but pre-emptively hide them so the user
    // does not see ghost turns during the round-trip.
    const { update } = startTurn({
      replaces: assistantMessageId,
      known: new Set(serverMessages.map(m => m.id)),
    })
    try {
      const response = await chatApi.regenerate({
        session_id: sessionId,
        assistant_message_id: assistantMessageId,
        excluded_source_ids: excludedSourceIds,
        domain_filter: filledIn(domainFilter),
        verbosity: verbosity ?? undefined,
        model_override: chat.modelOverride,
      })
      update({ answer: response?.messages?.at(-1), ended: true })
    } catch (err: unknown) {
      console.error('Error regenerating message:', err)
      toast.error(getApiErrorMessage(err, (key) => t(key), 'apiErrors.failedToSendMessage'))
      // The old answer is still there.
      update({ replaces: undefined })
    }
    await reloadSession(sessionId)
    update({ running: false })
  }

  return { ...chat, sendMessageStreaming, sendImageMessage, regenerateMessage }
}
