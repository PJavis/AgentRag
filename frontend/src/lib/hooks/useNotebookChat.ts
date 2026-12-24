'use client'

import { useState, useCallback, useEffect, useMemo } from 'react'
import { useQuery, useMutation, useQueryClient, keepPreviousData, onlineManager } from '@tanstack/react-query'
import { toast } from 'sonner'
import { getApiErrorMessage } from '@/lib/utils/error-handler'
import { useTranslation } from '@/lib/hooks/use-translation'
import { chatApi } from '@/lib/api/chat'
import { QUERY_KEYS } from '@/lib/api/query-client'
import { getApiUrl } from '@/lib/config'
import { useAuthStore } from '@/lib/stores/auth-store'
import { useChatTurnsStore, type NotebookTurn } from '@/lib/stores/chat-turns-store'
import { messagesOnScreen } from '@/lib/utils/chat-turn'
import {
  NotebookChatMessage,
  NotebookChatSession,
  CreateNotebookChatSessionRequest,
  UpdateNotebookChatSessionRequest,
  SendNotebookChatMessageRequest,
  SourceListResponse,
  DomainFilterValue
} from '@/lib/types/api'
import type { ContextMode } from '@/app/(dashboard)/notebooks/[id]/page'

// Live streaming step surfaced to the UI flow indicator. Mirrors the backend
// `event: status` step values plus a few client-side phases.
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

interface UseNotebookChatParams {
  notebookId: string
  sources: SourceListResponse[]
  contextSelections: Record<string, ContextMode>
}

interface TurnHandle {
  /** Does nothing any more once another turn has taken its place. */
  update: (changes: Partial<NotebookTurn>) => void
  signal: AbortSignal
}

const NO_MESSAGES: NotebookChatMessage[] = []

const bubble = (type: 'human' | 'ai', content: string): NotebookChatMessage => ({
  id: `temp-${type}-${Date.now()}`, type, content, timestamp: new Date().toISOString(),
})

export function useNotebookChat({ notebookId, sources, contextSelections }: UseNotebookChatParams) {
  const { t } = useTranslation()
  const queryClient = useQueryClient()
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null)
  // Each conversation has its own: an answer that is written in one does not hold
  // up another. With findLast a question that did not know its conversation yet
  // comes before what was already running there.
  const isHere = (t: NotebookTurn) => t.notebookId === notebookId && t.sessionId === currentSessionId
  const turn = useChatTurnsStore(state => state.turns.findLast(isHere))
  // Pending model override for when user changes model before a session exists
  const [pendingModelOverride, setPendingModelOverride] = useState<string | null>(null)

  // Fetch sessions for this notebook
  const sessionsQuery = {
    queryKey: QUERY_KEYS.notebookChatSessions(notebookId),
    queryFn: () => chatApi.listSessions(notebookId),
  }
  const {
    data: sessions = [],
    isLoading: loadingSessions,
    refetch: refetchSessions
  } = useQuery({ ...sessionsQuery, enabled: !!notebookId })

  // Fetch current session with messages
  const sessionQuery = (sessionId: string) => ({
    queryKey: QUERY_KEYS.notebookChatSession(sessionId),
    queryFn: () => chatApi.getSession(sessionId),
  })
  const { data: loadedSession, isPlaceholderData } = useQuery({
    ...sessionQuery(currentSessionId!),
    enabled: !!notebookId && !!currentSessionId,
    // The open conversation stays on screen until the next one is loaded.
    placeholderData: keepPreviousData,
  })
  const currentSession = isPlaceholderData ? undefined : loadedSession
  const serverMessages = (currentSessionId && loadedSession?.messages) || NO_MESSAGES

  // Worked out from what the server has, never copied from it: a copy went back
  // to an older state whenever a request had ended.
  const messages = useMemo(
    () => messagesOnScreen(serverMessages, isPlaceholderData ? undefined : turn),
    [serverMessages, isPlaceholderData, turn]
  )
  const isSending = !!turn?.running

  // Auto-select most recent session when sessions are loaded
  useEffect(() => {
    if (sessions.length > 0 && !currentSessionId) {
      // Sessions are sorted by created date desc from API
      const mostRecentSession = sessions[0]
      setCurrentSessionId(mostRecentSession.id)
    }
  }, [sessions, currentSessionId])

  // Create session mutation
  const createSessionMutation = useMutation({
    mutationFn: (data: CreateNotebookChatSessionRequest) =>
      chatApi.createSession(data),
    onSuccess: (newSession) => {
      queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.notebookChatSessions(notebookId)
      })
      setCurrentSessionId(newSession.id)
      toast.success(t('chat.sessionCreated'))
    },
    onError: (err: unknown) => {
      const error = err as { response?: { data?: { detail?: string } }, message?: string };
      toast.error(getApiErrorMessage(error.response?.data?.detail || error.message, (key) => t(key), 'apiErrors.failedToCreateSession'))
    }
  })

  // Update session mutation
  const updateSessionMutation = useMutation({
    mutationFn: ({ sessionId, data }: {
      sessionId: string
      data: UpdateNotebookChatSessionRequest
    }) => chatApi.updateSession(sessionId, data),
    onSuccess: () => {
      queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.notebookChatSessions(notebookId)
      })
      queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.notebookChatSession(currentSessionId!)
      })
      toast.success(t('chat.sessionUpdated'))
    },
    onError: (err: unknown) => {
      const error = err as { response?: { data?: { detail?: string } }, message?: string };
      toast.error(getApiErrorMessage(error.response?.data?.detail || error.message, (key) => t(key), 'apiErrors.failedToUpdateSession'))
    }
  })

  // Delete session mutation
  const deleteSessionMutation = useMutation({
    mutationFn: (sessionId: string) =>
      chatApi.deleteSession(sessionId),
    onSuccess: (_, deletedId) => {
      // Out of the list at once: the latest one of it is opened next.
      queryClient.setQueryData<NotebookChatSession[]>(
        QUERY_KEYS.notebookChatSessions(notebookId),
        list => list?.filter(s => s.id !== deletedId)
      )
      queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.notebookChatSessions(notebookId)
      })
      if (currentSessionId === deletedId) setCurrentSessionId(null)
      toast.success(t('chat.sessionDeleted'))
    },
    onError: (err: unknown) => {
      const error = err as { response?: { data?: { detail?: string } }, message?: string };
      toast.error(getApiErrorMessage(error.response?.data?.detail || error.message, (key) => t(key), 'apiErrors.failedToDeleteSession'))
    }
  })

  // What a question may search. The list of sources loads in pages, so the
  // un-ticked ones are named and the server searches the rest of the notebook.
  // With nothing ticked it gets no list and searches everything.
  const excludedSourceIds = useMemo(() => {
    const off = sources.filter(s => contextSelections[s.id] === 'off').map(s => s.id)
    return off.length === sources.length ? undefined : off
  }, [sources, contextSelections])

  const reloadSession = (sessionId: string) =>
    queryClient.invalidateQueries({ queryKey: QUERY_KEYS.notebookChatSession(sessionId) })

  // Puts a turn on screen. One at a time in a conversation.
  const startTurn = (bubbles: Partial<NotebookTurn>): TurnHandle => {
    if (isSending) turn?.controller.abort()
    const controller = new AbortController()
    const started: NotebookTurn = {
      notebookId,
      sessionId: currentSessionId,
      // A question that failed goes: with Retry it would stand there twice.
      before: turn?.answer?.error ? serverMessages : messages,
      running: true,
      step: 'idle',
      controller,
      ...bubbles,
    }
    useChatTurnsStore.setState(({ turns }) => ({ turns: [...turns.filter(t => !isHere(t)), started] }))
    return {
      update: changes => useChatTurnsStore.setState(({ turns }) => ({
        turns: turns.map(t => (t.controller === controller ? { ...t, ...changes } : t)),
      })),
      signal: controller.signal,
    }
  }

  // The conversation a turn belongs to, opened if the notebook has none yet.
  const openSession = async (question: string, { update, signal }: TurnHandle) => {
    // What is loaded already, else one request; Stop ends the waiting for it. Without a
    // connection it would wait for that: the question is to fail at once, with Retry.
    const load = <T,>(query: { queryKey: readonly unknown[]; queryFn: () => Promise<T> }) => {
      const loaded = () => queryClient.getQueryData<T>(query.queryKey)
      if (!onlineManager.isOnline()) return loaded()
      return Promise.race([
        queryClient.fetchQuery({ ...query, staleTime: Infinity, retry: false }).catch(loaded),
        new Promise<never>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason))),
      ])
    }
    let sessionId = currentSessionId
    if (!sessionId) {
      // The list may still be on its way. Without it, a quick question would open
      // a conversation of its own next to the one it belongs to.
      sessionId = (await load(sessionsQuery))?.[0]?.id ?? null
    }
    if (!sessionId) {
      const newSession = await chatApi.createSession({
        notebook_id: notebookId,
        title: question.length > 30 ? `${question.substring(0, 30)}...` : question,
        // Include pending model override when creating session
        model_override: pendingModelOverride ?? undefined
      })
      sessionId = newSession.id
      queryClient.setQueryData(QUERY_KEYS.notebookChatSession(sessionId), { ...newSession, messages: [] })
      queryClient.invalidateQueries({ queryKey: QUERY_KEYS.notebookChatSessions(notebookId) })
      // Clear pending model override now that it's applied to the session
      setPendingModelOverride(null)
    }
    setCurrentSessionId(sessionId)
    update({ sessionId })

    // Loaded already, unless this is quick or the server got more than we know:
    // the text of a stopped answer, a question whose request broke.
    const session = await load(sessionQuery(sessionId))
    update({ known: new Set(session?.messages.map(m => m.id)) })
    return { sessionId, model: session?.model_override ?? undefined }
  }

  // Send a message with an attached image — routes to /chat/with-image
  // (ad-hoc multimodal Q&A, no retrieval, vision LLM grounds on the bytes).
  const sendImageMessage = async (message: string, file: File) => {
    const started = startTurn({ question: bubble('human', message || 'Mô tả hình này') })
    const { update, signal } = started
    let sessionId: string | null = null
    try {
      sessionId = (await openSession(message || file.name, started)).sessionId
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

  // Send a question and show the answer while /chat/execute-stream writes it.
  // When no stream starts, /chat/execute answers in one piece.
  const sendMessageStreaming = async (
    message: string,
    modelOverride?: string,
    domainFilter?: DomainFilterValue | null,
    verbosity?: 'concise' | 'detailed' | null,
    // To ask about these sources only, whatever is ticked
    sourceIds?: string[]
  ) => {
    const answer = bubble('ai', '')
    const turnHandle = startTurn({ question: bubble('human', message), answer, step: 'connecting' })
    const { update, signal } = turnHandle
    // Declared outside the try so the error path can keep what already streamed.
    let sessionId: string | null = null
    let accumulated = ''
    let started = false
    let complete = false
    try {
      const session = await openSession(message, turnHandle)
      sessionId = session.sessionId

      // Strip out empty fields so backend treats unset = no filter
      const hasSystem = !!domainFilter?.system
      const hasSpecialties = Array.isArray(domainFilter?.specialties) && (domainFilter?.specialties?.length ?? 0) > 0
      const normalizedDomainFilter: DomainFilterValue | undefined =
        hasSystem || hasSpecialties
          ? {
              ...(hasSystem ? { system: domainFilter!.system } : {}),
              ...(hasSpecialties ? { specialties: domainFilter!.specialties } : {})
            }
          : undefined
      const request: SendNotebookChatMessageRequest = {
        session_id: sessionId,
        message,
        ...(sourceIds ? { source_ids: sourceIds } : { excluded_source_ids: excludedSourceIds }),
        model_override: modelOverride ?? session.model,
        domain_filter: normalizedDomainFilter,
        verbosity: verbosity ?? undefined,
      }

      try {
        const apiUrl = await getApiUrl()
        const token = useAuthStore.getState().token
        const resp = await fetch(`${apiUrl}/api/chat/execute-stream`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
          },
          body: JSON.stringify(request),
          signal,
        })
        if (!resp.ok || !resp.body) {
          throw new Error(`HTTP ${resp.status}`)
        }
        started = true
        const reader = resp.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''
        let failure = 'stream error'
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
              // Live agent pipeline step → drive the flow indicator.
              update({ step: data.step as StreamingStep })
            } else if (eventName === 'token' && typeof data.text === 'string') {
              accumulated += data.text
              update({ step: 'writing', answer: { ...answer, content: accumulated } })
            } else if (eventName === 'done') {
              complete = true
              update({ answer: { ...answer, content: accumulated, reasoning_path: data.reasoning_path }, ended: true })
            } else if (eventName === 'error') {
              // Backend emits {"message": ...}; older paths use {"detail": ...}.
              // Read on: at the end of the stream the server has saved the text.
              failure = String(data.message || data.detail || failure)
            }
          }
        }
        if (!complete) throw new Error(failure)
      } catch (err: unknown) {
        // After `done` only the follow-up questions are missing.
        if (!complete) {
          if (signal.aborted || started) throw err
          // The stream never started (network error, non-2xx): the backend has not
          // run the agent, so the non-streaming path is a first attempt, not a re-run.
          console.warn('streaming did not start, falling back to non-streaming:', err)
          const response = await chatApi.sendMessage(request)
          update({ answer: response?.messages?.at(-1), ended: true })
        }
      }
      update({ step: 'finalizing' })
      // Final reconciliation — refetch real session to pick up server-side
      // message_ids, citations, follow_ups, etc.
      await reloadSession(sessionId)
      update({ running: false })
    } catch (err: unknown) {
      if (signal.aborted) {
        // User cancelled. Keep any partial assistant content already streamed
        // (gives them what was produced so far); drop empty placeholder.
        update({
          answer: accumulated ? { ...answer, content: accumulated, reasoning_path: 'interrupted' } : undefined,
          ended: true,
          running: false,
        })
        toast.info(t('chat.generationStopped'))
        // The server saves that text as well, a moment after the connection ended.
        if (sessionId) {
          const queryKey = QUERY_KEYS.notebookChatSession(sessionId)
          queryClient.invalidateQueries({ queryKey, refetchType: 'none' })
          // Without disturbing the next question, which may be loading the list just then.
          setTimeout(() => queryClient.invalidateQueries({ queryKey }, { cancelRefetch: false }), 1000)
        }
        return
      }
      // The agent may have run for minutes. Re-running it silently doubled the
      // wait and could persist the turn twice — show the failure, keep the
      // partial answer, and let the user Retry.
      console.warn('no complete answer:', err)
      const error = getApiErrorMessage(err, (key) => t(key), 'apiErrors.failedToSendMessage')
      update({ answer: { ...answer, content: accumulated, error, question: message, source_ids: sourceIds }, ended: true })
      toast.error(started ? t('chat.answerFailed') : error)
      if (sessionId) await reloadSession(sessionId)
      update({ running: false })
    }
  }

  // Regenerate a specific assistant message
  const regenerateMessage = async (
    assistantMessageId: string,
    domainFilter?: DomainFilterValue | null,
    verbosity?: 'concise' | 'detailed' | null
  ) => {
    if (!currentSessionId) return
    const hasSystem = !!domainFilter?.system
    const hasSpecialties = Array.isArray(domainFilter?.specialties) && (domainFilter?.specialties?.length ?? 0) > 0
    const normalizedDomainFilter: DomainFilterValue | undefined =
      hasSystem || hasSpecialties
        ? {
            ...(hasSystem ? { system: domainFilter!.system } : {}),
            ...(hasSpecialties ? { specialties: domainFilter!.specialties } : {})
          }
        : undefined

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
        session_id: currentSessionId,
        assistant_message_id: assistantMessageId,
        excluded_source_ids: excludedSourceIds,
        domain_filter: normalizedDomainFilter,
        verbosity: verbosity ?? undefined,
        model_override: currentSession?.model_override ?? undefined
      })
      update({ answer: response?.messages?.at(-1), ended: true })
    } catch (err: unknown) {
      console.error('Error regenerating message:', err)
      toast.error(getApiErrorMessage(err, (key) => t(key), 'apiErrors.failedToSendMessage'))
      // The old answer is still there.
      update({ replaces: undefined })
    }
    await reloadSession(currentSessionId)
    update({ running: false })
  }

  // Switch session
  const switchSession = useCallback((sessionId: string) => {
    setCurrentSessionId(sessionId)
  }, [])

  // Cancel in-flight streaming. Triggers AbortError in fetch → the turn keeps
  // any partial assistant content already received.
  const cancelStreaming = () => turn?.controller.abort()

  // Create session
  const createSession = useCallback((title?: string) => {
    return createSessionMutation.mutate({
      notebook_id: notebookId,
      title
    })
  }, [createSessionMutation, notebookId])

  // Update session
  const updateSession = useCallback((sessionId: string, data: UpdateNotebookChatSessionRequest) => {
    return updateSessionMutation.mutate({
      sessionId,
      data
    })
  }, [updateSessionMutation])

  // Delete session
  const deleteSession = useCallback((sessionId: string) => {
    return deleteSessionMutation.mutate(sessionId)
  }, [deleteSessionMutation])

  // Set model override - handles both existing sessions and pending state
  const setModelOverride = useCallback((model: string | null) => {
    if (currentSessionId) {
      // Session exists - update it directly
      updateSessionMutation.mutate({
        sessionId: currentSessionId,
        data: { model_override: model }
      })
    } else {
      // No session yet - store as pending
      setPendingModelOverride(model)
    }
  }, [currentSessionId, updateSessionMutation])

  return {
    // State
    sessions,
    currentSession: currentSession || sessions.find(s => s.id === currentSessionId),
    currentSessionId,
    messages,
    isSending,
    streamingStep: isSending ? turn.step : 'idle',
    loadingSessions,
    pendingModelOverride,

    // Actions
    createSession,
    updateSession,
    deleteSession,
    switchSession,
    sendMessageStreaming,
    sendImageMessage,
    regenerateMessage,
    cancelStreaming,
    setModelOverride,
    refetchSessions
  }
}
