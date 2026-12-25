'use client'

import { useEffect, useMemo, useState } from 'react'
import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { QUERY_KEYS } from '@/lib/api/query-client'
import { useTranslation } from '@/lib/hooks/use-translation'
import { useChatTurnsStore, type LocalTurn, type StreamingStep } from '@/lib/stores/chat-turns-store'
import type { BaseChatSession, ChatMessage } from '@/lib/types/api'
import { messagesOnScreen } from '@/lib/utils/chat-turn'
import { getApiErrorMessage } from '@/lib/utils/error-handler'

type SessionChanges = { title?: string; model_override?: string | null }

/** The conversations about one notebook or one document, on the server. The latest comes first. */
interface ConversationsApi<Session> {
  list: () => Promise<Session[]>
  get: (sessionId: string) => Promise<Session & { messages: ChatMessage[] }>
  create: (data: { title?: string; model_override?: string }) => Promise<Session>
  update: (sessionId: string, changes: SessionChanges) => Promise<Session>
  remove: (sessionId: string) => Promise<void>
}

interface TurnHandle {
  /** Does nothing any more once another turn has taken its place. */
  update: (changes: Partial<LocalTurn>) => void
  signal: AbortSignal
}

/** How the answer of a request gets on screen. */
interface AnswerWriter {
  /** Stop ends the request. */
  signal: AbortSignal
  /** The server is at work. */
  step: (step: StreamingStep) => void
  /** More of the text. */
  add: (text: string) => void
  /** The server has all of the answer. Only the follow-up questions may be missing. */
  complete: (answer?: Partial<ChatMessage>) => void
}

const NO_MESSAGES: ChatMessage[] = []

export const bubble = (type: 'human' | 'ai', content: string): ChatMessage => ({
  id: `temp-${type}-${Date.now()}`, type, content, timestamp: new Date().toISOString(),
})

/**
 * What the chat of a notebook and the chat about a document have in common: the
 * conversations, the open one, and the question that is being answered.
 */
export function useConversations<Session extends BaseChatSession>(
  kind: 'notebook' | 'source',
  id: string,
  api: ConversationsApi<Session>
) {
  const { t } = useTranslation()
  const queryClient = useQueryClient()
  const scope = `${kind}:${id}`
  const [currentSessionId, setCurrentSessionId] = useState<string | null>(null)
  // The model that was picked before there is a conversation to keep it
  const [pendingModel, setPendingModel] = useState<string | null>(null)
  // Each conversation has its own: an answer that is written in one does not hold
  // up another. With findLast a question that did not know its conversation yet
  // comes before what was already running there.
  const isHere = (turn: LocalTurn) => turn.scope === scope && turn.sessionId === currentSessionId
  const turn = useChatTurnsStore(state => state.turns.findLast(isHere))

  const listQuery = { queryKey: QUERY_KEYS.chatSessions(scope), queryFn: api.list }
  const { data: sessions = [], isLoading: loadingSessions } = useQuery({ ...listQuery, enabled: !!id })

  const sessionQuery = (sessionId: string) => ({
    queryKey: QUERY_KEYS.chatSession(scope, sessionId),
    queryFn: () => api.get(sessionId),
  })
  const { data: loadedSession, isPlaceholderData } = useQuery({
    ...sessionQuery(currentSessionId!),
    enabled: !!id && !!currentSessionId,
    // The open conversation stays on screen until the next one is loaded.
    placeholderData: keepPreviousData,
  })
  const serverMessages = (currentSessionId && loadedSession?.messages) || NO_MESSAGES

  // Worked out from what the server has, never copied from it: a copy went back
  // to an older state whenever a request had ended.
  const messages = useMemo(
    () => messagesOnScreen(serverMessages, isPlaceholderData ? undefined : turn),
    [serverMessages, isPlaceholderData, turn]
  )
  const isSending = !!turn?.running
  const currentSession: BaseChatSession | undefined =
    (isPlaceholderData ? undefined : loadedSession) ?? sessions.find(s => s.id === currentSessionId)

  useEffect(() => {
    if (sessions.length > 0 && !currentSessionId) setCurrentSessionId(sessions[0].id)
  }, [sessions, currentSessionId])

  const reloadList = () => queryClient.invalidateQueries({ queryKey: listQuery.queryKey })
  const reloadSession = (sessionId: string) =>
    queryClient.invalidateQueries({ queryKey: sessionQuery(sessionId).queryKey })

  const createSession = async (title?: string) => {
    const session = await api.create({ title, model_override: pendingModel ?? undefined })
    setPendingModel(null)
    reloadList()
    return session
  }

  const sayWhy = (fallbackKey: string) => (error: unknown) => {
    toast.error(getApiErrorMessage(error, (key) => t(key), fallbackKey))
  }
  const createMutation = useMutation({
    mutationFn: createSession,
    onSuccess: (session) => {
      setCurrentSessionId(session.id)
      toast.success(t('chat.sessionCreated'))
    },
    onError: sayWhy('apiErrors.failedToCreateSession'),
  })
  const updateMutation = useMutation({
    mutationFn: ({ sessionId, changes }: { sessionId: string; changes: SessionChanges }) =>
      api.update(sessionId, changes),
    onSuccess: (_, { sessionId }) => {
      reloadList()
      reloadSession(sessionId)
      toast.success(t('chat.sessionUpdated'))
    },
    onError: sayWhy('apiErrors.failedToUpdateSession'),
  })
  const deleteMutation = useMutation({
    mutationFn: api.remove,
    onSuccess: (_, deletedId) => {
      // An answer that is still being written could not be saved any more.
      useChatTurnsStore.getState().turns
        .filter(t => t.scope === scope && t.sessionId === deletedId)
        .forEach(t => t.controller.abort())
      // Out of the list at once: the latest one of it is opened next.
      queryClient.setQueryData<Session[]>(listQuery.queryKey, list => list?.filter(s => s.id !== deletedId))
      reloadList()
      if (currentSessionId === deletedId) setCurrentSessionId(null)
      toast.success(t('chat.sessionDeleted'))
    },
    onError: sayWhy('apiErrors.failedToDeleteSession'),
  })

  // Puts a turn on screen. One at a time in a conversation.
  const startTurn = (bubbles: Partial<LocalTurn>): TurnHandle => {
    if (isSending) turn?.controller.abort()
    const controller = new AbortController()
    const started: LocalTurn = {
      scope,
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

  // The conversation a turn belongs to, opened if there is none yet.
  const openSession = async (question: string, { update, signal }: TurnHandle) => {
    // What is loaded already, else one request. Stop ends the waiting for it.
    const load = <T,>(query: { queryKey: readonly unknown[]; queryFn: () => Promise<T> }) => Promise.race([
      queryClient.fetchQuery({ ...query, staleTime: Infinity, retry: false })
        .catch(() => queryClient.getQueryData<T>(query.queryKey)),
      new Promise<never>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason))),
    ])
    let sessionId = currentSessionId
    if (!sessionId) {
      // The list may still be on its way. Without it, a quick question would open
      // a conversation of its own next to the one it belongs to.
      sessionId = (await load(listQuery))?.[0]?.id ?? null
    }
    if (!sessionId) {
      const session = await createSession(question.length > 30 ? `${question.substring(0, 30)}...` : question)
      sessionId = session.id
      queryClient.setQueryData(sessionQuery(sessionId).queryKey, { ...session, messages: [] })
    }
    setCurrentSessionId(sessionId)
    update({ sessionId })

    // Loaded already, unless this is quick or the server got more than we know:
    // the text of a stopped answer, a question whose request broke.
    const session = await load(sessionQuery(sessionId))
    update({ known: new Set(session?.messages.map(m => m.id)) })
    return { id: sessionId, model: session?.model_override ?? undefined }
  }

  // Asks a question. `request` sends it and writes down the answer as it comes in.
  const ask = async (
    question: string,
    request: (session: { id: string; model?: string }, answer: AnswerWriter) => Promise<void>,
    // The sources that the question names, for Retry
    sourceIds?: string[]
  ) => {
    let answer = bubble('ai', '')
    const handle = startTurn({ question: bubble('human', question), answer, step: 'connecting' })
    const { update, signal } = handle
    let sessionId: string | null = null
    let started = false
    let complete = false
    try {
      const session = await openSession(question, handle)
      sessionId = session.id
      await request(session, {
        signal,
        step: step => {
          started = true
          update({ step })
        },
        add: text => {
          started = true
          answer = { ...answer, content: answer.content + text }
          update({ answer, step: 'writing' })
        },
        complete: fields => {
          complete = true
          answer = { ...answer, ...fields }
          update({ answer, step: 'finalizing', ended: true })
        },
      })
      if (!complete) throw new Error() // it just ended, without a reason
    } catch (err: unknown) {
      if (complete) {
        console.warn('no follow-up questions:', err)
      } else if (signal.aborted) {
        // Stop: what there is of the answer stays on screen.
        update({
          answer: answer.content ? { ...answer, reasoning_path: 'interrupted' } : undefined,
          ended: true,
          running: false,
        })
        toast.info(t('chat.generationStopped'))
        // The server saves that text as well, a moment after the connection ended.
        if (sessionId) {
          const { queryKey } = sessionQuery(sessionId)
          queryClient.invalidateQueries({ queryKey, refetchType: 'none' })
          // Without disturbing the next question, which may be loading the list just then.
          setTimeout(() => queryClient.invalidateQueries({ queryKey }, { cancelRefetch: false }), 1000)
        }
        return
      } else {
        // The server may have worked on it for minutes. Asking again without a word
        // doubled the wait: show the failure under what there is, with Retry.
        console.warn('no complete answer:', err)
        const error = getApiErrorMessage(err, (key) => t(key), started ? 'apiErrors.genericError' : 'apiErrors.failedToSendMessage')
        update({ answer: { ...answer, error, question, source_ids: sourceIds }, ended: true, running: false })
        toast.error(started ? t('chat.answerFailed') : error)
      }
    }
    // What only the server has: the ids, the sources, the follow-up questions.
    if (sessionId) await reloadSession(sessionId)
    update({ running: false })
  }

  return {
    chat: {
      sessions,
      loadingSessions,
      currentSessionId,
      modelOverride: currentSession?.model_override ?? pendingModel ?? undefined,
      messages,
      // Known to be, not just not loaded yet
      isEmpty: messages.length === 0 && !loadingSessions && (sessions.length === 0 || (!!loadedSession && !isPlaceholderData)),
      isSending,
      streamingStep: turn?.running ? turn.step : 'idle' as StreamingStep,
      createSession: (title?: string) => createMutation.mutate(title),
      switchSession: (sessionId: string) => setCurrentSessionId(sessionId),
      updateSession: (sessionId: string, changes: SessionChanges) => updateMutation.mutate({ sessionId, changes }),
      deleteSession: (sessionId: string) => deleteMutation.mutate(sessionId),
      setModelOverride: (model: string | null) => {
        if (!currentSessionId) setPendingModel(model)
        else updateMutation.mutate({ sessionId: currentSessionId, changes: { model_override: model } })
      },
      cancelStreaming: () => turn?.controller.abort(),
    },
    ask,
    startTurn,
    openSession,
    reloadSession,
    serverMessages,
  }
}
