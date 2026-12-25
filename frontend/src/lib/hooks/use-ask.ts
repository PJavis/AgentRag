'use client'

import { useCallback, useRef, useState } from 'react'
import { toast } from 'sonner'
import { useTranslation } from '@/lib/hooks/use-translation'
import { getApiErrorMessage } from '@/lib/utils/error-handler'
import { searchApi } from '@/lib/api/search'
import type { Citation } from '@/lib/types/api'
import type { AskStreamEvent } from '@/lib/types/search'

interface AskState {
  isStreaming: boolean
  question: string // that `answer` belongs to
  answer: string
  citations: Citation[]
}

const EMPTY: AskState = { isStreaming: false, question: '', answer: '', citations: [] }

export function useAsk() {
  const { t } = useTranslation()
  const [state, setState] = useState<AskState>(EMPTY)
  const abortRef = useRef<AbortController | null>(null)

  const sendAsk = useCallback(async (question: string) => {
    if (!question.trim()) {
      toast.error(t('apiErrors.pleaseEnterQuestion'))
      return
    }
    // One answer at a time: a new question ends the one before.
    abortRef.current?.abort()
    const { signal } = (abortRef.current = new AbortController())
    setState({ ...EMPTY, question, isStreaming: true })

    try {
      const reader = (await searchApi.askKnowledgeBase({ question }, signal)).getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      while (true) {
        const { done, value } = await reader.read()
        if (signal.aborted) return
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() ?? '' // the last line is not complete yet
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const event: AskStreamEvent = JSON.parse(line.slice(6))
          if (event.type === 'answer') {
            setState((prev) => ({ ...prev, answer: prev.answer + (event.content ?? '') }))
          } else if (event.type === 'final_answer') {
            setState((prev) => ({ ...prev, answer: event.content || prev.answer, citations: event.citations ?? [] }))
          } else if (event.type === 'error') {
            throw new Error(event.message)
          }
        }
      }
    } catch (error) {
      if (signal.aborted) return
      console.error('Ask error:', error)
      toast.error(t('apiErrors.askFailed'), {
        description: getApiErrorMessage(error, (key) => t(key)),
      })
    }
    setState((prev) => ({ ...prev, isStreaming: false }))
  }, [t])

  return { ...state, sendAsk }
}
