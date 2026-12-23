'use client'

import { CheckCircle } from 'lucide-react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { AnswerMarkdown, useReferenceClicks } from '@/components/source/AnswerMarkdown'
import { useTranslation } from '@/lib/hooks/use-translation'
import type { Citation } from '@/lib/types/api'

interface StreamingResponseProps {
  isStreaming: boolean
  answer: string
  citations: Citation[]
}

export function StreamingResponse({ isStreaming, answer, citations }: StreamingResponseProps) {
  const { handleReferenceClick, handleCitationClick } = useReferenceClicks()
  const { t } = useTranslation()

  if (!answer && !isStreaming) return null

  return (
    <div
      className="space-y-4 mt-6 max-h-[60vh] overflow-y-auto pr-2"
      role="region"
      aria-label={t('common.accessibility.askResponse')}
      aria-live="polite"
      aria-busy={isStreaming}
    >
      {answer ? (
        <Card className="border-primary">
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2">
              {isStreaming ? <LoadingSpinner size="sm" /> : <CheckCircle className="h-4 w-4 text-primary" />}
              {t('common.finalAnswer')}
            </CardTitle>
          </CardHeader>
          <CardContent>
            <AnswerMarkdown
              content={answer}
              citations={citations}
              onReferenceClick={handleReferenceClick}
              onCitationClick={handleCitationClick}
            />
          </CardContent>
        </Card>
      ) : (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <LoadingSpinner size="sm" />
          <span>{t('searchPage.processingQuestion')}</span>
        </div>
      )}
    </div>
  )
}
