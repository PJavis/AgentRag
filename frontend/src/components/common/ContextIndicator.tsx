'use client'

import { FileText } from 'lucide-react'
import { useTranslation } from '@/lib/hooks/use-translation'

interface ContextIndicatorProps {
  /** Sources the reader un-ticked, out of those loaded so far. */
  leftOut: number
  loaded: number
}

/** Says which documents a question searches. */
export function ContextIndicator({ leftOut, loaded }: ContextIndicatorProps) {
  const { t } = useTranslation()
  // With nothing ticked the server searches everything, too.
  const someLeftOut = leftOut > 0 && leftOut < loaded
  return (
    <div className="flex items-center gap-1.5 border-t bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
      <FileText className="h-3 w-3 shrink-0" />
      <span>{someLeftOut ? t('chat.searchesWithout').replace('{count}', String(leftOut)) : t('chat.searchesAll')}</span>
    </div>
  )
}
