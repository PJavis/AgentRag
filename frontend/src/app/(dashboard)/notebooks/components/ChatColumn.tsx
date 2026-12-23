'use client'

import { useEffect } from 'react'
import { useNotebookChat } from '@/lib/hooks/useNotebookChat'
import { useChatStarters } from '@/lib/hooks/useChatStarters'
import { ChatPanel } from '@/components/source/ChatPanel'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Card, CardContent } from '@/components/ui/card'
import { AlertCircle } from 'lucide-react'
import type { ContextMode } from '../[id]/page'
import { useTranslation } from '@/lib/hooks/use-translation'
import { SourceListResponse } from '@/lib/types/api'

interface ChatColumnProps {
  notebookId: string
  contextSelections: Record<string, ContextMode>
  sources: SourceListResponse[]
  sourcesLoading: boolean
  pendingMessage?: { text: string; id: number } | null
  onPendingHandled?: () => void
}

export function ChatColumn({ notebookId, contextSelections, sources, sourcesLoading, pendingMessage, onPendingHandled }: ChatColumnProps) {
  const { t } = useTranslation()

  // Initialize notebook chat hook
  const chat = useNotebookChat({
    notebookId,
    sources,
    contextSelections
  })

  const starters = useChatStarters({
    kind: 'notebook',
    id: notebookId,
    enabled: chat.messages.length === 0,
  })

  // Watch parent-supplied pending message (e.g. "Tóm tắt nhanh" click in
  // SourcesColumn) and dispatch it through the chat hook. The `id` field is a
  // monotonic counter so React triggers the effect even when the same source
  // is summarized twice in a row.
  useEffect(() => {
    if (!pendingMessage?.text) return
    chat.sendMessageStreaming(pendingMessage.text)
    onPendingHandled?.()
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingMessage?.id])

  if (sourcesLoading) {
    return (
      <Card className="h-full flex flex-col">
        <CardContent className="flex-1 flex items-center justify-center">
          <LoadingSpinner size="lg" />
        </CardContent>
      </Card>
    )
  }

  // Show error state if data fetch failed (unlikely but good to handle)
  if (!sources) {
    return (
      <Card className="h-full flex flex-col">
        <CardContent className="flex-1 flex items-center justify-center">
          <div className="text-center text-muted-foreground">
            <AlertCircle className="h-12 w-12 mx-auto mb-4 opacity-50" />
            <p className="text-sm">{t('chat.unableToLoadChat')}</p>
            <p className="text-xs mt-2">{t('common.refreshPage') || 'Please try refreshing the page'}</p>
          </div>
        </CardContent>
      </Card>
    )
  }

  return (
    <ChatPanel
      title={t('chat.chatWithNotebook')}
      contextType="notebook"
      messages={chat.messages}
      isStreaming={chat.isSending}
      streamingStep={chat.streamingStep}
      onCancelStreaming={chat.cancelStreaming}
      onSendMessage={(message, modelOverride, domainFilter, verbosity) => chat.sendMessageStreaming(message, modelOverride, domainFilter, verbosity)}
      onRegenerateMessage={(messageId, domainFilter, verbosity) => chat.regenerateMessage(messageId, domainFilter, verbosity)}
      onSendImageMessage={(message, file) => chat.sendImageMessage(message, file)}
      modelOverride={chat.currentSession?.model_override ?? chat.pendingModelOverride ?? undefined}
      onModelChange={(model) => chat.setModelOverride(model ?? null)}
      sessions={chat.sessions}
      currentSessionId={chat.currentSessionId}
      onCreateSession={(title) => chat.createSession(title)}
      onSelectSession={chat.switchSession}
      onUpdateSession={(sessionId, title) => chat.updateSession(sessionId, { title })}
      onDeleteSession={chat.deleteSession}
      loadingSessions={chat.loadingSessions}
      searchScope={{ leftOut: sources.filter(s => contextSelections[s.id] === 'off').length, loaded: sources.length }}
      notebookId={notebookId}
      dynamicStarters={starters.starters}
      startersLoading={starters.isLoading}
    />
  )
}
