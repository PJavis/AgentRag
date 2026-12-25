'use client'

import { useState, useEffect } from 'react'
import { useParams } from 'next/navigation'
import { AppShell } from '@/components/layout/AppShell'
import { NotebookHeader } from '../components/NotebookHeader'
import { SourcesColumn } from '../components/SourcesColumn'
import { NotesColumn } from '../components/NotesColumn'
import { ChatColumn } from '../components/ChatColumn'
import { useNotebook } from '@/lib/hooks/use-notebooks'
import { useNotebookSources } from '@/lib/hooks/use-sources'
import { useNotes } from '@/lib/hooks/use-notes'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { useNotebookColumnsStore } from '@/lib/stores/notebook-columns-store'
import { useTranslation } from '@/lib/hooks/use-translation'
import { cn } from '@/lib/utils'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { FileText, StickyNote, MessageSquare } from 'lucide-react'

export type ContextMode = 'off' | 'full'

export default function NotebookPage() {
  const { t } = useTranslation()
  const params = useParams()

  // Ensure the notebook ID is properly decoded from URL
  const notebookId = params?.id ? decodeURIComponent(params.id as string) : ''

  const { data: notebook, isLoading: notebookLoading } = useNotebook(notebookId)
  const {
    sources,
    isLoading: sourcesLoading,
    refetch: refetchSources,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  } = useNotebookSources(notebookId)
  const { data: notes, isLoading: notesLoading } = useNotes(notebookId)

  // Get collapse states for dynamic layout
  const { sourcesCollapsed, notesCollapsed } = useNotebookColumnsStore()

  // Mobile tab state (Sources, Notes, or Chat)
  const [mobileActiveTab, setMobileActiveTab] = useState<'sources' | 'notes' | 'chat'>('chat')

  // Context selection state
  const [contextSelections, setContextSelections] = useState<Record<string, ContextMode>>({})

  // Cross-column quick-action: SourcesColumn → ChatColumn message dispatch.
  // The chat takes one after the other, when no answer is running.
  const [quickSummaries, setQuickSummaries] = useState<{ sourceId: string; text: string }[]>([])
  const handleQuickSummary = (sourceId: string, sourceTitle: string) => {
    // Switch to chat tab on mobile so the user sees the answer appear.
    setMobileActiveTab('chat')
    const text = t('chat.summaryRequest').replace('{title}', () => sourceTitle) // it may hold a "$&"
    setQuickSummaries(prev => prev.some(s => s.sourceId === sourceId) ? prev : [...prev, { sourceId, text }])
  }

  // Initialize and update selections when sources load or change
  useEffect(() => {
    if (sources && sources.length > 0) {
      setContextSelections(prev => {
        const next = { ...prev }
        sources.forEach(source => {
          next[source.id] ??= 'full'
        })
        return next
      })
    }
  }, [sources])

  if (notebookLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <LoadingSpinner size="lg" />
      </div>
    )
  }

  if (!notebook) {
    return (
      <AppShell>
        <div className="p-6">
          <h1 className="text-2xl font-bold mb-4">{t('notebooks.notFound')}</h1>
          <p className="text-muted-foreground">{t('notebooks.notFoundDesc')}</p>
        </div>
      </AppShell>
    )
  }

  // A narrow window shows one column at a time. The other two are hidden, not
  // taken away: a running answer and typed text live in them.
  const columnClass = (tab: typeof mobileActiveTab, wide: string) => cn(
    'transition-all duration-150 flex-1 min-w-0',
    mobileActiveTab !== tab && 'hidden lg:block',
    wide
  )

  return (
    <AppShell>
      <div className="flex flex-col flex-1 min-h-0">
        <div className="flex-shrink-0 p-6 pb-0">
          <NotebookHeader notebook={notebook} />
        </div>

        <div className="flex-1 p-6 pt-6 overflow-x-auto flex flex-col">
          <div className="mb-4 lg:hidden">
            <Tabs value={mobileActiveTab} onValueChange={(value) => setMobileActiveTab(value as 'sources' | 'notes' | 'chat')}>
              <TabsList className="grid w-full grid-cols-3">
                <TabsTrigger value="sources" className="gap-2">
                  <FileText className="h-4 w-4" />
                  {t('navigation.sources')}
                </TabsTrigger>
                <TabsTrigger value="notes" className="gap-2">
                  <StickyNote className="h-4 w-4" />
                  {t('common.notes')}
                </TabsTrigger>
                <TabsTrigger value="chat" className="gap-2">
                  <MessageSquare className="h-4 w-4" />
                  {t('common.chat')}
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>
          <div className="flex flex-row flex-1 min-h-0 gap-6 overflow-hidden lg:overflow-visible transition-all duration-150">
            <div className={columnClass('sources', sourcesCollapsed ? 'lg:flex-none lg:w-12' : 'lg:flex-none lg:basis-1/3')}>
              <SourcesColumn
                sources={sources}
                isLoading={sourcesLoading}
                notebookId={notebookId}
                notebookName={notebook.name}
                onRefresh={refetchSources}
                contextSelections={contextSelections}
                onContextModeChange={(sourceId, mode) => setContextSelections(prev => ({ ...prev, [sourceId]: mode }))}
                onQuickSummary={handleQuickSummary}
                hasNextPage={hasNextPage}
                isFetchingNextPage={isFetchingNextPage}
                fetchNextPage={fetchNextPage}
              />
            </div>
            <div className={columnClass('notes', notesCollapsed ? 'lg:flex-none lg:w-12' : 'lg:flex-none lg:basis-1/3')}>
              <NotesColumn
                notes={notes}
                isLoading={notesLoading}
                notebookId={notebookId}
              />
            </div>
            {/* Always expanded, takes the remaining space */}
            <div className={columnClass('chat', 'lg:pr-6 lg:-mr-6')}>
              <ChatColumn
                notebookId={notebookId}
                contextSelections={contextSelections}
                sources={sources}
                sourcesLoading={sourcesLoading}
                nextSummary={quickSummaries[0]}
                onSummarySent={() => setQuickSummaries(prev => prev.slice(1))}
              />
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  )
}
