'use client'

import { useState, useEffect, useCallback, useRef, useMemo } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useRouter } from 'next/navigation'
import { QUERY_KEYS } from '@/lib/api/query-client'
import { sourcesApi } from '@/lib/api/sources'
import { SourceListResponse } from '@/lib/types/api'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { EmptyState } from '@/components/common/EmptyState'
import { AppShell } from '@/components/layout/AppShell'
import { ConfirmDialog } from '@/components/common/ConfirmDialog'
import { FileText, Link as LinkIcon, Upload, AlignLeft, Trash2, ArrowUpDown, Search, X } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { useAllSources } from '@/lib/hooks/use-sources'
import { useTranslation } from '@/lib/hooks/use-translation'
import { getDateLocale } from '@/lib/utils/date-locale'
import { cn } from '@/lib/utils'
import { toast } from 'sonner'
import { getApiErrorMessage } from '@/lib/utils/error-handler'

export default function SourcesPage() {
  const { t, language } = useTranslation()
  const queryClient = useQueryClient()
  const [selectedIndex, setSelectedIndex] = useState(0)
  const [sortBy, setSortBy] = useState<'created' | 'updated'>('updated')
  const [sortOrder, setSortOrder] = useState<'asc' | 'desc'>('desc')
  const {
    sources, isLoading, error, hasNextPage, isFetching, isFetchingNextPage, fetchNextPage, refetch,
  } = useAllSources(sortBy, sortOrder)
  const [deleteDialog, setDeleteDialog] = useState<{ open: boolean; source: SourceListResponse | null }>({
    open: false,
    source: null
  })
  const [search, setSearch] = useState('')
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [bulkDeleteOpen, setBulkDeleteOpen] = useState(false)
  const [bulkDeleting, setBulkDeleting] = useState(false)
  const router = useRouter()
  const tableRef = useRef<HTMLTableElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const scrollContainerRef = useRef<HTMLDivElement>(null)

  // Client-side filter over loaded sources. Search filters by title + URL.
  const visible = useMemo(() => {
    // File names from a Mac have their accents as letters of their own.
    const plain = (text?: string | null) => (text || '').normalize('NFC').toLowerCase()
    const q = plain(search.trim())
    if (!q) return sources
    return sources.filter(s => plain(s.title).includes(q) || plain(s.asset?.url).includes(q))
  }, [sources, search])

  const allVisibleSelected = visible.length > 0 && visible.every(s => selectedIds.has(s.id))
  const someVisibleSelected = visible.some(s => selectedIds.has(s.id))

  const toggleSelectAll = useCallback(() => {
    setSelectedIds(prev => {
      const next = new Set(prev)
      if (visible.every(s => next.has(s.id))) {
        visible.forEach(s => next.delete(s.id))
      } else {
        visible.forEach(s => next.add(s.id))
      }
      return next
    })
  }, [visible])

  const toggleSelectOne = useCallback((id: string) => {
    setSelectedIds(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }, [])

  // The next page: near the end of the list, and while somebody searches,
  // because the box searches the rows that are here.
  const loadMore = () => {
    const list = scrollContainerRef.current
    const nearEnd = list && list.scrollHeight - list.scrollTop - list.clientHeight < 200
    if ((nearEnd || search.trim()) && hasNextPage && !isFetchingNextPage && !error) fetchNextPage()
  }
  useEffect(loadMore)

  // After an error, once more what is here; the next page follows by itself.
  const tryAgain = () => refetch({ cancelRefetch: false })
  const changeSearch = (text: string) => {
    setSearch(text)
    if (error) tryAgain()
  }

  useEffect(() => {
    // Not while somebody types: rows arrive then, too.
    if (sources.length > 0 && document.activeElement === document.body) {
      tableRef.current?.focus()
    }
  }, [sources])

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Buttons, dialogs and the command palette have keys of their own.
      const inSearch = e.target === searchRef.current
      const onList = e.target === tableRef.current || e.target === document.body
      if (visible.length === 0 || !(inSearch || onList)) return

      switch (e.key) {
        case 'ArrowDown':
          e.preventDefault()
          setSelectedIndex((prev) => {
            const newIndex = Math.min(prev + 1, visible.length - 1)
            // Scroll to keep selected row visible
            setTimeout(() => scrollToSelectedRow(newIndex), 0)
            return newIndex
          })
          break
        case 'ArrowUp':
          e.preventDefault()
          setSelectedIndex((prev) => {
            const newIndex = Math.max(prev - 1, 0)
            // Scroll to keep selected row visible
            setTimeout(() => scrollToSelectedRow(newIndex), 0)
            return newIndex
          })
          break
        case 'Enter':
          e.preventDefault()
          if (visible[selectedIndex]) {
            router.push(`/sources/${visible[selectedIndex].id}`)
          }
          break
        case 'Home':
          if (inSearch) break
          e.preventDefault()
          setSelectedIndex(0)
          setTimeout(() => scrollToSelectedRow(0), 0)
          break
        case 'End':
          if (inSearch) break
          e.preventDefault()
          const lastIndex = visible.length - 1
          setSelectedIndex(lastIndex)
          setTimeout(() => scrollToSelectedRow(lastIndex), 0)
          break
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [visible, selectedIndex, router])

  const scrollToSelectedRow = (index: number) => {
    const scrollContainer = scrollContainerRef.current
    if (!scrollContainer) return

    // Find the selected row element
    const rows = scrollContainer.querySelectorAll('tbody tr')
    const selectedRow = rows[index] as HTMLElement
    if (!selectedRow) return

    const containerRect = scrollContainer.getBoundingClientRect()
    const rowRect = selectedRow.getBoundingClientRect()

    // Check if row is above visible area
    if (rowRect.top < containerRect.top) {
      selectedRow.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
    // Check if row is below visible area
    else if (rowRect.bottom > containerRect.bottom) {
      selectedRow.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }

  const toggleSort = (field: 'created' | 'updated') => {
    if (sortBy === field) {
      // Toggle order if clicking the same field
      setSortOrder(prev => prev === 'asc' ? 'desc' : 'asc')
    } else {
      // Switch to new field with default desc order
      setSortBy(field)
      setSortOrder('desc')
    }
  }

  const getSourceIcon = (source: SourceListResponse) => {
    if (source.asset?.url) return <LinkIcon className="h-4 w-4" />
    if (source.asset?.file_path) return <Upload className="h-4 w-4" />
    return <AlignLeft className="h-4 w-4" />
  }

  const getSourceType = (source: SourceListResponse) => {
    if (source.asset?.url) return t('sources.type.link')
    if (source.asset?.file_path) return t('sources.type.file')
    return t('sources.type.text')
  }

  const handleRowClick = useCallback((index: number, sourceId: string) => {
    setSelectedIndex(index)
    router.push(`/sources/${sourceId}`)
  }, [router])

  const handleDeleteClick = useCallback((e: React.MouseEvent, source: SourceListResponse) => {
    e.stopPropagation() // Prevent row click
    setDeleteDialog({ open: true, source })
  }, [])

  const deleteSources = async (ids: string[]) => {
    const results = await Promise.allSettled(ids.map((id) => sourcesApi.delete(id)))
    const gone = new Set(ids.filter((_, i) => results[i].status === 'fulfilled'))
    queryClient.invalidateQueries({ queryKey: ['sources'] })
    queryClient.invalidateQueries({ queryKey: QUERY_KEYS.notebooks })
    setSelectedIds((prev) => new Set([...prev].filter((id) => !gone.has(id))))

    const refused = results.find((r) => r.status === 'rejected')
    if (!refused) {
      toast.success(t('sources.sourceDeletedSuccess'))
      return
    }
    const howMany = ids.length > 1 ? ` (${ids.length - gone.size}/${ids.length})` : ''
    toast.error(t('sources.failedToDeleteSource') + howMany, {
      description: getApiErrorMessage(refused.reason, (key) => t(key)),
    })
  }

  const handleDeleteConfirm = () => {
    if (deleteDialog.source) deleteSources([deleteDialog.source.id])
  }

  const handleBulkDeleteConfirm = async () => {
    setBulkDeleting(true)
    await deleteSources([...selectedIds])
    setBulkDeleting(false)
  }

  if (isLoading) {
    return (
      <AppShell>
        <div className="flex h-full items-center justify-center">
          <LoadingSpinner />
        </div>
      </AppShell>
    )
  }

  if (error && sources.length === 0) {
    return (
      <AppShell>
        <div className="flex h-full items-center justify-center">
          <p className="text-red-500">{t('sources.failedToLoad')}</p>
        </div>
      </AppShell>
    )
  }

  if (sources.length === 0) {
    return (
      <AppShell>
        <EmptyState
          icon={FileText}
          title={t('sources.noSourcesYet')}
          description={t('sources.allSourcesDescShort')}
        />
      </AppShell>
    )
  }

  return (
    <AppShell>
      <div className="flex flex-col h-full w-full max-w-none px-6 py-6">
        <div className="mb-4 flex-shrink-0">
          <h1 className="text-3xl font-bold">{t('sources.allSources')}</h1>
          <p className="mt-2 text-muted-foreground">
            {t('sources.allSourcesDesc')}
          </p>
        </div>

        <div className="mb-4 flex flex-wrap items-center gap-3 flex-shrink-0">
          <div className="relative flex-1 min-w-[220px] max-w-md">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              ref={searchRef}
              value={search}
              onChange={(e) => changeSearch(e.target.value)}
              placeholder={t('common.search')}
              className="pl-9 pr-9"
            />
            {search && (
              <button
                type="button"
                onClick={() => changeSearch('')}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
          <div className="text-sm text-muted-foreground">
            {selectedIds.size > 0
              ? `${selectedIds.size} ${t('common.selected')}`
              : `${visible.length}${search ? ` / ${sources.length}` : ''}`}
          </div>
          {selectedIds.size > 0 && (
            <Button
              variant="destructive"
              size="sm"
              disabled={bulkDeleting}
              onClick={() => setBulkDeleteOpen(true)}
            >
              <Trash2 className="h-4 w-4 mr-2" />
              {t('common.delete')} ({selectedIds.size})
            </Button>
          )}
        </div>

        <div ref={scrollContainerRef} onScroll={loadMore} className="flex-1 rounded-md border overflow-auto">
          <table
            ref={tableRef}
            tabIndex={0}
            className="w-full min-w-[800px] outline-none table-fixed"
          >
            <colgroup>
              <col className="w-[48px]" />
              <col className="w-[120px]" />
              <col className="w-auto" />
              <col className="w-[140px]" />
              <col className="w-[100px]" />
              <col className="w-[100px]" />
              <col className="w-[100px]" />
            </colgroup>
            <thead className="sticky top-0 bg-background z-10">
              <tr className="border-b bg-muted/50">
                <th className="h-12 px-4 text-left align-middle">
                  <Checkbox
                    checked={allVisibleSelected ? true : (someVisibleSelected ? 'indeterminate' : false)}
                    onCheckedChange={toggleSelectAll}
                    aria-label="Select all"
                  />
                </th>
                <th className="h-12 px-4 text-left align-middle font-medium text-muted-foreground">
                  {t('common.type')}
                </th>
                <th className="h-12 px-4 text-left align-middle font-medium text-muted-foreground">
                  {t('common.title')}
                </th>
                <th className="h-12 px-4 text-left align-middle font-medium text-muted-foreground hidden sm:table-cell">
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => toggleSort('created')}
                    className="h-8 px-2 hover:bg-muted"
                  >
                    {t('common.created_label')}
                    <ArrowUpDown className={cn(
                      "ml-2 h-3 w-3",
                      sortBy === 'created' ? 'opacity-100' : 'opacity-30'
                    )} />
                    {sortBy === 'created' && (
                      <span className="ml-1 text-xs">
                        {sortOrder === 'asc' ? '↑' : '↓'}
                      </span>
                    )}
                  </Button>
                </th>
                <th className="h-12 px-4 text-center align-middle font-medium text-muted-foreground hidden md:table-cell">
                  {t('sources.insights')}
                </th>
                <th className="h-12 px-4 text-center align-middle font-medium text-muted-foreground hidden lg:table-cell">
                  {t('sources.embedded')}
                </th>
                <th className="h-12 px-4 text-right align-middle font-medium text-muted-foreground">
                  {t('common.actions')}
                </th>
              </tr>
            </thead>
            <tbody>
              {visible.map((source, index) => (
                <tr
                  key={source.id}
                  onClick={() => handleRowClick(index, source.id)}
                  onMouseEnter={() => setSelectedIndex(index)}
                  className={cn(
                    "border-b transition-colors cursor-pointer",
                    selectedIndex === index
                      ? "bg-accent"
                      : "hover:bg-muted/50"
                  )}
                >
                  <td className="h-12 px-4" onClick={(e) => e.stopPropagation()}>
                    <Checkbox
                      checked={selectedIds.has(source.id)}
                      onCheckedChange={() => toggleSelectOne(source.id)}
                      aria-label="Select row"
                    />
                  </td>
                  <td className="h-12 px-4">
                    <div className="flex items-center gap-2">
                      {getSourceIcon(source)}
                      <Badge variant="secondary" className="text-xs">
                        {getSourceType(source)}
                      </Badge>
                    </div>
                  </td>
                  <td className="h-12 px-4">
                    <div className="flex flex-col overflow-hidden">
                      <span className="font-medium truncate">
                        {source.title || t('sources.untitledSource')}
                      </span>
                      {source.asset?.url && (
                        <span className="text-xs text-muted-foreground truncate">
                          {source.asset.url}
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="h-12 px-4 text-muted-foreground text-sm hidden sm:table-cell">
                    {formatDistanceToNow(new Date(source.created), { 
                      addSuffix: true,
                      locale: getDateLocale(language)
                    })}
                  </td>
                  <td className="h-12 px-4 text-center hidden md:table-cell">
                    <span className="text-sm font-medium">{source.insights_count || 0}</span>
                  </td>
                  <td className="h-12 px-4 text-center hidden lg:table-cell">
                    {source.status === 'failed' ? (
                      <Badge variant="destructive" className="text-xs" title={source.message}>
                        {t('sources.statusFailed')}
                      </Badge>
                    ) : (
                      <Badge variant={source.embedded ? "default" : "secondary"} className="text-xs">
                        {source.embedded ? t('sources.yes') : t('sources.no')}
                      </Badge>
                    )}
                  </td>
                  <td className="h-12 px-4 text-right">
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={(e) => handleDeleteClick(e, source)}
                      className="text-destructive hover:text-destructive"
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </td>
                </tr>
              ))}
              {(isFetchingNextPage || error) && (
                <tr>
                  <td colSpan={7} className="h-16 text-center">
                    {isFetching ? (
                      <div className="flex items-center justify-center">
                        <LoadingSpinner />
                        <span className="ml-2 text-muted-foreground">{t('sources.loadingMore')}</span>
                      </div>
                    ) : (
                      <div className="flex items-center justify-center gap-3">
                        <span className="text-red-500">{t('sources.failedToLoad')}</span>
                        <Button variant="outline" size="sm" onClick={tryAgain}>{t('common.retry')}</Button>
                      </div>
                    )}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <ConfirmDialog
        open={deleteDialog.open}
        onOpenChange={(open) => setDeleteDialog({ open, source: deleteDialog.source })}
        title={t('sources.delete')}
        description={t('sources.deleteConfirmWithTitle').replace('{title}', deleteDialog.source?.title || t('sources.untitledSource'))}
        confirmText={t('common.delete')}
        confirmVariant="destructive"
        onConfirm={handleDeleteConfirm}
      />

      <ConfirmDialog
        open={bulkDeleteOpen}
        onOpenChange={setBulkDeleteOpen}
        title={t('sources.delete')}
        description={t('sources.deleteConfirmWithTitle').replace('{title}', `${selectedIds.size} ${t('common.selected')}`)}
        confirmText={t('common.delete')}
        confirmVariant="destructive"
        onConfirm={handleBulkDeleteConfirm}
      />
    </AppShell>
  )
}