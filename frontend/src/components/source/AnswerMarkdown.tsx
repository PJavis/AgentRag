'use client'

import { memo, useCallback, useEffect, useMemo, useRef } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import { toast } from 'sonner'
import { InlineImageCitation } from '@/components/source/InlineImageCitation'
import { useModalManager } from '@/lib/hooks/use-modal-manager'
import { useTranslation } from '@/lib/hooks/use-translation'
import type { Citation } from '@/lib/types/api'
import { address } from '@/lib/utils/address'
import { gfm } from '@/lib/utils/markdown'
import { citationPage, openOriginalAtPage } from '@/lib/utils/open-original'
import {
  convertReferencesToCompactMarkdown,
  createCompactReferenceLinkComponent,
  createCompactReferenceHoverComponent,
} from '@/lib/utils/source-references'

/** What a click on a reference or a citation number opens. */
export function useReferenceClicks() {
  const { t } = useTranslation()
  const { openModal } = useModalManager()

  // Stable callbacks: they are props of the memoised AnswerMarkdown.
  // useModalManager returns a new openModal every render, so read it through a
  // ref — depending on it directly re-created every callback (and every
  // message's citation components) on each streamed token.
  const openModalRef = useRef(openModal)
  useEffect(() => {
    openModalRef.current = openModal
  }, [openModal])
  const handleReferenceClick = useCallback((type: string, id: string) => {
    const modalType = type === 'source_insight' ? 'insight' : type as 'source' | 'note' | 'insight'

    try {
      openModalRef.current(modalType, id)
      // Note: The modal system uses URL parameters and doesn't throw errors for missing items.
      // The modal component itself will handle displaying "not found" states.
      // This try-catch is here for future enhancements or unexpected errors.
    } catch {
      toast.error(t('common.noResults'))
    }
  }, [t])

  // [n] → the cited page of the original PDF; source detail view otherwise.
  const handleCitationClick = useCallback(async (citation: Citation) => {
    const sourceId = citation.source_id
    if (!sourceId) return
    const from = address()
    const opened = await openOriginalAtPage(String(sourceId), citationPage(citation), citation.source_type)
    // The download can take a while. Whoever has gone on to another page or window by then stays there.
    if (!opened && address() === from) handleReferenceClick('source', String(sourceId))
  }, [handleReferenceClick])

  return { handleReferenceClick, handleCitationClick }
}

// Helper component to render AI messages with hover-card citations + inline images.
// Memoised: while one answer streams, the others keep their props and skip the
// (expensive) markdown + KaTeX render that used to run for every message per token.
/** An answer with its citation numbers as links. */
export const AnswerMarkdown = memo(function AnswerMarkdown({
  content,
  citations,
  onReferenceClick,
  onCitationClick,
}: {
  content: string
  citations: Citation[]
  onReferenceClick: (type: string, id: string) => void
  onCitationClick?: (citation: Citation) => void
}) {
  const { t } = useTranslation()
  // A new component type every render remounted every citation badge (and
  // its hover card) on each streamed token.
  const LinkComponent = useMemo(
    () => (citations && citations.length > 0
      ? createCompactReferenceHoverComponent(citations, onReferenceClick, onCitationClick)
      : createCompactReferenceLinkComponent(onReferenceClick)),
    [citations, onReferenceClick, onCitationClick],
  )
  // Never render an empty prose container — an AI bubble with no content (e.g. a
  // completion that streamed no tokens and skipped reconciliation) would otherwise
  // show up as a stray empty bar. The active-stream placeholder is handled by the
  // ThinkingIndicator branch upstream; here we just render nothing.
  if (!content.trim()) return null
  let markdownWithCompactRefs = convertReferencesToCompactMarkdown(content, t('common.references'))
  // Turn the model's inline [n] markers into reference links so they render as
  // clickable + hover-to-read citation badges (HoverComponent resolves [n] →
  // citations[n-1]). Skip [n] already followed by '(' (already a link).
  if (citations && citations.length > 0) {
    markdownWithCompactRefs = markdownWithCompactRefs.replace(
      /\[(\d{1,3})\](?!\()/g,
      (m, n) => {
        const num = parseInt(n, 10)
        return num >= 1 && num <= citations.length ? `[${num}](#ref-c-${num})` : m
      },
    )
  }
  const imageCitations = (citations || []).filter((c) => c.segment_type === 'image' && c.image_url)
  return (
    <div className="prose prose-sm prose-neutral dark:prose-invert max-w-none break-words prose-headings:font-semibold prose-a:text-blue-600 prose-a:break-all prose-code:bg-muted prose-code:px-1 prose-code:py-0.5 prose-code:rounded prose-p:mb-4 prose-p:leading-7 prose-li:mb-2">
      {imageCitations.map((c, i) => (
        <InlineImageCitation key={`img-${i}-${c.content_hash ?? i}`} citation={c} />
      ))}
      <ReactMarkdown
        remarkPlugins={[gfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          a: LinkComponent,
          p: ({ children }) => <p className="mb-4">{children}</p>,
          h1: ({ children }) => <h1 className="text-2xl font-bold mb-4 mt-6 pb-1 border-b border-border">{children}</h1>,
          h2: ({ children }) => <h2 className="text-xl font-semibold mb-3 mt-6">{children}</h2>,
          h3: ({ children }) => <h3 className="text-lg font-semibold mb-2 mt-4">{children}</h3>,
          h4: ({ children }) => <h4 className="mb-2 mt-4">{children}</h4>,
          h5: ({ children }) => <h5 className="mb-2 mt-3">{children}</h5>,
          h6: ({ children }) => <h6 className="mb-2 mt-3">{children}</h6>,
          li: ({ children }) => <li className="mb-1">{children}</li>,
          ul: ({ children }) => <ul className="mb-4 space-y-1">{children}</ul>,
          ol: ({ children }) => <ol className="mb-4 space-y-1">{children}</ol>,
          strong: ({ children }) => (
            <strong className="font-semibold text-amber-900 dark:text-amber-200 bg-amber-100/60 dark:bg-amber-900/30 px-1 rounded">
              {children}
            </strong>
          ),
          em: ({ children }) => <em className="italic text-foreground/90">{children}</em>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-4 border-amber-400 bg-amber-50/60 dark:bg-amber-950/30 pl-4 pr-3 py-2 my-3 rounded-r">
              {children}
            </blockquote>
          ),
          code: ({ children, ...props }) => {
            const isInline = !(props as { className?: string }).className
            return isInline
              ? <code className="bg-muted px-1 py-0.5 rounded text-[0.9em]">{children}</code>
              : <code {...props}>{children}</code>
          },
          table: ({ children }) => (
            <div className="my-4 overflow-x-auto">
              <table className="min-w-full border-collapse border border-border">{children}</table>
            </div>
          ),
          thead: ({ children }) => <thead className="bg-muted">{children}</thead>,
          tbody: ({ children }) => <tbody>{children}</tbody>,
          tr: ({ children }) => <tr className="border-b border-border">{children}</tr>,
          th: ({ children }) => <th className="border border-border px-3 py-2 text-left font-semibold">{children}</th>,
          td: ({ children }) => <td className="border border-border px-3 py-2">{children}</td>,
        }}
      >
        {markdownWithCompactRefs}
      </ReactMarkdown>
    </div>
  )
})
