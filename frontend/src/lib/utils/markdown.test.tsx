import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { configure, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, it, vi } from 'vitest'
import { TransformationPlayground } from '@/app/(dashboard)/transformations/components/TransformationPlayground'
import { AnswerMarkdown } from '@/components/source/AnswerMarkdown'
import { CitationHoverCard } from '@/components/source/CitationHoverCard'
import { SourceDetailContent } from '@/components/source/SourceDetailContent'
import { SourceInsightDialog } from '@/components/source/SourceInsightDialog'
import { MarkdownEditor } from '@/components/ui/markdown-editor'
import type { Transformation } from '@/lib/types/transformations'

// The editor is loaded when it is first shown, which takes seconds on a busy machine.
configure({ asyncUtilTimeout: 10_000 })
vi.setConfig({ testTimeout: 30_000 })

const DOSE = 'Amoxicillin: trẻ em 25~50 mg/kg/ngày, chia 2~3 lần'
const text = `${DOSE}\n\n~~ngừng thuốc~~`

const t = vi.hoisted(() => (key: string) => key)
vi.mock('@/lib/hooks/use-translation', () => ({ useTranslation: () => ({ t, language: 'en-US' }) }))
vi.mock('@/lib/api/client', () => ({
  default: {
    get: async (url: string) => ({ data: url === '/sources/s' ? { id: 's', title: 'Kháng sinh', full_text: text } : [] }),
    post: async () => ({ data: { output: text } }),
  },
}))

const run = async () => {
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'x' } })
  fireEvent.click(await screen.findByRole('button', { name: /runTest/ }))
}

it.each<[string, ReactNode, (() => Promise<void> | void)?]>([
  ['an answer', <AnswerMarkdown key="a" content={text} citations={[]} onReferenceClick={vi.fn()} />],
  ['a cited passage', <CitationHoverCard key="c" index={1} citation={{ document_title: 'Kháng sinh', excerpt: text }}><button>1</button></CitationHoverCard>,
    () => { fireEvent.focus(screen.getByText('1')) }],
  ['the text of a document', <SourceDetailContent key="d" sourceId="s" />],
  ['an insight', <SourceInsightDialog key="i" open onOpenChange={vi.fn()} insight={{ id: '', content: text }} />],
  ['the trial of a transformation', <TransformationPlayground key="t" transformations={[]} selectedTransformation={{ id: 't' } as Transformation} />, run],
  ['the preview of a note', <MarkdownEditor key="n" value={text} preview="preview" />],
])('shows the ranges of a dose in %s as they were written', async (_, place, open) => {
  render(<QueryClientProvider client={new QueryClient()}>{place}</QueryClientProvider>)
  await open?.()
  await waitFor(() => expect(document.querySelector('del')).not.toBeNull())
  expect([...document.querySelectorAll('p')].map(p => p.textContent)).toContain(DOSE)
  expect([...document.querySelectorAll('del')].map(del => del.textContent)).toEqual(['ngừng thuốc'])
})
