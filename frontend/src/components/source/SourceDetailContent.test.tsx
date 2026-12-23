import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { toast } from 'sonner'
import { expect, it, vi } from 'vitest'
import { SourceDetailContent } from './SourceDetailContent'

const t = vi.hoisted(() => (key: string) => key)
vi.mock('@/lib/hooks/use-translation', () => ({ useTranslation: () => ({ t, language: 'en-US' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.mock('@/lib/api/sources', () => ({
  sourcesApi: {
    get: async () => ({ id: 's', title: 'Phác đồ', asset: { file_path: '/data/a.pdf' }, full_text: '', created: '2025-01-01', updated: '2025-01-01' }),
    downloadFile: async () => ({ data: new Blob(['%PDF'], { type: 'application/pdf' }) }),
  },
}))
vi.mock('@/lib/api/insights', () => ({ insightsApi: { listForSource: async () => [] } }))
vi.mock('@/lib/api/transformations', () => ({ transformationsApi: { list: async () => [] } }))
vi.mock('./NotebookAssociations', () => ({ NotebookAssociations: () => null }))
vi.mock('./RawFileViewer', () => ({ RawFileViewer: () => null, isInlineRawSupported: () => false }))

it('opens the original without a complaint: with noopener the browser never returns the window', async () => {
  URL.createObjectURL = () => 'blob:x'
  const open = vi.spyOn(window, 'open').mockReturnValue(null)
  render(
    <QueryClientProvider client={new QueryClient()}><SourceDetailContent sourceId="s" /></QueryClientProvider>)
  fireEvent.click(await screen.findByRole('button', { name: 'sources.openOriginal' }))
  await vi.waitFor(() => expect(open).toHaveBeenCalledWith('blob:x', '_blank', 'noopener,noreferrer'))
  expect(toast.error).not.toHaveBeenCalled()
  open.mockRestore()
})
