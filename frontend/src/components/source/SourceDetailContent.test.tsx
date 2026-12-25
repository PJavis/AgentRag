import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { AxiosError } from 'axios'
import { toast } from 'sonner'
import { beforeEach, expect, it, vi } from 'vitest'
import { SourceDetailContent } from './SourceDetailContent'

const t = vi.hoisted(() => (key: string) => key)
const api = vi.hoisted(() => ({ delete: vi.fn(), update: vi.fn(), createInsight: vi.fn(), deleteInsight: vi.fn() }))
const insight = vi.hoisted(() => ({ id: 'i', insight_type: 'Ý chính', content: '' }))
vi.mock('@/lib/hooks/use-translation', () => ({ useTranslation: () => ({ t, language: 'en-US' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api/sources', () => ({
  sourcesApi: {
    ...api,
    get: async () => ({ id: 's', title: 'Phác đồ', asset: { file_path: '/data/a.pdf' }, full_text: '', created: '2025-01-01', updated: '2025-01-01' }),
    downloadFile: async () => ({ data: new Blob(['%PDF'], { type: 'application/pdf' }) }),
  },
}))
vi.mock('@/lib/api/insights', () => ({ insightsApi: {
  create: api.createInsight, delete: api.deleteInsight, get: async () => insight, listForSource: async () => [insight],
} }))
vi.mock('@/lib/api/transformations', () => ({ transformationsApi: { list: async () => [{ id: 'k', title: 'Ý chính' }] } }))
vi.mock('./NotebookAssociations', () => ({ NotebookAssociations: () => null }))
vi.mock('./RawFileViewer', () => ({ RawFileViewer: () => null, isInlineRawSupported: () => false }))

const refusal = (status: number, detail: string) => new AxiosError(`Request failed with status code ${status}`,
  undefined, undefined, null, { status, data: { detail } } as AxiosError['response'])

beforeEach(() => {
  vi.mocked(toast.error).mockClear()
  Object.values(api).forEach(route => route.mockReset().mockResolvedValue(undefined))
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

/** The page, and whether the list of all documents is asked for again. */
function show() {
  const queryClient = new QueryClient(), list = ['sources', 'all', 'updated', 'desc'], onClose = vi.fn()
  queryClient.setQueryData(list, {})
  render(
    <QueryClientProvider client={queryClient}><SourceDetailContent sourceId="s" onClose={onClose} /></QueryClientProvider>)
  return { onClose, listIsOld: () => queryClient.getQueryState(list)!.isInvalidated }
}

async function remove() {
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  await screen.findByText('Phác đồ')
  fireEvent.keyDown(document.querySelector('[aria-haspopup=menu]')!, { key: 'Enter' })
  fireEvent.click(await screen.findByText('sources.deleteSource'))
}

async function rename() {
  fireEvent.click(await screen.findByText('Phác đồ'))
  const title = screen.getByPlaceholderText('sources.titlePlaceholder')
  fireEvent.change(title, { target: { value: 'Phác đồ mới' } })
  fireEvent.keyDown(title, { key: 'Enter' })
}

const openInsights = async () => {
  fireEvent.mouseDown(await screen.findByRole('tab', { name: /common.insights/ }), { button: 0 })
}

async function createInsight() {
  await openInsights()
  Element.prototype.scrollIntoView = () => {}
  fireEvent.keyDown(await screen.findByRole('combobox'), { key: 'Enter' })
  fireEvent.keyDown(await screen.findByRole('option', { name: 'Ý chính' }), { key: 'Enter' })
  fireEvent.click(screen.getByRole('button', { name: 'common.create' }))
}

it('opens the original without a complaint: with noopener the browser never returns the window', async () => {
  URL.createObjectURL = () => 'blob:x'
  const open = vi.spyOn(window, 'open').mockReturnValue(null)
  show()
  fireEvent.click(await screen.findByRole('button', { name: 'sources.openOriginal' }))
  await vi.waitFor(() => expect(open).toHaveBeenCalledWith('blob:x', '_blank', 'noopener,noreferrer'))
  expect(toast.error).not.toHaveBeenCalled()
  open.mockRestore()
})

// Back on the list, the document or its old name was still there.
it('has the lists loaded again after a delete', async () => {
  const { onClose, listIsOld } = show()
  await remove()
  await waitFor(() => expect(onClose).toHaveBeenCalled())
  expect(listIsOld()).toBe(true)
})

it('has the lists loaded again after a new title', async () => {
  const { listIsOld } = show()
  await rename()
  await waitFor(() => expect(toast.success).toHaveBeenCalled())
  expect(api.update).toHaveBeenCalledWith('s', { title: 'Phác đồ mới' })
  expect(listIsOld()).toBe(true)
})

it.each([
  ['a new title', rename, api.update, 'Source not found', 'apiErrors.sourceNotFound'],
  ['an insight', createInsight, api.createInsight, 'Source has no extracted text yet', 'Source has no extracted text yet'],
])('says why %s was refused', async (_, change, route, detail, shown) => {
  const { onClose, listIsOld } = show()
  route.mockRejectedValue(refusal(503, detail))
  await change()
  await waitFor(() => expect(toast.error).toHaveBeenCalledWith(shown))
  expect(onClose).not.toHaveBeenCalled()
  expect(listIsOld()).toBe(false)
})

// The document is there, but may have lost some of its passages, and then the list says so.
it('has the lists loaded again after a delete that was refused, too', async () => {
  const { onClose, listIsOld } = show()
  api.delete.mockRejectedValue(refusal(503, 'The search index does not answer, so the delete is not complete.'))
  await remove()
  await waitFor(() => expect(toast.error).toHaveBeenCalledWith('apiErrors.searchIndexDown'))
  expect(onClose).not.toHaveBeenCalled()
  expect(listIsOld()).toBe(true)
})

// The list of the documents shows how many insights there are.
it('has the lists loaded again after an insight is deleted', async () => {
  const { listIsOld } = show()
  await openInsights()
  await screen.findByText('sources.viewInsight')
  fireEvent.click(document.querySelector('.text-destructive')!)
  fireEvent.click(await screen.findByText('common.delete'))
  await waitFor(() => expect(listIsOld()).toBe(true))
  expect(api.deleteInsight).toHaveBeenCalledWith('i')
})
