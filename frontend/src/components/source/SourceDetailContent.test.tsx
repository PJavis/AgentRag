import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { AxiosError } from 'axios'
import { toast } from 'sonner'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { SourceDetailContent } from './SourceDetailContent'

const t = vi.hoisted(() => (key: string) => key)
const api = vi.hoisted(() => ({ delete: vi.fn(), update: vi.fn(), createInsight: vi.fn(), deleteInsight: vi.fn() }))
const stored = vi.hoisted(() => vi.fn())
const file = vi.hoisted(() => ({ type: 'application/pdf' }))
const insight = vi.hoisted(() => ({ id: 'i', insight_type: 'Ý chính', content: '' }))
vi.mock('@/lib/hooks/use-translation', () => ({ useTranslation: () => ({ t, language: 'en-US' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/lib/api/sources', () => ({
  sourcesApi: {
    ...api,
    get: async () => ({ id: 's', title: 'Phác đồ', asset: { file_path: '/data/a.pdf' }, full_text: '', created: '2025-01-01', updated: '2025-01-01', ...stored() }),
    downloadFile: async () => ({ data: new Blob(['Liều'], { type: file.type }) }),
  },
}))
vi.mock('@/lib/api/insights', () => ({ insightsApi: {
  create: api.createInsight, delete: api.deleteInsight, get: async () => insight, listForSource: async () => [insight],
} }))
vi.mock('@/lib/api/transformations', () => ({ transformationsApi: { list: async () => [{ id: 'k', title: 'Ý chính' }] } }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebooks: () => ({ data: [{ id: 'n', name: 'Tim mạch' }] }) }))
vi.mock('./RawFileViewer', () => ({ RawFileViewer: () => null, isInlineRawSupported: () => false }))

const refusal = (status: number, detail: string) => new AxiosError(`Request failed with status code ${status}`,
  undefined, undefined, null, { status, data: { detail } } as AxiosError['response'])

beforeEach(() => {
  vi.mocked(toast.error).mockClear()
  vi.mocked(toast.success).mockClear()
  Object.values(api).forEach(route => route.mockReset().mockResolvedValue(undefined))
  vi.spyOn(console, 'error').mockImplementation(() => {})
  stored.mockReset()
})
afterEach(() => { vi.useRealTimers() })

/** The page, and whether the list of all documents is asked for again. */
function show() {
  const queryClient = new QueryClient(), list = ['sources', 'all', 'updated', 'desc'], onClose = vi.fn()
  queryClient.setQueryData(list, {})
  const { unmount } = render(
    <QueryClientProvider client={queryClient}><SourceDetailContent sourceId="s" onClose={onClose} /></QueryClientProvider>)
  return { unmount, onClose, listIsOld: () => queryClient.getQueryState(list)!.isInvalidated }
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

// The browser drops the charset from the type of a download, and then guessed another one.
it.each([
  ['application/pdf', 'application/pdf'], ['text/markdown', 'text/markdown;charset=utf-8'],
])('opens the original without a complaint: with noopener the browser never returns the window (%s)', async (type, opened) => {
  file.type = type
  const blobs: Blob[] = []
  URL.createObjectURL = (blob) => { blobs.push(blob as Blob); return 'blob:x' }
  const open = vi.spyOn(window, 'open').mockReturnValue(null)
  show()
  fireEvent.click(await screen.findByRole('button', { name: 'sources.openOriginal' }))
  await vi.waitFor(() => expect(open).toHaveBeenCalledWith('blob:x', '_blank', 'noopener,noreferrer'))
  expect(toast.error).not.toHaveBeenCalled()
  expect([blobs[0].type, blobs[0].size]).toEqual([opened, 6])
  open.mockRestore()
})

// Back on the list, the document or its old name was still there.
it('has the lists loaded again after a delete', async () => {
  const { onClose, listIsOld } = show()
  await remove()
  await waitFor(() => expect(onClose).toHaveBeenCalled())
  expect(toast.success).toHaveBeenCalledExactlyOnceWith('sources.sourceDeletedSuccess')
  expect(listIsOld()).toBe(true)
})

/** A delete that takes a while, started at this address, and what happens until its answer comes. */
async function removeSlowly(from: string, meanwhile: (unmount: () => void) => void) {
  window.history.replaceState(null, '', from)
  let answer = () => {}
  api.delete.mockReturnValue(new Promise<void>((resolve) => { answer = resolve }))
  const { unmount, ...page } = show()
  await remove()
  meanwhile(unmount)
  await act(async () => answer())
  expect(toast.success).toHaveBeenCalledOnce()
  expect(page.listIsOld()).toBe(true)
  return page
}

const goTo = (address: string) => window.history.pushState(null, '', address)

// The list of the documents came up, or the window that was open by then closed. A note that was being written was lost.
it.each([
  ['another page', '/sources/s', '/notebooks/n'],
  ['the window of a note', '/search?q=a&modal=source&id=s', '/search?q=a&modal=note&id=n'],
  ['the window of another document', '/notebooks/n?modal=source&id=s', '/notebooks/n?modal=source&id=t'],
])('leaves somebody alone who has gone on to %s before the document is deleted', async (_, from, to) => {
  const { onClose } = await removeSlowly(from, () => goTo(to))
  expect(onClose).not.toHaveBeenCalled()
})

it.each<[string, string, (unmount: () => void) => void]>([
  ['waits in its window', '/notebooks/n?modal=source&id=s', () => {}],
  ['has come back to it', '/sources/s', (unmount) => { unmount(); goTo('/notebooks/n'); goTo('/sources/s') }],
  ['has followed a link in its text', '/sources/s', () => goTo('/sources/s#user-content-fn-1')],
])('does not leave somebody who %s with a document that is gone', async (_, from, meanwhile) => {
  const { onClose } = await removeSlowly(from, meanwhile)
  expect(onClose).toHaveBeenCalledOnce()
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

const seconds = (n: number) => act(() => vi.advanceTimersByTimeAsync(n * 1000))

// Without a word a question about it was answered with "no information on this".
it('says that a document is still being read, and follows it until it can be asked', async () => {
  vi.useFakeTimers()
  stored.mockImplementation(() => ({ status: 'processing', embedded: false, notebooks: [] }))
  show()
  await seconds(0)
  expect(screen.getByText('sources.processingSource')).toBeInTheDocument()
  fireEvent.mouseDown(screen.getByRole('tab', { name: 'sources.details' }), { button: 0 })
  fireEvent.click(screen.getByRole('checkbox')) // a notebook, not saved yet

  await seconds(4)
  stored.mockImplementation(() => { throw new Error('offline') })
  await seconds(4)
  expect(screen.getByText('sources.notEmbedded')).toBeInTheDocument()
  stored.mockReset().mockReturnValue({ status: 'completed', embedded: true, notebooks: [] })
  await seconds(4)
  expect(screen.queryByText('sources.processingSource')).toBeNull()
  expect(screen.getByText('sources.embedded')).toBeInTheDocument()
  expect(screen.getByRole('checkbox')).toBeChecked()

  const asked = stored.mock.calls.length
  await seconds(60)
  expect(stored).toHaveBeenCalledTimes(asked)
})

it('says why a document could not be read, and does not ask for it again', async () => {
  vi.useFakeTimers()
  stored.mockReturnValue({ status: 'failed', message: 'No readable text was found' })
  show()
  await seconds(60)
  expect(screen.getByRole('alert')).toHaveTextContent('sources.statusFailed: No readable text was found')
  expect(stored).toHaveBeenCalledTimes(1)
})

it.each([
  ['the page is left', (unmount: () => void) => unmount()],
  ['somebody has deleted the document', () => stored.mockImplementation(() => { throw refusal(404, 'Source not found') })],
])('does not ask for it any more when %s', async (_, end) => {
  vi.useFakeTimers()
  stored.mockReturnValue({ status: 'processing' })
  const { unmount } = show()
  await seconds(0)
  end(unmount)
  await seconds(4)
  const asked = stored.mock.calls.length
  await seconds(60)
  expect(stored).toHaveBeenCalledTimes(asked)
})
