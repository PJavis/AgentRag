import { act, fireEvent, render, screen } from '@testing-library/react'
import { toast } from 'sonner'
import { beforeEach, expect, it, vi } from 'vitest'
import { enUS } from '@/lib/locales/en-US'
import { AddSourceDialog } from './AddSourceDialog'

const create = vi.hoisted(() => vi.fn())
vi.mock('sonner', () => ({ toast: { success: vi.fn(), warning: vi.fn(), error: vi.fn() } }))
vi.mock('@/lib/hooks/use-translation', () => {
  const t = (key: string) => key.split('.').reduce<unknown>((texts, name) => (texts as Record<string, unknown>)[name], enUS)
  return { useTranslation: () => ({ t }) }
})
vi.mock('@/lib/hooks/use-sources', () => ({ useCreateSource: () => ({ mutateAsync: create, isPending: false }) }))
vi.mock('@/lib/hooks/use-notebooks', () => ({ useNotebooks: () => ({ data: [], isLoading: false }) }))
vi.mock('@/lib/hooks/use-transformations', () => ({ useTransformations: () => ({ data: [], isLoading: false }) }))

beforeEach(() => { create.mockReset().mockResolvedValue({}) })

const MB = 1024 * 1024
function choose(...files: [name: string, size: number][]) {
  fireEvent.mouseDown(screen.getAllByRole('tab')[0], { button: 0 })
  const list = files.map(([name, size]) => Object.defineProperty(new File(['x'], name), 'size', { value: size }))
  fireEvent.change(document.querySelector('#file')!, { target: { files: Object.setPrototypeOf(list, FileList.prototype) } })
}
const done = () => screen.getByRole('button', { name: /done/i })
const sent = () => create.mock.calls.map(([source]) => source.file.name)

// Web links always failed ("not yet supported"), and the last step offered
// choices that the server never read.
it('offers what the server does: a file or a text, then the notebooks', () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} defaultNotebookId="n" />)
  expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual(
    [expect.stringMatching(/upload/i), expect.stringMatching(/text/i)])
  expect(screen.queryByText('3')).toBeNull()
})

it('sends the title with the text', async () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} defaultNotebookId="n" />)
  fireEvent.mouseDown(screen.getAllByRole('tab').at(-1)!, { button: 0 })
  fireEvent.change(document.querySelector('#content')!, { target: { value: 'Metformin' } })
  fireEvent.change(document.querySelector('#source-title')!, { target: { value: 'Phác đồ' } })
  fireEvent.click(await screen.findByRole('button', { name: /done/i }))

  await vi.waitFor(() => expect(create).toHaveBeenCalledWith(
    { type: 'text', content: 'Metformin', title: 'Phác đồ', notebooks: ['n'] }))
})

// It was sent for ten minutes, and then "could not be added" was all that was said.
it('names a file that is too large before anything is sent', async () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} />)
  choose(['Harrison.pdf', 105 * MB])
  expect(await screen.findByText('Larger than 100 MB and will not be sent: Harrison.pdf')).toBeInTheDocument()
  expect(done()).toBeDisabled()

  choose(['Harrison.pdf', 100 * MB])
  await vi.waitFor(() => expect(done()).toBeEnabled())
  expect(screen.queryByText(/Larger than/)).toBeNull()
})

it('sends the other files of a batch', async () => {
  render(<AddSourceDialog open onOpenChange={vi.fn()} />)
  choose(['a.pdf', 1], ['Harrison $& 1.pdf', 105 * MB], ['b.pdf', 1], ['Harrison 2.pdf', 101 * MB])
  expect(await screen.findByText('Larger than 100 MB and will not be sent: Harrison $& 1.pdf, Harrison 2.pdf')).toBeInTheDocument()
  fireEvent.click(done())
  await vi.waitFor(() => expect(toast.success).toHaveBeenCalled())
  expect(sent()).toEqual(['a.pdf', 'b.pdf'])
})

it('names the files of a batch that were refused, and why', async () => {
  create.mockImplementation(async ({ file }) => {
    if (file.name !== 'a.pdf') throw new Error(`no reader for ${file.name}`)
  })
  render(<AddSourceDialog open onOpenChange={vi.fn()} />)
  choose(['a.pdf', 1], ['b.xyz', 1], ['c.xyz', 1])
  fireEvent.click(done())
  await vi.waitFor(() => expect(toast.warning).toHaveBeenCalled())
  const [title, options] = vi.mocked(toast.warning).mock.calls[0]
  expect(title).toBe('1 succeeded, 2 failed')
  expect(options!.description).toBe('b.xyz: no reader for b.xyz\nc.xyz: no reader for c.xyz')
})

const typed = () => document.querySelector<HTMLTextAreaElement>('#content')?.value
const write = (text: string) => {
  fireEvent.mouseDown(screen.getAllByRole('tab')[1], { button: 0 })
  fireEvent.change(document.querySelector('#content')!, { target: { value: text } })
}

it.each([
  ['ends', () => ({})],
  ['fails', () => { throw new Error('refused') }],
])('keeps the text that is typed in the window opened again, when the upload before it %s', async (_, answer) => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  let end!: () => void
  create.mockImplementation(() => new Promise<void>((resolve) => { end = resolve }).then(answer))
  const close = vi.fn()
  render(<AddSourceDialog open onOpenChange={close} />)
  choose(['a.pdf', 1])
  await vi.waitFor(() => expect(done()).toBeEnabled())
  fireEvent.click(done())
  await vi.waitFor(() => expect(create).toHaveBeenCalled())

  fireEvent.click(screen.getByRole('button', { name: 'Close' }))
  expect(close).toHaveBeenCalledTimes(1)
  write('Metformin 500 mg')
  await act(async () => { end(); await vi.advanceTimersByTimeAsync(5000) })
  expect(typed()).toBe('Metformin 500 mg')
  expect(close).toHaveBeenCalledTimes(1)
  vi.useRealTimers()
})

it('does not close on Escape or on a click beside it while there is a text in it', () => {
  const close = vi.fn()
  render(<AddSourceDialog open onOpenChange={close} />)
  write('Metformin 500 mg')
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(typed()).toBe('Metformin 500 mg')
  write('')
  fireEvent.keyDown(document.activeElement!, { key: 'Escape' })
  expect(close).toHaveBeenCalledWith(false)
})
